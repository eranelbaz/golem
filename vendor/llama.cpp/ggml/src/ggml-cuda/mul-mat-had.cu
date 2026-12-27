// GGML_OP_MUL_MAT_HAD for EXL3 weights: y = rot_out * H(W^T H(rot_in * x)), see ggml_mul_mat_had()
// from ranma.cpp by Saturnsky (https://github.com/saturnsky/ranma.cpp, commit 18734d11), MIT license, see LICENSE
// EXL3 trellis format and mul1 codebook: ExLlamaV3, Copyright (c) 2025 Turboderp, MIT license
//
// 1. prologue: one block per output row (token, or token x expert slot with ids) writes H(rot_in * x) once.
// 2. GEMV: a block owns one 128-row group of one weight matrix, the H128 output block. Each 16x16 trellis tile is
//    decoded once per block and used for all rows of the block.
// 3. epilogue in the same block (or in the last block of a k split): output Hadamard and rot_out.
// Expert ids select the rotations and group the rows, slots (when set) select the weight plane. Invalid ids and slots
// are clamped, never a read outside the weight, and reported in mmh_params::err.
//
// Input precision (ggml_prec_set_src(op, prec, 1)): GGML_PREC_F32 keeps the fp32 grade. Otherwise up to
// MMH_GEMV_TOKENS tokens take fp16 inputs (v_dot2, the codebook's affine map is applied once to the sums), the
// precision class of the ExLlamaV3 kernels, except a dense op of one row. More tokens always take F32 inputs.

#include "mul-mat-had.cuh"

#include <algorithm>
#include <type_traits>

#define MMH_NG          128 // output columns per block, one H128 output block
#define MMH_GEMV_TOKENS   8 // GEMV without a routing pass up to this many tokens
#define MMH_GEMV_LIST   512 // most rows one GEMV block collects without a routing pass
#define MMH_MAX_EXPERTS 4096 // weight matrices the routing pass counts in LDS
#define MMH_FUSED_LDS   49152 // LDS of a GEMV block that stages its own input (fused)
#define MMH_FUSED_MAX_BLOCKS 512 // fused GEMV up to this many blocks with work (each block transforms its own input)
#define MMH_GEMV_WAVES  1280 // GEMV waves the k split aims at
#define MMH_GEMV_MIN_KSLICES 16 // fewest 16-value k slices per GEMV wave from the k split
#define MMH_GEMV_MAX_SPLIT 64 // largest k split
#define MMH_TICKETS     16384 // k-split tickets of the fused GEMV, kept per stream
// rows of one expert per GEMV pass with ids and several tokens
#define MMH_GEMV_IDS_ROWS_2TOK 2
#define MMH_GEMV_IDS_ROWS      4

static constexpr float MMH_HSCALE = 0.08838834764831845f; // 1/sqrt(128)

struct mmh_params {
    int64_t k;       // weight ne0
    int64_t n_exp;   // experts: rows of the rotations
    int64_t nb01;
    int64_t nb02;

    int64_t n_rows;  // ne1*ne2*ne3 of dst, < 2^30
    int     ne1;
    int     ne2;
    int64_t nb1;
    int64_t nb2;
    int64_t nb3;

    int     ne11;
    int     bcast;   // without ids: rows of b per weight matrix along dim 2
    int64_t nb11;
    int64_t nb12;
    int64_t nb13;

    const int32_t * ids;
    int64_t ids_nb0;
    int64_t ids_nb1;

    const float * x;
    const char  * rot_in;
    int64_t rin_nb1;
    const char  * rot_out;
    int64_t rout_nb0;
    int64_t rout_nb1;
    float * dst;

    int rin_f16;
    int rout_f16;

    const int32_t * slots; // weight plane of each row, null: the expert id
    int64_t slots_nb0;
    int64_t slots_nb1;
    int     n_slots;

    int32_t * err;   // pinned host words: [0] invalid expert id, [1] invalid slot
};

static __device__ __forceinline__ int mmh_id(const mmh_params & p, const int32_t * ids, const int64_t nb0, const int64_t nb1, const int r) {
    return *(const int32_t *) ((const char *) ids + (r % p.ne1)*nb0 + (r / p.ne1)*nb1);
}

static __device__ __forceinline__ int mmh_expert(const mmh_params & p, const int r) {
    const int e = p.ids ? mmh_id(p, p.ids, p.ids_nb0, p.ids_nb1, r) : ((r / p.ne1) % p.ne2) / p.bcast;
    return e < 0 || e >= p.n_exp ? 0 : e;
}

// weight plane of dst row r, whose expert is e; all rows of an expert have the same one
static __device__ __forceinline__ int mmh_plane(const mmh_params & p, const int r, const int e) {
    if (p.slots == nullptr) {
        return e;
    }
    const int s = mmh_id(p, p.slots, p.slots_nb0, p.slots_nb1, r);
    return s < 0 || s >= p.n_slots ? 0 : s;
}

static __device__ __forceinline__ void mmh_check_ids(const mmh_params & p, const int r) {
    if (p.ids) {
        const int e = mmh_id(p, p.ids, p.ids_nb0, p.ids_nb1, r);
        if (e < 0 || e >= p.n_exp) {
            p.err[0] = 1;
        }
    }
    if (p.slots) {
        const int s = mmh_id(p, p.slots, p.slots_nb0, p.slots_nb1, r);
        if (s < 0 || s >= p.n_slots) {
            p.err[1] = 1;
        }
    }
}

static __device__ __forceinline__ const float * mmh_src_row(const mmh_params & p, const int r) {
    const int i1 = r % p.ne1;
    const int i2 = (r / p.ne1) % p.ne2;
    const int i3 = r / (p.ne1*p.ne2);
    if (p.ids) {
        return (const float *) ((const char *) p.x + (i1 % p.ne11)*p.nb11 + i2*p.nb12);
    }
    return (const float *) ((const char *) p.x + i1*p.nb11 + i2*p.nb12 + i3*p.nb13);
}

static __device__ __forceinline__ float * mmh_dst_row(const mmh_params & p, const int r) {
    const int i1 = r % p.ne1;
    const int i2 = (r / p.ne1) % p.ne2;
    const int i3 = r / (p.ne1*p.ne2);
    return (float *) ((char *) p.dst + i1*p.nb1 + i2*p.nb2 + i3*p.nb3);
}

static __device__ __forceinline__ float mmh_rot(const char * base, const int f16, const int64_t i) {
    return f16 ? __half2float(((const half *) base)[i]) : ((const float *) base)[i];
}

// a wave-uniform value in a scalar register, so that addresses built from it stay scalar
static __device__ __forceinline__ int mmh_uniform(const int v) {
#if defined(GGML_USE_HIP)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif // defined(GGML_USE_HIP)
}

// a plane of the weight (wave-uniform)
static __device__ __forceinline__ const char * mmh_weight_matrix(const mmh_params & p, const char * w, const int plane) {
    const uint64_t a = (uint64_t) (uintptr_t) w + (uint64_t) plane*p.nb02;
#if defined(GGML_USE_HIP)
    return (const char *) (uintptr_t) (((uint64_t) __builtin_amdgcn_readfirstlane((uint32_t) (a >> 32)) << 32) |
        (uint32_t) __builtin_amdgcn_readfirstlane((uint32_t) a));
#else
    return (const char *) (uintptr_t) a;
#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ half2 mmh_as_half2(const uint32_t v) {
    half2 h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

static __device__ __forceinline__ uint32_t mmh_as_u32(const half2 h) {
    uint32_t v;
    memcpy(&v, &h, sizeof(v));
    return v;
}

// c + w.x*x0 + w.y*x1 for a half2 w, fp32 FMAs (v_fma_mix_f32)
static __device__ __forceinline__ float mmh_fma2(const uint32_t w, const float x0, const float x1, const float c) {
    const float2 f = __half22float2(mmh_as_half2(w));
    return fmaf(f.y, x1, fmaf(f.x, x0, c));
}

// c + w.x*x.x + w.y*x.y for half2 w and x, fp32 sum (v_dot2_f32_f16)
static __device__ __forceinline__ float mmh_dot2(const uint32_t w, const uint32_t x, const float c) {
#if defined(V_DOT2_F32_F16_AVAILABLE)
    typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
    h2_t a;
    h2_t b;
    memcpy(&a, &w, sizeof(a));
    memcpy(&b, &x, sizeof(b));
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    const float2 f = __half22float2(mmh_as_half2(x));
    return mmh_fma2(w, f.x, f.y, c);
#endif // defined(V_DOT2_F32_F16_AVAILABLE)
}

// in-place normalized Hadamard of 128 values, value c = 32*j + lane
static __device__ __forceinline__ void mmh_fwht(float v[4], const int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] *= MMH_HSCALE;
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xFFFFFFFF, v[j], h, 32);
            v[j] = (lane & h) ? o - v[j] : v[j] + o;
        }
    }
    float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b;
    v[1] = a - b;
    v[2] = c + d;
    v[3] = c - d;
    a = v[0]; b = v[1]; c = v[2]; d = v[3];
    v[0] = a + c;
    v[2] = a - c;
    v[1] = b + d;
    v[3] = b - d;
}

#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4))
#define MMH_DPP_SUMS
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4))

#if defined(MMH_DPP_SUMS)
// v + v of lane ^ m inside each row of 16 lanes (DPP quad_perm for m = 1, 2, row_xmask for 4, 8)
template <int m>
static __device__ __forceinline__ float mmh_add_xor(const float v) {
    constexpr int ctrl = m == 1 ? 0xB1 : m == 2 ? 0x4E : 0x160 + m;
    return v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xF, 0xF, false));
}
#endif // defined(MMH_DPP_SUMS)

// the sum over the 16 lanes of each half of the wave (xor butterfly, the same value in every lane)
static __device__ __forceinline__ float mmh_sum16(float v) {
#if defined(MMH_DPP_SUMS)
    v = mmh_add_xor<1>(v);
    v = mmh_add_xor<2>(v);
    v = mmh_add_xor<4>(v);
    return mmh_add_xor<8>(v);
#else
#pragma unroll
    for (int m = 1; m < 16; m *= 2) {
        v += __shfl_xor_sync(0xFFFFFFFF, v, m, 32);
    }
    return v;
#endif // defined(MMH_DPP_SUMS)
}

// the sum over the 32 lanes of the wave, the same value in every lane
static __device__ __forceinline__ float mmh_sum32(float v) {
    v = mmh_sum16(v);
#if defined(MMH_DPP_SUMS)
    return v + __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
#else
    return v + __shfl_xor_sync(0xFFFFFFFF, v, 16, 32);
#endif // defined(MMH_DPP_SUMS)
}

// fp16 GEMV input: one 128-value block v (value c = 32*j + lane) rounded to fp16 (saturated to the finite range, NaN
// kept) into the prologue layout at xd, and the F32 sums of the rounded values of its 8 slices of 16
// (k = 16*i .. 16*i + 15) at xs[i]
static __device__ __forceinline__ void mmh_store_h16(const float v[4], const int lane, half * xd, float * xs) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 32*j + lane;
        const half h = __float2half_rn(fabsf(v[j]) > 65504.0f ? copysignf(65504.0f, v[j]) : v[j]);
        xd[16*(c/16) + 4*((c % 8)/2) + 2*((c % 16)/8) + c % 2] = h;
        const float s = mmh_sum16(__half2float(h));
        if (lane % 16 == 0) {
            xs[2*j + lane/16] = s;
        }
    }
}

// layout of H(rot_in * x), per row and 16 values of k, for g = 0..3: k = 2g, 2g + 1, 2g + 8, 2g + 9; F32, or with f16
// fp16 (mmh_store_h16) and also the F32 sums of the rounded values of each row over the n_ranges k ranges of kper
// 16-value slices of the GEMV waves (xsum[n_ranges*row + range], from the slice sums in dynamic LDS)
// The prologue also clears the k-split tickets of the GEMV that follows it (zero, n_zero).
template <bool f16>
static __global__ void __launch_bounds__(256) mmh_prologue(const mmh_params p, half * __restrict__ xh,
        int * __restrict__ zero, const int n_zero, float * __restrict__ xsum, const int n_ranges, const int kper) {
    extern __shared__ float s_slice[]; // f16: the sum of each 16 values of k

    const int r    = blockIdx.x;
    const int lane = threadIdx.x % 32;
    const int wave = threadIdx.x / 32;

    for (int i = r*blockDim.x + threadIdx.x; i < n_zero; i += gridDim.x*blockDim.x) {
        zero[i] = 0;
    }
    if (threadIdx.x == 0) {
        mmh_check_ids(p, r);
    }

    const int e = mmh_expert(p, r);
    const float * src = mmh_src_row(p, r);
    const char  * rin = p.rot_in + e*p.rin_nb1;

    for (int64_t c0 = 128*wave; c0 < p.k; c0 += 128*(blockDim.x/32)) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t c = c0 + 32*j + lane;
            v[j] = src[c]*mmh_rot(rin, p.rin_f16, c);
        }
        mmh_fwht(v, lane);
        if constexpr (f16) {
            mmh_store_h16(v, lane, xh + p.k*r + c0, s_slice + c0/16);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t c = c0 + 32*j + lane;
                ((float *) xh)[p.k*r + 16*(c/16) + 4*((c % 8)/2) + 2*((c % 16)/8) + c % 2] = v[j];
            }
        }
    }

    if constexpr (f16) {
        __syncthreads();
        const int kslices = p.k/16;
        for (int t = wave; t < n_ranges; t += blockDim.x/32) {
            float sum = 0.0f;
            for (int i = t*kper + lane; i < min(kslices, (t + 1)*kper); i += 32) {
                sum += s_slice[i];
            }
            sum = mmh_sum32(sum);
            if (lane == 0) {
                xsum[(int64_t) n_ranges*r + t] = sum;
            }
        }
    }
}

// rows grouped by expert: rows_sorted, and items (expert, first row, row count <= mt)
// one block, counts in LDS by atomics, so the order inside one expert is arbitrary; each row is computed alone
static __global__ void __launch_bounds__(1024) mmh_route(const mmh_params p, const int mt,
        int * __restrict__ eid, int * __restrict__ rank, int * __restrict__ rows_sorted, int * __restrict__ items,
        int * __restrict__ n_items) {
    __shared__ int s_count[MMH_MAX_EXPERTS];
    __shared__ int s_offs[MMH_MAX_EXPERTS];
    __shared__ int s_rows[1024];
    __shared__ int s_items[1024];

    const int tid = threadIdx.x;
    const int nth = blockDim.x;

    for (int64_t e = tid; e < p.n_exp; e += nth) {
        s_count[e] = 0;
    }
    __syncthreads();

    // eid and rank of row r are written and read by the same thread
    for (int r = tid; r < p.n_rows; r += nth) {
        const int e = mmh_expert(p, r);
        eid[r]  = e;
        rank[r] = atomicAdd(&s_count[e], 1);
    }
    __syncthreads();

    // each thread scans a contiguous range of experts
    const int64_t per = (p.n_exp + nth - 1)/nth;
    const int64_t e0  = std::min<int64_t>(p.n_exp, tid*per);
    const int64_t e1  = std::min<int64_t>(p.n_exp, e0 + per);
    int sum_rows  = 0;
    int sum_items = 0;
    for (int64_t e = e0; e < e1; ++e) {
        sum_rows  += s_count[e];
        sum_items += (s_count[e] + mt - 1)/mt;
    }
    s_rows[tid]  = sum_rows;
    s_items[tid] = sum_items;
    __syncthreads();
    for (int h = 1; h < nth; h *= 2) {
        const int a = tid >= h ? s_rows[tid - h]  : 0;
        const int b = tid >= h ? s_items[tid - h] : 0;
        __syncthreads();
        s_rows[tid]  += a;
        s_items[tid] += b;
        __syncthreads();
    }
    int row  = s_rows[tid]  - sum_rows;
    int item = s_items[tid] - sum_items;
    for (int64_t e = e0; e < e1; ++e) {
        const int c = s_count[e];
        s_offs[e] = row;
        for (int i = 0; i < c; i += mt) {
            items[3*item + 0] = (int) e;
            items[3*item + 1] = row + i;
            items[3*item + 2] = min(mt, c - i);
            ++item;
        }
        row += c;
    }
    if (tid == nth - 1) {
        *n_items = s_items[tid];
    }
    __syncthreads();

    for (int r = tid; r < p.n_rows; r += nth) {
        rows_sorted[s_offs[eid[r]] + rank[r]] = r;
    }
}

// EXL3: 16x16 tiles of 256 positions, position p of a tile ends at bit ((p + 1)*b2)/2 of a ring of 32-bit words read
// MSB first, its state is the 16-bit window that ends there (b2 = 2*bits). Lane l decodes positions 8l .. 8l + 7:
// column c0 = l/4 and c0 + 8, k = 2*(l%4) + {0, 1, 8, 9}, so its 8 windows sit in 3 consecutive words of the ring.
template <int b2>
struct mmh_exl3 {
    static constexpr int words      = 4*b2;
    static constexpr int tile_bytes = 16*b2;

    int i0, i1, i2; // word index of the 3 words of this lane
    int o;          // bit offset of the first window in word i0

    __device__ __forceinline__ explicit mmh_exl3(const int lane) {
        const int s0 = (((8*lane + 1)*b2) >> 1) - 16 + 128*b2;
        const int wb = s0/32;
        i0 = wb % words;
        i1 = (wb + 1) % words;
        i2 = (wb + 2) % words;
        o  = s0 % 32;
    }

    // end of window j relative to the start of window 0 of the lane
    static constexpr int end(const int j) {
        return (((j + 1)*b2) >> 1) - (b2 >> 1) + 16;
    }

    // whether the 8 windows of every lane end within its first 2 words (then the third word is not read)
    static constexpr bool fits_two_words() {
        for (int lane = 0; lane < 32; ++lane) {
            if (((((8*lane + 1)*b2) >> 1) - 16 + 128*b2) % 32 + end(7) > 64) {
                return false;
            }
        }
        return true;
    }
    static constexpr bool two_words = fits_two_words();
};

// the low 32 bits of (hi:lo) >> s, 0 <= s < 32
static __device__ __forceinline__ uint32_t mmh_funnel(const uint32_t hi, const uint32_t lo, const int s) {
#if defined(GGML_USE_HIP)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return __funnelshift_r(lo, hi, s);
#endif // defined(GGML_USE_HIP)
}

#if defined(GGML_USE_HIP)
typedef unsigned short mmh_u16x2 __attribute__((ext_vector_type(2)));
#endif // defined(GGML_USE_HIP)

// the trellis hash x*c mod 2^32 of the 16-bit state x (the low 16 bits of s, the bits above are ignored).
// HIP: x*(c mod 2^16) + ((x*(c >> 16)) mod 2^16) << 16, a packed 16-bit multiply and a 24-bit multiply-add: two
// full-rate instructions instead of v_mul_lo_u32 (a quarter of the rate).
template <uint32_t c>
static __device__ __forceinline__ uint32_t mmh_trellis_hash(const uint32_t s) {
#if defined(GGML_USE_HIP)
    const mmh_u16x2 xv = { (unsigned short) s, (unsigned short) s };
    const mmh_u16x2 cv = { 0, (unsigned short) (c >> 16) };
    const mmh_u16x2 tv = xv*cv;
    uint32_t t;
    memcpy(&t, &tv, sizeof(t));
    return (s & 0xFFFFu)*(c & 0xFFFFu) + t;
#else
    return (s & 0xFFFFu)*c;
#endif // defined(GGML_USE_HIP)
}

// mul1 codebook: value = fp16(u*k_inv + k_bias) of u = byte_sum(state*0x83DCD12D) + 1024, an integer in [1024, 2044]
#define MMH_MUL1_KINV 0.00676727294921875f // fp16 0x1EEE
#define MMH_MUL1_BIAS (-10.3828125f)       // fp16 0xC931

// two values u of the mul1 codebook as half2 (exact: 1024 + byte sum, the fp16 bit pattern 0x6400 + byte sum)
static __device__ __forceinline__ uint32_t mmh_mul1_u_pair(const uint32_t s0, const uint32_t s1) {
    const uint32_t p0 = mmh_trellis_hash<0x83DCD12Du>(s0);
    const uint32_t p1 = mmh_trellis_hash<0x83DCD12Du>(s1);
#if defined(GGML_USE_HIP)
    return __builtin_amdgcn_sad_hi_u8(p1, 0u, __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u));
#else
    return __dp4a(p0, 0x01010101u, 0x6400u) | (__dp4a(p1, 0x01010101u, 0x6400u) << 16);
#endif
}

// two mul1 codebook values as half2: fp16(u*k_inv + k_bias), one fp16 rounding
static __device__ __forceinline__ uint32_t mmh_mul1_pair(const uint32_t s0, const uint32_t s1) {
    return mmh_as_u32(__hfma2(mmh_as_half2(mmh_mul1_u_pair(s0, s1)), mmh_as_half2(0x1EEE1EEEu), mmh_as_half2(0xC931C931u)));
}

// twice the bits of the EXL3 mul1 types (0 for other types)
static constexpr int mmh_exl3_b2(const ggml_type type) {
    return type == GGML_TYPE_EXL3_M5 ? 10 : type == GGML_TYPE_EXL3_M6 ? 12 : type == GGML_TYPE_EXL3_M2H ? 5 : 0;
}

static __device__ __forceinline__ uint32_t mmh_lane_word(const uint32_t v, const int src) {
#if defined(GGML_USE_HIP)
    return (uint32_t) __builtin_amdgcn_ds_bpermute(4*src, (int) v);
#else
    return __shfl_sync(0xFFFFFFFF, v, src, 32);
#endif // defined(GGML_USE_HIP)
}

// one lane's share of the 16x16 tile (kt, nt) of a 128-row group, as half2 over k, k + 1:
// out[0] = (c0, r0), out[1] = (c0, r0 + 8), out[2] = (c0 + 8, r0), out[3] = (c0 + 8, r0 + 8), r0 = 2*(lane%4)
// fetch() only loads, so the loads can be issued ahead.
// coal: the wave loads each tile once, one word per lane, and decode() takes the 3 words of a lane from their
// lanes (ds_bpermute) instead of 3 loads per lane of the whole tile: fewer memory instructions, more LDS-unit work.
template <ggml_type type, bool coal>
struct mmh_weight {
    static constexpr int  b2    = mmh_exl3_b2(type);
    static constexpr int  words = 4*b2; // 32-bit words of a tile
    static constexpr bool two   = mmh_exl3<b2>::two_words; // the lane reads 2 words of 3
    static constexpr int  n_raw = coal ? (words > 32 ? 2 : 1) : two ? 2 : 3;

    struct raw {
        uint32_t v[n_raw];
    };

    const char * group; // wave-uniform base of the 128-row group
    int          off[3]; // the 3 words of this lane in a tile
    int          o;      // bit offset of the first window in the first word
    int          lane;

    __device__ __forceinline__ mmh_weight(const char * group, const int lane) : group(group), lane(lane) {
        const mmh_exl3<b2> c(lane);
        off[0] = c.i0; off[1] = c.i1; off[2] = c.i2; o = c.o;
    }

    __device__ __forceinline__ raw fetch(const int kt, const int nt) const {
        raw r;
        const uint32_t * t = (const uint32_t *) (group + (int64_t) (8*kt + nt)*mmh_exl3<b2>::tile_bytes);
        if constexpr (coal) {
            r.v[0] = t[words >= 32 ? lane : lane % words];
            if constexpr (words > 32) {
                r.v[1] = t[32 + lane % (words - 32)];
            }
        } else {
#pragma unroll
            for (int i = 0; i < n_raw; ++i) {
                r.v[i] = t[off[i]];
            }
        }
        return r;
    }

    // coal: word i of the tile
    __device__ __forceinline__ uint32_t word(const raw & r, const int i) const {
        if constexpr (words > 32) {
            const uint32_t a = mmh_lane_word(r.v[0], i & 31);
            const uint32_t b = mmh_lane_word(r.v[1 % n_raw], (i - 32) & 31);
            return i < 32 ? a : b;
        } else {
            return mmh_lane_word(r.v[0], i);
        }
    }

    // u: the values u of the codebook (the affine map is applied by the caller), otherwise the weight values
    template <bool u>
    __device__ __forceinline__ void decode(const raw & r, uint32_t out[4]) const {
        uint32_t w0, w1, w2;
        if constexpr (coal) {
            w0 = word(r, off[0]);
            w1 = word(r, off[1]);
            w2 = two ? 0 : word(r, off[2]);
        } else {
            w0 = r.v[0];
            w1 = r.v[1 % n_raw];
            w2 = two ? 0 : r.v[2 % n_raw];
        }
        // the 96 bits of the 3 words from the first window of the lane on; windows only need their low 16 bits right.
        // o is never 0 for the EXL3 bit widths, so 32 - o is a valid alignbit shift (no 64-bit shifts)
        const uint32_t v0 = mmh_funnel(w0, w1, 32 - o);
        const uint32_t v1 = mmh_funnel(w1, w2, 32 - o);
        const uint32_t v2 = w2 << o;
        uint32_t st[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = mmh_exl3<b2>::end(j);
            st[j] = e <= 32 ? v0 >> (32 - e) : e < 64 ? mmh_funnel(v0, v1, 64 - e) : e == 64 ? v1 :
                e < 96 ? mmh_funnel(v1, v2, 96 - e) : v2;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = u ? mmh_mul1_u_pair(st[2*i], st[2*i + 1]) : mmh_mul1_pair(st[2*i], st[2*i + 1]);
        }
    }
};

// one pass of the GEMV over the k range [kb, ke) of a wave for the rows rowp[0 .. nc - 1] (nc <= rows): stages the input
// (fused), decodes each tile once for all rows and leaves the row sums of the wave's 16 columns in s_part[ksp].
// h16: fp16 input (8 bytes per lane and 16 k) and v_dot2 products of the codebook values u, then
// applies the affine map once to the sums: k_inv*sum(u*x) + k_bias*sum(x), sum(x) over [kb, ke) from the staged slice
// sums (fused) or the range sums of the prologue (xsum: this wave's range of row 0, rows n_ranges apart).
template <ggml_type type, int rows, bool fused, bool coal, int srows, bool h16>
static __device__ __forceinline__ void mmh_gemv_pass(const mmh_params & p, const mmh_weight<type, coal> & wl,
        const void * __restrict__ xh, const float * __restrict__ xsum, const int n_ranges, float4 * s_xf,
        float (*s_part)[srows][MMH_NG], const int * rowp, const int nc, const int e, const int kb, const int ke,
        const int kslices, const int koff, const int nks, const int lane, const int wave, const int nt, const int ksp) {
    typedef mmh_weight<type, coal> wtype;
    typedef typename std::conditional<h16, uint2, float4>::type xtype;
    constexpr int pf = rows <= 2 ? 4 : 2;
    // the first weight loads go out before the input (the fused staging does not wait for them). Tile indices past
    // the range are clamped to its last tile, so that the k loop below loads without conditions (its ring of pf
    // loads stays in fixed registers and each step waits only for its own load)
    typename wtype::raw wr[pf];
    if (kb < ke) {
#pragma unroll
        for (int d = 0; d < pf; ++d) {
            wr[d] = wl.fetch(min(kb + d, ke - 1), nt);
        }
    }

    // input row bases are wave-uniform, the lane adds its 16-byte (h16: 8-byte) group of each 16 k
    const xtype * xr[rows];
    float sx[rows]; // h16, prologue: the range sum of row i
    if constexpr (fused) {
        // as mmh_prologue<true, h16>: one 128-value block of one row per wave and pass; the waves of the block
        // read the previous rows only before the barrier after their k loop. The slice sums follow the rows.
        float * s_xs = (float *) ((char *) s_xf + (size_t) srows*nks*4*sizeof(xtype));
        const char * rin = p.rot_in + e*p.rin_nb1;
        const int nch = nks/8;
        for (int t = wave; t < nc*nch; t += blockDim.x/32) {
            const int i  = t/nch;
            const int ch = t % nch;
            const float * src = mmh_src_row(p, rowp[i]) + 16*koff + 128*ch;
            const char  * rc  = rin + (16*koff + 128*ch)*(p.rin_f16 ? 2 : 4);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 32*j + lane;
                v[j] = src[c]*mmh_rot(rc, p.rin_f16, c);
            }
            mmh_fwht(v, lane);
            if constexpr (h16) {
                mmh_store_h16(v, lane, (half *) s_xf + (16*nks*i + 128*ch), s_xs + (nks*i + 8*ch));
            } else {
                float * xd = (float *) s_xf + (16*nks*i + 128*ch);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 32*j + lane;
                    xd[16*(c/16) + 4*((c % 8)/2) + 2*((c % 16)/8) + c % 2] = v[j];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            xr[i] = (const xtype *) s_xf + 4*nks*(i < nc ? i : 0) + lane % 4;
        }
    } else {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int64_t r = mmh_uniform(rowp[i < nc ? i : 0]);
            xr[i] = (const xtype *) xh + r*(4*kslices) + lane % 4;
            if constexpr (h16) {
                sx[i] = xsum[r*n_ranges];
            }
        }
    }

    float acc[rows][2];
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        acc[i][0] = 0.0f;
        acc[i][1] = 0.0f;
    }

    // the input of the next xpf steps (slot d % xpf holds step kt + d): staged in LDS (fused) for several rows only one
    // step ahead, from global memory (prologue) two steps ahead; fewer registers than the ring of pf weight loads
    constexpr int xpf = fused ? (rows > 1 ? 1 : pf) : 2;
    xtype xv[xpf][rows];
    if (kb < ke) {
#pragma unroll
        for (int d = 0; d < xpf; ++d) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                if (rows == 1 || i < nc) {
                    xv[d][i] = xr[i][4*(min(kb + d, ke - 1) - koff)];
                }
            }
        }
    }

    // one k step: decode the tile and add its products to the rows
    auto step = [&](const typename wtype::raw & cw, const xtype (&cx)[rows]) {
        uint32_t wf[4];
        wl.template decode<h16>(cw, wf);
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if (rows == 1 || i < nc) {
                const xtype x = cx[i];
                float a0 = acc[i][0];
                float a1 = acc[i][1];
                if constexpr (h16) {
                    a0 = mmh_dot2(wf[0], x.x, a0);
                    a0 = mmh_dot2(wf[1], x.y, a0);
                    a1 = mmh_dot2(wf[2], x.x, a1);
                    a1 = mmh_dot2(wf[3], x.y, a1);
                } else {
                    a0 = mmh_fma2(wf[0], x.x, x.y, a0);
                    a0 = mmh_fma2(wf[1], x.z, x.w, a0);
                    a1 = mmh_fma2(wf[2], x.x, x.y, a1);
                    a1 = mmh_fma2(wf[3], x.z, x.w, a1);
                }
                acc[i][0] = a0;
                acc[i][1] = a1;
            }
        }
    };

    // whole groups of pf steps: slot d holds step kt + d and is refilled with step kt + d + pf (clamped)
    int kt = kb;
    for (; kt + pf <= ke; kt += pf) {
#pragma unroll
        for (int d = 0; d < pf; ++d) {
            const typename wtype::raw cw = wr[d];
            xtype cx[rows];
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                cx[i] = xv[d % xpf][i];
            }
            const int kn = min(kt + d + pf, ke - 1);
            wr[d] = wl.fetch(kn, nt);
            const int kx = min(kt + d + xpf, ke - 1);
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                if (rows == 1 || i < nc) {
                    xv[d % xpf][i] = xr[i][4*(kx - koff)];
                }
            }
            step(cw, cx);
        }
    }
    // the last ke - kt < pf steps, already loaded in slots 0 ..
#pragma unroll
    for (int d = 0; d < pf - 1; ++d) {
        if (kt + d < ke) {
            xtype cx[rows];
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                if (rows == 1 || i < nc) {
                    cx[i] = d < xpf ? xv[d % xpf][i] : xr[i][4*(kt + d - koff)];
                }
            }
            step(wr[d], cx);
        }
    }

#pragma unroll
    for (int i = 0; i < rows; ++i) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            acc[i][c] += __shfl_xor_sync(0xFFFFFFFF, acc[i][c], 1, 32);
            acc[i][c] += __shfl_xor_sync(0xFFFFFFFF, acc[i][c], 2, 32);
        }
        if constexpr (h16) {
            if (rows == 1 || i < nc) {
                if constexpr (fused) {
                    // the staged slice sums of row i (after the staged rows)
                    const float * xs = (const float *) ((const char *) s_xf + (size_t) srows*nks*4*sizeof(xtype)) + nks*i - koff;
                    float sum = 0.0f;
                    for (int t = kb + lane; t < ke; t += 32) {
                        sum += xs[t];
                    }
                    sx[i] = mmh_sum32(sum);
                }
                const float b = MMH_MUL1_BIAS*sx[i];
                acc[i][0] = fmaf(MMH_MUL1_KINV, acc[i][0], b);
                acc[i][1] = fmaf(MMH_MUL1_KINV, acc[i][1], b);
            }
        }
        if (i < nc && lane % 4 == 0) {
            s_part[ksp][i][16*nt + lane/4]     = acc[i][0];
            s_part[ksp][i][16*nt + lane/4 + 8] = acc[i][1];
        }
    }
}

// GEMV: a block of 8*ksplit waves owns one 128-row group g (blockIdx.x) of one expert, for the k range blockIdx.z of
// gridDim.z; wave = column tile nt + 8*k split. Its rows come from the routing pass (items) or are collected here: with
// ids, block y is row y and runs only if y is the first row of its expert, then for every row of that expert. The
// weight and input loads of the next pf k steps are in flight while a step is decoded. With a k split over blocks,
// each block stores its partial sums and the last block of the group adds them in k order, then runs the epilogue;
// it also resets its ticket, so that tickets that start at zero stay zero between ops.
// fused: no prologue, the block writes H(rot_in * x) of its rows for the 128-value blocks of its k range to LDS (the
// same values as the prologue), and its tickets must be zero when it starts. coal: see mmh_weight.
// h16: fp16 input, see mmh_gemv_pass (xsum: the range sums of the prologue, mul1).
template <ggml_type type, int rows, bool fused, bool coal, bool h16>
static __global__ void __launch_bounds__(1024) mmh_gemv(const mmh_params p, const char * __restrict__ w,
        const void * __restrict__ xh, const float * __restrict__ xsum, const int * __restrict__ items,
        const int * __restrict__ n_items, const int * __restrict__ rows_sorted, const int ksplit,
        float * __restrict__ part, int * __restrict__ tickets, const int max_chunks) {
    typedef mmh_weight<type, coal> wtype;
    extern __shared__ float4 s_xf[]; // fused: rows x staged k slices x 4 float4 (h16: 4 uint2, then the slice sums)

    __shared__ int   s_rows[MMH_GEMV_LIST];
    __shared__ int   s_eid[MMH_GEMV_LIST];
    __shared__ int   s_wcount[32];
    __shared__ int   s_last;
    __shared__ float s_part[4][rows][MMH_NG];

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int wave = mmh_uniform(tid / 32);
    const int nt   = wave % 8;
    const int ksp  = wave / 8;
    const int g    = blockIdx.x;

    int e;
    int nr;
    const int * rowp;
    if (items) {
        if ((int) blockIdx.y >= *n_items) {
            return;
        }
        e    = items[3*blockIdx.y + 0];
        rowp = rows_sorted + items[3*blockIdx.y + 1];
        nr   = items[3*blockIdx.y + 2];
    } else {
        // n_rows <= MMH_GEMV_LIST here: the expert of every row, once
        for (int r = tid; r < p.n_rows; r += blockDim.x) {
            s_eid[r] = mmh_expert(p, r);
            if (fused && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                mmh_check_ids(p, r); // no prologue
            }
        }
        __syncthreads();
        const int y = blockIdx.y;
        e = p.ids ? s_eid[y] : y;
        if (p.ids) {
            bool dup = false;
            for (int r = tid; r < y; r += blockDim.x) {
                dup = dup || s_eid[r] == e;
            }
            if (__syncthreads_or(dup)) {
                return;
            }
        }
        // ordered compaction of the rows of expert e
        int n = 0;
        for (int r0 = p.ids ? y : 0; r0 < p.n_rows; r0 += blockDim.x) {
            const int r = r0 + tid;
            const bool hit = r < p.n_rows && s_eid[r] == e;
#if defined(GGML_USE_HIP)
            const uint64_t mask = __ballot(hit);
            const int before = __popcll(mask & ((1ull << lane) - 1));
            const int count  = __popcll(mask);
#else
            const uint32_t mask = __ballot_sync(0xFFFFFFFF, hit);
            const int before = __popc(mask & ((1u << lane) - 1));
            const int count  = __popc(mask);
#endif
            if (lane == 0) {
                s_wcount[wave] = count;
            }
            __syncthreads();
            int offs = n;
            for (int i = 0; i < wave; ++i) {
                offs += s_wcount[i];
            }
            if (hit && offs + before < MMH_GEMV_LIST) {
                s_rows[offs + before] = r;
            }
            for (int i = 0; i < (int) blockDim.x/32; ++i) {
                n += s_wcount[i];
            }
            __syncthreads();
        }
        nr   = min(n, MMH_GEMV_LIST);
        rowp = s_rows;
    }
    e = mmh_uniform(e);

    const int kz      = blockIdx.z;
    const int kblocks = gridDim.z;
    const int kslices = p.k/16;
    const int per     = (kslices + kblocks*ksplit - 1)/(kblocks*ksplit);
    const int kb      = (kz*ksplit + ksp)*per;
    const int ke      = min(kslices, kb + per);

    // fused: the k slices of the 128-value blocks that hold the k range of the block, from koff
    const int kb_blk = min(kslices, kz*ksplit*per);
    const int koff   = fused ? kb_blk/8*8 : 0;
    const int nks    = fused ? (min(kslices, kb_blk + ksplit*per) + 7)/8*8 - koff : 0;

    const wtype wl(mmh_weight_matrix(p, w, mmh_plane(p, rowp[0], e)) + (int64_t) g*MMH_NG*p.nb01, lane);
    // h16 with the prologue: the range sums of this wave (range kz*ksplit + ksp of kblocks*ksplit)
    int           n_ranges = 0;
    const float * xsr      = nullptr;
    if constexpr (h16 && !fused) {
        n_ranges = kblocks*ksplit;
        xsr      = xsum + (kz*ksplit + ksp);
    }
    const char * rout = p.rot_out + e*p.rout_nb1 + (int64_t) g*MMH_NG*p.rout_nb0;

    for (int i0 = 0; i0 < nr; i0 += rows) {
        const int nc = min(rows, nr - i0);

        // a pass decodes each tile once for all its rows; a single row (an expert of one token) takes the one-row pass,
        // whose registers allow the deeper prefetch
        if (rows > 1 && nc == 1) {
            mmh_gemv_pass<type, 1, fused, coal, rows, h16>(p, wl, xh, xsr, n_ranges, s_xf, s_part, rowp + i0, nc, e, kb, ke,
                kslices, koff, nks, lane, wave, nt, ksp);
        } else {
            mmh_gemv_pass<type, rows, fused, coal, rows, h16>(p, wl, xh, xsr, n_ranges, s_xf, s_part, rowp + i0, nc, e, kb, ke,
                kslices, koff, nks, lane, wave, nt, ksp);
        }
        __syncthreads();

        if (kblocks > 1) {
            for (int i = wave; i < nc; i += blockDim.x/32) {
                float * dp = part + (((int64_t) rowp[i0 + i]*gridDim.x + g)*kblocks + kz)*MMH_NG;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sum = 0.0f;
                    for (int s = 0; s < ksplit; ++s) {
                        sum += s_part[s][i][32*j + lane];
                    }
                    dp[32*j + lane] = sum;
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int64_t t = ((int64_t) blockIdx.y*gridDim.x + g)*max_chunks + i0/rows;
                const bool last = atomicAdd(&tickets[t], 1) == kblocks - 1;
                if (last) {
                    tickets[t] = 0;
                }
                s_last = last;
            }
            __syncthreads();
            if (!s_last) {
                continue;
            }
            __threadfence();
        }

        for (int i = wave; i < nc; i += blockDim.x/32) {
            const int r = rowp[i0 + i];
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float sum = 0.0f;
                if (kblocks > 1) {
                    const float * dp = part + ((int64_t) r*gridDim.x + g)*kblocks*MMH_NG + 32*j + lane;
                    for (int z = 0; z < kblocks; ++z) {
                        sum += dp[z*MMH_NG];
                    }
                } else {
                    for (int s = 0; s < ksplit; ++s) {
                        sum += s_part[s][i][32*j + lane];
                    }
                }
                v[j] = sum;
            }
            mmh_fwht(v, lane);
            float * out = mmh_dst_row(p, r) + (int64_t) g*MMH_NG;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 32*j + lane;
                out[c] = v[j]*mmh_rot(rout, p.rout_f16, c*(p.rout_nb0/(p.rout_f16 ? 2 : 4)));
            }
        }
        __syncthreads();
    }
}

bool ggml_cuda_mul_mat_had_supported(const ggml_tensor * op, const int warp_size) {
    const ggml_tensor * w       = op->src[0];
    const ggml_tensor * b       = op->src[1];
    const ggml_tensor * rot_in  = op->src[3];
    const ggml_tensor * rot_out = op->src[4];

    return warp_size == 32 && ggml_is_exl3(w->type) && ggml_get_op_params_i32(op, 0) == MMH_NG &&
        b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float) && op->type == GGML_TYPE_F32 &&
        rot_in->nb[0] == ggml_type_size(rot_in->type) && rot_out->nb[0] == ggml_type_size(rot_out->type) &&
        rot_in->ne[1] <= MMH_MAX_EXPERTS && ggml_nrows(op) <= INT_MAX/2 &&
        rot_in->ne[1] + ggml_nrows(op)/8 + 1 <= 65535; // max_items of mmh_launch_routed
}

int32_t ggml_cuda_mul_mat_had_take_error(ggml_backend_cuda_context & ctx) {
    int32_t * err = ctx.mmh_err;
    if (err == nullptr) {
        return 0;
    }
    const int32_t res = (err[0] ? 1 : 0) | (err[1] ? 2 : 0);
    err[0] = 0;
    err[1] = 0;
    return res;
}

// k-split tickets of the fused GEMV: all zero between ops, as the last block of each group resets its ticket
static int * mmh_fused_tickets(ggml_backend_cuda_context & ctx) {
    int *& t = ctx.mmh_tickets[ctx.curr_stream_no];
    if (t == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &t, MMH_TICKETS*sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(t, 0, MMH_TICKETS*sizeof(int), ctx.stream()));
    }
    return t;
}

// the inline GEMV; coal only with ids, where it measured faster
template <ggml_type type, int rows, bool h16>
static void mmh_launch_gemv(const bool fused, const bool coal, const dim3 grid, const int ksplit, const size_t lds,
        cudaStream_t stream, const mmh_params & p, const char * w, const void * xh, const float * xsum,
        float * part, int * tickets, const int max_chunks) {
    auto launch = [&](auto kernel) {
        kernel<<<grid, 256*ksplit, fused ? lds : 0, stream>>>(p, w, xh, xsum, nullptr, nullptr, nullptr, ksplit, part, tickets, max_chunks);
    };
    if (fused) {
        coal ? launch(mmh_gemv<type, rows, true, true, h16>) : launch(mmh_gemv<type, rows, true, false, h16>);
    } else {
        coal ? launch(mmh_gemv<type, rows, false, true, h16>) : launch(mmh_gemv<type, rows, false, false, h16>);
    }
}

// few tokens (ids) or few rows per weight matrix: each block collects its rows itself
template <ggml_type type, bool h16>
static void mmh_launch_inline(ggml_backend_cuda_context & ctx, const mmh_params & p, const char * w, const int64_t n_groups) {
    cudaStream_t stream = ctx.stream();

    // rows per weight matrix, for the rows of a pass
    const int64_t used    = p.ids ? std::min(p.n_rows, p.n_exp) : p.n_exp;
    const int64_t per_exp = (p.n_rows + used - 1)/used;
    const int64_t n_items = p.ids ? p.n_rows : p.n_exp;
    // with ids, an expert of several tokens is decoded once for up to MMH_GEMV_IDS_ROWS of its rows per pass (an
    // expert of one token takes the one-row pass of the same kernel)
    const int     rows    = p.ids && p.ne2 > 1 ? (p.ne2 <= 2 ? MMH_GEMV_IDS_ROWS_2TOK : MMH_GEMV_IDS_ROWS) :
                            (int) std::min<int64_t>(MMH_GEMV_TOKENS, per_exp);

    // k split S = ksplit*kblocks: the power of 2 nearest (in log scale) to the split that gives about
    // MMH_GEMV_WAVES waves, with at least MMH_GEMV_MIN_KSLICES k slices per wave; S >= 2 splits k over 2 waves of
    // a block and S/2 blocks (small blocks fill the CUs better than blocks of 4 k splits)
    const int64_t kslices = p.k/16;
    const double  want    = (double) MMH_GEMV_WAVES/(8.0*(double) (n_groups*used));
    int split = 1;
    while (split < MMH_GEMV_MAX_SPLIT && want >= 1.41421356*split && kslices >= MMH_GEMV_MIN_KSLICES*2*split) {
        split *= 2;
    }
    // with ids and more than one token an expert can have several rows, which a block runs one after the other:
    // two waves per k range keep that chain short
    if (p.ids && p.ne2 > 1 && split < 2 && kslices >= 4*MMH_GEMV_MIN_KSLICES) {
        split = 2;
    }
    const int ksplit  = split >= 2 ? 2 : 1;
    const int kblocks = split/ksplit;

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    ggml_cuda_pool_alloc<int>   tickets(ctx.pool());
    ggml_cuda_pool_alloc<half>  xh(ctx.pool());
    ggml_cuda_pool_alloc<float> xsum(ctx.pool());
    const int max_chunks = (int) ((std::min<int64_t>(p.n_rows, MMH_GEMV_LIST) + rows - 1)/rows);
    const int n_tickets  = kblocks > 1 ? (int) (n_items*n_groups*max_chunks) : 0;
    const int rows_t     = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : 8;

    // fused: the k slices one block stages (at most one 128-value block more at each end of its range), LDS of
    // the staged rows beside the static LDS of the GEMV; the F32 size decides also for h16
    const int64_t per    = (kslices + kblocks*ksplit - 1)/(kblocks*ksplit);
    const int64_t nks    = std::min<int64_t>(kslices, (per*ksplit + 7)/8*8 + 8);
    const size_t  lds32  = (size_t) rows_t*nks*16*sizeof(float);
    const size_t  lds    = h16 ? (size_t) rows_t*nks*(16*sizeof(half) + sizeof(float)) : lds32;
    const size_t  lds_static = (size_t) (2*MMH_GEMV_LIST + 33)*sizeof(int) + (size_t) 4*rows_t*MMH_NG*sizeof(float);
    const bool    fused  = lds32 + lds_static <= MMH_FUSED_LDS && n_groups*used*kblocks <= MMH_FUSED_MAX_BLOCKS && n_tickets <= MMH_TICKETS;

    if (kblocks > 1) {
        part.alloc(p.n_rows*n_groups*kblocks*MMH_NG);
    }
    if (!fused) {
        xh.alloc((h16 ? 1 : 2)*p.n_rows*p.k);
        if (h16) {
            xsum.alloc(p.n_rows*split);
        }
        if (kblocks > 1) {
            tickets.alloc(n_tickets);
        }
        mmh_prologue<h16><<<p.n_rows, 256, h16 ? kslices*sizeof(float) : 0, stream>>>(p, xh.ptr, tickets.ptr, n_tickets, xsum.ptr, split, (int) per);
        CUDA_CHECK(cudaGetLastError());
    }
    int * tk = fused && kblocks > 1 ? mmh_fused_tickets(ctx) : tickets.ptr;

    const bool coal = p.ids != nullptr;
    const dim3 grid(n_groups, n_items, kblocks);
    switch (rows_t) {
        case 1:  mmh_launch_gemv<type, 1, h16>(fused, coal, grid, ksplit, lds, stream, p, w, xh.ptr, xsum.ptr, part.ptr, tk, max_chunks); break;
        case 2:  mmh_launch_gemv<type, 2, h16>(fused, coal, grid, ksplit, lds, stream, p, w, xh.ptr, xsum.ptr, part.ptr, tk, max_chunks); break;
        case 4:  mmh_launch_gemv<type, 4, h16>(fused, coal, grid, ksplit, lds, stream, p, w, xh.ptr, xsum.ptr, part.ptr, tk, max_chunks); break;
        default: mmh_launch_gemv<type, 8, h16>(fused, coal, grid, ksplit, lds, stream, p, w, xh.ptr, xsum.ptr, part.ptr, tk, max_chunks); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// many rows: a routing pass groups them by expert in items of 8
template <ggml_type type>
static void mmh_launch_routed(ggml_backend_cuda_context & ctx, const mmh_params & p, const char * w, const int64_t n_groups) {
    cudaStream_t stream = ctx.stream();
    constexpr int mt = 8;

    const int64_t used      = p.ids ? std::min(p.n_rows, p.n_exp) : p.n_exp;
    const int64_t max_items = used + p.n_rows/mt + 1;
    GGML_ASSERT(max_items <= 65535);

    ggml_cuda_pool_alloc<half> xh(ctx.pool(), 2*p.n_rows*p.k);
    ggml_cuda_pool_alloc<int>  route(ctx.pool(), 3*p.n_rows + 3*max_items + 1);
    int * eid         = route.get();
    int * rank        = eid + p.n_rows;
    int * rows_sorted = rank + p.n_rows;
    int * items       = rows_sorted + p.n_rows;
    int * n_items     = items + 3*max_items;

    mmh_prologue<false><<<p.n_rows, 256, 0, stream>>>(p, xh.get(), nullptr, 0, nullptr, 0, 0);
    CUDA_CHECK(cudaGetLastError());
    mmh_route<<<1, 1024, 0, stream>>>(p, mt, eid, rank, rows_sorted, items, n_items);
    CUDA_CHECK(cudaGetLastError());

    // the waves split k also for precision: a lane then sums at most a quarter of k
    const dim3 grid(n_groups, max_items, 1);
    const int ksplit = p.k/16 >= 64 ? 4 : p.k/16 >= 32 ? 2 : 1;
    mmh_gemv<type, mt, false, false, false><<<grid, 256*ksplit, 0, stream>>>(p, w, xh.get(), nullptr, items, n_items, rows_sorted, ksplit, nullptr, nullptr, 1);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type>
static void mmh_launch(ggml_backend_cuda_context & ctx, const mmh_params & p, const char * w, const int64_t n_groups, const bool f16) {
    const int64_t tokens = p.ids ? p.ne2 : (p.n_rows + p.n_exp - 1)/p.n_exp;
    if (p.n_rows > MMH_GEMV_LIST || tokens > MMH_GEMV_TOKENS) {
        mmh_launch_routed<type>(ctx, p, w, n_groups);
    } else if (f16 && (p.ids || tokens > 1) && p.k/16*sizeof(float) <= MMH_FUSED_LDS) {
        mmh_launch_inline<type, true>(ctx, p, w, n_groups);
    } else {
        mmh_launch_inline<type, false>(ctx, p, w, n_groups);
    }
}

void ggml_cuda_mul_mat_had(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w       = dst->src[0];
    const ggml_tensor * x       = dst->src[1];
    const ggml_tensor * ids     = dst->src[2];
    const ggml_tensor * rot_in  = dst->src[3];
    const ggml_tensor * rot_out = dst->src[4];
    const ggml_tensor * slots   = dst->src[5];

    mmh_params p;
    p.k         = w->ne[0];
    p.n_exp     = rot_in->ne[1];
    p.nb01      = w->nb[1];
    p.nb02      = w->nb[2];
    p.n_rows    = ggml_nrows(dst);
    p.ne1       = (int) dst->ne[1];
    p.ne2       = (int) dst->ne[2];
    p.nb1       = dst->nb[1];
    p.nb2       = dst->nb[2];
    p.nb3       = dst->nb[3];
    p.ne11      = (int) x->ne[1];
    p.nb11      = x->nb[1];
    p.nb12      = x->nb[2];
    p.nb13      = x->nb[3];
    p.bcast     = ids ? 1 : (int) (x->ne[2]/p.n_exp);
    p.ids       = ids ? (const int32_t *) ids->data : nullptr;
    p.ids_nb0   = ids ? ids->nb[0] : 0;
    p.ids_nb1   = ids ? ids->nb[1] : 0;
    p.x         = (const float *) x->data;
    p.rot_in    = (const char *) rot_in->data;
    p.rin_nb1   = rot_in->nb[1];
    p.rot_out   = (const char *) rot_out->data;
    p.rout_nb0  = rot_out->nb[0];
    p.rout_nb1  = rot_out->nb[1];
    p.dst       = (float *) dst->data;
    p.rin_f16   = rot_in->type == GGML_TYPE_F16;
    p.rout_f16  = rot_out->type == GGML_TYPE_F16;
    p.slots     = slots ? (const int32_t *) slots->data : nullptr;
    p.slots_nb0 = slots ? slots->nb[0] : 0;
    p.slots_nb1 = slots ? slots->nb[1] : 0;
    p.n_slots   = ggml_get_op_params_i32(dst, 1);

    if (p.n_rows == 0) {
        return;
    }
    if (ctx.mmh_err == nullptr) {
        CUDA_CHECK(cudaMallocHost((void **) &ctx.mmh_err, 2*sizeof(int32_t)));
        ctx.mmh_err[0] = 0;
        ctx.mmh_err[1] = 0;
    }
    p.err = ctx.mmh_err;

    const char *  wd       = (const char *) w->data;
    const int64_t n_groups = w->ne[1]/MMH_NG;
    const bool    f16      = ggml_get_op_params_i32(dst, 3) != GGML_PREC_F32;

    switch (w->type) {
        case GGML_TYPE_EXL3_M5:  mmh_launch<GGML_TYPE_EXL3_M5> (ctx, p, wd, n_groups, f16); break;
        case GGML_TYPE_EXL3_M6:  mmh_launch<GGML_TYPE_EXL3_M6> (ctx, p, wd, n_groups, f16); break;
        case GGML_TYPE_EXL3_M2H: mmh_launch<GGML_TYPE_EXL3_M2H>(ctx, p, wd, n_groups, f16); break;
        default:
            GGML_ABORT("unsupported MUL_MAT_HAD weight type %s", ggml_type_name(w->type));
    }
}
