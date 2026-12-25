#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "golem-hooks.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static float mul1(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    const uint32_t sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(
        (float) (1024 + sum) * ggml_fp16_to_fp32(0x1eee) + ggml_fp16_to_fp32(0xc931)));
}

static int test_codebook() {
    const ggml_type types[] = { GGML_TYPE_EXL3_M5, GGML_TYPE_EXL3_M6, GGML_TYPE_EXL3_M2H };
    for (ggml_type t : types) {
        for (uint8_t fill : { 0x00, 0xff }) {
            std::vector<uint8_t> group(128 * ggml_row_size(t, 128), fill);
            std::vector<ggml_fp16_t> out(128 * 128);
            ggml_exl3_decode_group(t, group.data(), 128, out.data());
            for (ggml_fp16_t v : out) {
                if (ggml_fp16_to_fp32(v) != mul1(fill ? 0xffff : 0)) {
                    fprintf(stderr, "%s: codebook mismatch\n", ggml_type_name(t));
                    return 1;
                }
            }
        }
    }
    return 0;
}

// written by scripts/exl3-golden.py from ExLlamaV3's reference decoder
struct golden {
    std::string name;
    ggml_type   type;
    int64_t     k;
    int64_t     n;
    int64_t     n_x;
    std::vector<uint8_t>     trellis; // safetensors order [K/16][N/16][tile]
    std::vector<ggml_fp16_t> suh;
    std::vector<ggml_fp16_t> svh;
    std::vector<ggml_fp16_t> w_hat;   // [K][N], before the rotations
    std::vector<float>       x;       // [n_x][K]
    std::vector<float>       y;       // [n_x][N]
};

template <typename T>
static bool read_vec(std::ifstream & f, std::vector<T> & v, size_t n) {
    v.resize(n);
    return (bool) f.read((char *) v.data(), n*sizeof(T));
}

static bool load_golden(const std::filesystem::path & path, golden & g) {
    std::ifstream f(path, std::ios::binary);
    char     magic[4];
    uint32_t h[4];
    if (!f.read(magic, 4) || memcmp(magic, "XGLD", 4) != 0 || !f.read((char *) h, sizeof(h))) {
        return false;
    }
    g.name = path.string();
    g.type = (ggml_type) h[0];
    g.k    = h[1];
    g.n    = h[2];
    g.n_x  = h[3];
    return ggml_is_exl3(g.type) &&
        read_vec(f, g.trellis, g.n*ggml_row_size(g.type, g.k)) &&
        read_vec(f, g.suh, g.k) && read_vec(f, g.svh, g.n) && read_vec(f, g.w_hat, g.k*g.n) &&
        read_vec(f, g.x, g.n_x*g.k) && read_vec(f, g.y, g.n_x*g.n) &&
        f.peek() == std::ifstream::traits_type::eof();
}

// safetensors order [K/16][N/16][tile] to ggml order [N/128][K/16][8][tile]
static std::vector<uint8_t> to_ggml(const golden & g) {
    const size_t tile = 2*ggml_row_size(g.type, 128);
    std::vector<uint8_t> dst(g.trellis.size());
    uint8_t * d = dst.data();
    for (int64_t ng = 0; ng < g.n/128; ++ng) {
        for (int64_t kt = 0; kt < g.k/16; ++kt) {
            for (int64_t t = 0; t < 8; ++t, d += tile) {
                memcpy(d, g.trellis.data() + (kt*(g.n/16) + ng*8 + t)*tile, tile);
            }
        }
    }
    return dst;
}

static int test_decode(const golden & g) {
    const std::vector<uint8_t> w = to_ggml(g);
    std::vector<ggml_fp16_t> out(128*g.k);
    for (int64_t ng = 0; ng < g.n/128; ++ng) {
        ggml_exl3_decode_group(g.type, w.data() + ng*128*ggml_row_size(g.type, g.k), g.k, out.data());
        for (int64_t c = 0; c < 128; ++c) {
            for (int64_t r = 0; r < g.k; ++r) {
                if (out[c*g.k + r] != g.w_hat[r*g.n + ng*128 + c]) {
                    fprintf(stderr, "%s: wrong value at k = %d, n = %d\n", g.name.c_str(), (int) r, (int) (ng*128 + c));
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int32_t take_error(ggml_backend_t backend) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    const auto * iface = (const golem_had_error_iface *) ggml_backend_reg_get_proc_address(reg, "golem_had_error_iface");
    GGML_ASSERT(iface && "the backend cannot report invalid expert ids");
    return iface->take(backend);
}

static ggml_context_ptr new_context() {
    return ggml_context_ptr(ggml_init({ 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
}

static std::vector<float> compute(ggml_backend_t backend, ggml_context * ctx, ggml_tensor * out) {
    GGML_ASSERT(ggml_prec_set_src(out, GGML_PREC_F32, 1));
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

static double nmse(const float * a, const float * ref, int64_t n) {
    double err = 0.0;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        err += ((double) a[i] - ref[i])*((double) a[i] - ref[i]);
        sum += (double) ref[i]*ref[i];
    }
    return err/sum;
}

static int test_op(ggml_backend_t backend, const golden & g) {
    ggml_context_ptr ctx = new_context();
    ggml_tensor * w       = ggml_new_tensor_2d(ctx.get(), g.type, g.k, g.n);
    ggml_tensor * x       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, g.k, g.n_x);
    ggml_tensor * rot_in  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, g.k);
    ggml_tensor * rot_out = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, g.n);
    ggml_tensor * out     = ggml_mul_mat_had(ctx.get(), w, x, rot_in, rot_out, nullptr, 128);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_tensor_set(w, to_ggml(g).data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, g.x.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(rot_in, g.suh.data(), 0, ggml_nbytes(rot_in));
    ggml_backend_tensor_set(rot_out, g.svh.data(), 0, ggml_nbytes(rot_out));

    const std::vector<float> y = compute(backend, ctx.get(), out);
    const double err = nmse(y.data(), g.y.data(), g.n_x*g.n);
    double err_row = 0.0;
    for (int64_t i = 0; i < g.n_x; ++i) {
        err_row = std::max(err_row, nmse(y.data() + i*g.n, g.y.data() + i*g.n, g.n));
    }
    const bool ok = err <= 1e-9 && err_row <= 1e-8 && take_error(backend) == 0;
    printf("%s: op on %s: nmse %.2e, worst row %.2e %s\n", g.name.c_str(), ggml_backend_name(backend), err, err_row, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// 288 experts, of which a slab of N_SLOTS planes (and one padding plane) holds the routed ones
struct slot_test {
    static constexpr int64_t DIM     = 128;
    static constexpr int64_t N_EXP   = 288;
    static constexpr int64_t N_SLOTS = 16;
    static constexpr int64_t N_USED  = 8;

    ggml_backend_t backend;
    ggml_type      type;
    size_t         plane = DIM*ggml_row_size(type, DIM);

    std::mt19937             rng{ 252 };
    std::vector<uint8_t>     w       = std::vector<uint8_t>(N_EXP*plane);
    std::vector<ggml_fp16_t> rot_in  = std::vector<ggml_fp16_t>(N_EXP*DIM);
    std::vector<ggml_fp16_t> rot_out = std::vector<ggml_fp16_t>(N_EXP*DIM);
    std::vector<int32_t>     expert_of_slot = { 0, 16, 17, 287, 1, 15, 18, 100, 101, 143, 144, 200, 255, 256, 285, 286 };

    slot_test(ggml_backend_t backend, ggml_type type) : backend(backend), type(type) {
        for (uint8_t & b : w) {
            b = (uint8_t) rng();
        }
        std::uniform_real_distribution<float> scale(0.5f, 1.5f);
        for (auto * rot : { &rot_in, &rot_out }) {
            for (ggml_fp16_t & v : *rot) {
                v = ggml_fp32_to_fp16(rng() % 2 ? scale(rng) : -scale(rng));
            }
        }
        std::shuffle(expert_of_slot.begin(), expert_of_slot.end(), rng);
    }

    // expert ids and slots are [N_USED, n_tokens]; no slots: the full-size weight
    std::vector<float> run(const std::vector<float> & x, const std::vector<int32_t> & ids, const std::vector<int32_t> * slots) {
        const int64_t n_tokens = ids.size()/N_USED;
        ggml_context_ptr ctx = new_context();
        ggml_tensor * t_w   = ggml_new_tensor_3d(ctx.get(), type, DIM, DIM, N_EXP);
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, DIM, N_USED, n_tokens);
        ggml_tensor * t_in  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, DIM, N_EXP);
        ggml_tensor * t_out = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, DIM, N_EXP);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_EXP, n_tokens); // as argsort leaves them
        ggml_tensor * view  = ggml_view_2d(ctx.get(), t_ids, N_USED, n_tokens, t_ids->nb[1], 0);
        ggml_tensor * out   = ggml_mul_mat_had(ctx.get(), t_w, t_x, t_in, t_out, view, 128);
        ggml_tensor * slab    = nullptr;
        ggml_tensor * t_slots = nullptr;
        if (slots) {
            slab    = ggml_new_tensor_3d(ctx.get(), type, DIM, DIM, N_SLOTS + 1);
            t_slots = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_USED, n_tokens);
            ggml_mul_mat_had_set_slots(out, slab, t_slots, N_SLOTS);
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        ggml_backend_tensor_set(t_w, w.data(), 0, w.size());
        ggml_backend_tensor_set(t_x, x.data(), 0, ggml_nbytes(t_x));
        ggml_backend_tensor_set(t_in, rot_in.data(), 0, ggml_nbytes(t_in));
        ggml_backend_tensor_set(t_out, rot_out.data(), 0, ggml_nbytes(t_out));
        std::vector<int32_t> rows(N_EXP*n_tokens, 7);
        for (int64_t i = 0; i < n_tokens; ++i) {
            std::copy_n(ids.begin() + i*N_USED, N_USED, rows.begin() + i*N_EXP);
        }
        ggml_backend_tensor_set(t_ids, rows.data(), 0, ggml_nbytes(t_ids));
        if (slots) {
            ggml_backend_tensor_set(t_slots, slots->data(), 0, ggml_nbytes(t_slots));
            for (int64_t s = 0; s <= N_SLOTS; ++s) {
                const int64_t e = s < N_SLOTS ? expert_of_slot[s] : 50;
                ggml_backend_tensor_set(slab, w.data() + e*plane, s*plane, plane);
            }
        }
        return compute(backend, ctx.get(), out);
    }

    int run_all() {
        int n_fail = 0;
        auto check = [&](bool ok, const char * what, int n) {
            if (!ok) {
                fprintf(stderr, "%s on %s: %s (%d) FAIL\n", ggml_type_name(type), ggml_backend_name(backend), what, n);
                n_fail++;
            }
        };
        {
            ggml_context_ptr ctx = new_context();
            ggml_tensor * t_w = ggml_new_tensor_2d(ctx.get(), type, DIM, DIM);
            ggml_tensor * view = ggml_view_2d(ctx.get(), t_w, DIM, 128, t_w->nb[1], 0);
            check(ggml_backend_supports_op(backend, view), "view of a weight not supported, rows", 128);
        }
        std::normal_distribution<float> normal;
        for (int n_tokens : { 1, 2, 8, 9, 64 }) {
            std::vector<float> x(DIM*N_USED*n_tokens);
            for (float & v : x) {
                v = normal(rng);
            }
            std::vector<int32_t> ids;
            std::vector<int32_t> slots;
            std::vector<int32_t> perm(N_SLOTS);
            for (int i = 0; i < N_SLOTS; ++i) {
                perm[i] = i;
            }
            for (int i = 0; i < n_tokens; ++i) {
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int j = 0; j < N_USED; ++j) {
                    slots.push_back(perm[j]);
                    ids.push_back(expert_of_slot[perm[j]]);
                }
            }
            const std::vector<float> full = run(x, ids, nullptr);
            check(run(x, ids, &slots) == full && take_error(backend) == 0, "slots differ from the full weight, tokens", n_tokens);

            for (int32_t bad : { -1, (int) N_EXP }) {
                std::vector<int32_t> ids_bad = ids;
                ids_bad.back() = bad;
                run(x, ids_bad, nullptr);
                check(take_error(backend) == 1, "bad expert id not reported", bad);
            }
            for (int32_t bad : { -1, (int) N_SLOTS }) {
                std::vector<int32_t> slots_bad = slots;
                slots_bad.back() = bad;
                run(x, ids, &slots_bad);
                check(take_error(backend) == 2, "bad slot not reported", bad);
            }
            check(run(x, ids, &slots) == full && take_error(backend) == 0, "error or output not restored, tokens", n_tokens);
        }
        printf("slots: %s on %s %s\n", ggml_type_name(type), ggml_backend_name(backend), n_fail ? "FAIL" : "OK");
        return n_fail;
    }
};

// Device memory an expert matmul of the GLM-5.3-Flash shape takes beyond its tensors, against what
// golem-plan reserves for it (exl3_scratch_bytes): F32 rotated input per routed row, plus 5% and 8 MiB.
static int test_scratch(ggml_backend_dev_t dev, int64_t n_tokens) {
    const int64_t K = 4096, N = 2048, n_expert = 8;
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_context_ptr ctx = new_context();
    ggml_tensor * w       = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_EXL3_M2H, K, N, n_expert);
    ggml_tensor * x       = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, K, 1, n_tokens);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert, n_tokens);
    ggml_tensor * rot_in  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, K, n_expert);
    ggml_tensor * rot_out = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, N, n_expert);
    ggml_tensor * out     = ggml_mul_mat_had(ctx.get(), w, x, rot_in, rot_out, ids, 128);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    ggml_backend_buffer_clear(buf.get(), 0);
    std::vector<int32_t> rows(n_expert*n_tokens);
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i] = i % n_expert;
    }
    ggml_backend_tensor_set(ids, rows.data(), 0, ggml_nbytes(ids));

    size_t before, after, total;
    ggml_backend_dev_memory(dev, &before, &total);
    compute(backend.get(), ctx.get(), out);
    ggml_backend_dev_memory(dev, &after, &total);
    const int64_t used    = (int64_t) before - (int64_t) after;
    const int64_t planned = n_tokens*n_expert*K*4*21/20 + (8 << 20);
    const bool ok = used > 0 && used <= planned;
    printf("scratch: %d tokens: %lld B used, %lld B planned %s\n", (int) n_tokens, (long long) used, (long long) planned, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s GOLDEN_DIR...\n", argv[0]);
        return 1;
    }
    int n_fail = test_codebook();
    std::vector<ggml_backend_ptr> backends;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        backends.emplace_back(ggml_backend_dev_init(ggml_backend_dev_get(i), nullptr));
    }
    ggml_backend_reg_t hip = ggml_backend_reg_by_name("ROCm");
    if (hip && ggml_backend_reg_dev_count(hip) == 0) {
        fprintf(stderr, "HIP build without a GPU device\n");
        return 1;
    }
    for (const auto & backend : backends) {
        for (ggml_type t : { GGML_TYPE_EXL3_M5, GGML_TYPE_EXL3_M6, GGML_TYPE_EXL3_M2H }) {
            n_fail += slot_test(backend.get(), t).run_all();
        }
    }
    if (hip) {
        for (int64_t n_tokens : { 2048, 4096 }) {
            n_fail += test_scratch(ggml_backend_reg_dev_get(hip, 0), n_tokens);
        }
    }
    for (int i = 1; i < argc; ++i) {
        int n_files = 0;
        for (const auto & entry : std::filesystem::directory_iterator(argv[i])) {
            if (entry.path().extension() != ".bin") {
                continue;
            }
            golden g;
            if (!load_golden(entry.path(), g)) {
                fprintf(stderr, "%s: cannot read\n", entry.path().string().c_str());
                return 1;
            }
            const int failed = test_decode(g);
            printf("%s: %s %s\n", g.name.c_str(), ggml_type_name(g.type), failed ? "FAIL" : "OK");
            n_fail += failed;
            for (const auto & backend : backends) {
                n_fail += test_op(backend.get(), g);
            }
            n_files++;
        }
        if (n_files == 0) {
            fprintf(stderr, "%s: no golden files\n", argv[i]);
            return 1;
        }
    }
    return n_fail ? 1 : 0;
}
