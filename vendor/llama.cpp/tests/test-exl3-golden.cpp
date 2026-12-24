#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s GOLDEN_DIR...\n", argv[0]);
        return 1;
    }
    int n_fail = test_codebook();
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
            n_files++;
        }
        if (n_files == 0) {
            fprintf(stderr, "%s: no golden files\n", argv[i]);
            return 1;
        }
    }
    return n_fail ? 1 : 0;
}
