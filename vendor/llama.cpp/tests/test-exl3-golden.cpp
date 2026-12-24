#include "ggml.h"

#include <cstdint>
#include <cstdio>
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

int main() {
    return test_codebook();
}
