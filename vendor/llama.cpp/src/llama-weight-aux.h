#pragma once

#include "ggml.h"

#include <unordered_map>

// EXL3 weights (ggml_is_exl3) are used with ggml_mul_mat_had and need <base>.rot_in and <base>.rot_out
// after ranma.cpp by Saturnsky (https://github.com/saturnsky/ranma.cpp, commit 18734d11), MIT license, see LICENSE
struct llama_weight_aux {
    ggml_tensor * rot_in  = nullptr; // [ne0(, ne2)]
    ggml_tensor * rot_out = nullptr; // [ne1(, ne2)]
};

// key: the weight tensor of the model
using llama_weight_aux_map = std::unordered_map<const ggml_tensor *, llama_weight_aux>;

// w * cur, or with ids the expert product, for an EXL3 weight or a view of whole 128-row groups of one
// returns nullptr if w is not EXL3; aborts for an EXL3 weight that is not in waux
ggml_tensor * llama_weight_aux_mul_mat(
        ggml_context               * ctx,
        const llama_weight_aux_map & waux,
        ggml_tensor                * w,
        ggml_tensor                * cur,
        ggml_tensor                * ids);

// the op of an EXL3 weight for a backend support check, n_ids = 0 without expert ids
ggml_tensor * llama_weight_aux_test_op(ggml_context * ctx, ggml_tensor * w, int n_ids);
