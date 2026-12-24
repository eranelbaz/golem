#include "common.cuh"

bool ggml_cuda_mul_mat_had_supported(const ggml_tensor * op, int warp_size);

void ggml_cuda_mul_mat_had(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// invalid ids since the last call, bits of golem_had_error_iface; synchronize first
int32_t ggml_cuda_mul_mat_had_take_error(ggml_backend_cuda_context & ctx);
