#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_fp16.h>

namespace {
// One CTA owns one weight row. Ordered FP32 column feedback is unchanged;
// barriers replace thousands of Python-launched pointwise CUDA operations.
__global__ void columns(const float* input, const float* inverse, const half* scales,
                        float* masters, float* quantized, float* errors,
                        int width, int inverse_stride, int scale_groups, int start, int group, int bits) {
  int row = blockIdx.x, column = threadIdx.x;
  float value = column < width ? input[size_t(row) * width + column] : 0.f;
  __shared__ float error;
  for (int i = 0; i < width; ++i) {
    if (column == i) {
      float scale = __half2float(scales[size_t(row) * scale_groups + (start + i) / group]);
      float limit = float(1 << (bits - 1));
      float code = fmaxf(-limit, fminf(limit - 1.f, nearbyintf(__fdiv_rn(value, scale))));
      float q = __fmul_rn(code, scale);
      size_t index = size_t(row) * width + i;
      masters[index] = value;
      quantized[index] = q;
      error = __fdiv_rn(__fsub_rn(value, q), inverse[size_t(i) * inverse_stride + i]);
      errors[index] = error;
    }
    __syncthreads();
    if (column >= i && column < width)
      value = __fsub_rn(value, __fmul_rn(error, inverse[size_t(i) * inverse_stride + column]));
    __syncthreads();
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize_columns(
    const at::Tensor& block, const at::Tensor& inverse, const at::Tensor& scales,
    int64_t start, int64_t group, int64_t bits) {
  TORCH_CHECK(block.is_cuda() && block.is_contiguous() && block.dim() == 2 && block.scalar_type() == at::kFloat,
              "GPTQ columns require a contiguous CUDA FP32 block");
  for (const auto& t : {inverse, scales})
    TORCH_CHECK(t.is_cuda() && t.device() == block.device(), "GPTQ block tensors must share a CUDA device");
  int rows = block.size(0), width = block.size(1);
  TORCH_CHECK(rows > 0 && width > 0 && width <= 256 && (bits == 4 || bits == 8), "Unsupported GPTQ column block");
  TORCH_CHECK(inverse.dim() == 2 && inverse.scalar_type() == at::kFloat && inverse.stride(1) == 1 &&
              inverse.size(0) == width && inverse.size(1) == width, "Invalid GPTQ inverse factor block");
  TORCH_CHECK(scales.dim() == 2 && scales.is_contiguous() && scales.scalar_type() == at::kHalf &&
              scales.size(0) == rows && group > 0 && start >= 0 && scales.size(1) * group >= start + width,
              "Invalid GPTQ FP16 scales");
  c10::cuda::CUDAGuard guard(block.device());
  auto masters = at::empty_like(block), result = at::empty_like(block), errors = at::empty_like(block);
  columns<<<rows, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      block.const_data_ptr<float>(), inverse.const_data_ptr<float>(),
      reinterpret_cast<const half*>(scales.const_data_ptr<at::Half>()),
      masters.mutable_data_ptr<float>(), result.mutable_data_ptr<float>(), errors.mutable_data_ptr<float>(),
      width, inverse.stride(0), scales.size(1), start, group, bits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {masters, result, errors};
}
} // namespace

TORCH_LIBRARY(twinquant_gptq, m) {
  m.def("columns(Tensor block, Tensor inverse, Tensor scales, int start, int group, int bits) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(twinquant_gptq, CUDA, m) { m.impl("columns", quantize_columns); }
