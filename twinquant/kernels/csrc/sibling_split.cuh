#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include "integer_outputs.h"

namespace twinquant_sibling_split {

template<typename Word> struct Destinations {
  Word* packed[3];
  uint16_t* scales[3];
};

// Each output owns contiguous storage. A thread copies the same within-branch
// index for every sibling, including every scale bit without float arithmetic.
template<int Siblings, typename Word, int ScaleColumns>
__global__ void copy_siblings(const Word* packed, const uint16_t* scales,
    Destinations<Word> output, int64_t rows, int packed_shift) {
  const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const int64_t width = int64_t(1) << packed_shift;
  for (int64_t index = first; index < rows * width; index += step) {
    const int64_t row = index >> packed_shift;
    const int64_t column = index & (width - 1);
    #pragma unroll
    for (int branch = 0; branch < Siblings; ++branch)
      output.packed[branch][index] = packed[((row * Siblings + branch) << packed_shift) + column];
  }
  for (int64_t index = first; index < rows * ScaleColumns; index += step) {
    const int64_t row = index / ScaleColumns;
    const int column = index % ScaleColumns;
    #pragma unroll
    for (int branch = 0; branch < Siblings; ++branch)
      output.scales[branch][index] = scales[(row * Siblings + branch) * ScaleColumns + column];
  }
}

template<int Siblings, typename Word, int ScaleColumns>
inline void launch(const at::Tensor& packed, const at::Tensor& scales,
    const std::vector<at::Tensor>& output, int packed_shift) {
  Destinations<Word> pointers{};
  for (int branch = 0; branch < Siblings; ++branch) {
    pointers.packed[branch] = static_cast<Word*>(output[2 * branch].data_ptr());
    pointers.scales[branch] = static_cast<uint16_t*>(output[2 * branch + 1].data_ptr());
  }
  const int64_t count = packed.size(0) * (int64_t(1) << packed_shift);
  const int blocks = static_cast<int>(std::min<int64_t>((count - 1) / 256 + 1, 65535));
  copy_siblings<Siblings, Word, ScaleColumns><<<blocks, 256, 0,
      at::cuda::getCurrentCUDAStream(packed.get_device())>>>(
      static_cast<const Word*>(packed.const_data_ptr()),
      static_cast<const uint16_t*>(scales.const_data_ptr()), pointers,
      packed.size(0), packed_shift);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<int GroupSize>
std::vector<at::Tensor> split(const at::Tensor& packed, const at::Tensor& scales,
    int64_t siblings, int64_t bits) {
  static_assert(GroupSize == 32 || GroupSize == 64);
  TORCH_CHECK(siblings == 2 || siblings == 3, "Expected two or three rank64 siblings");
  TORCH_CHECK(bits == 4 || bits == 8, "Only INT4/INT8 hidden storage is supported");
  TORCH_CHECK(packed.is_cuda() && scales.is_cuda() && packed.device() == scales.device(),
      "Expected hidden tensors on one CUDA device");
  TORCH_CHECK(packed.dim() == 2 && scales.dim() == 2 && packed.is_contiguous() && scales.is_contiguous(),
      "Expected contiguous two-dimensional hidden tensors");
  TORCH_CHECK(!packed.is_neg() && !packed.is_conj() && !scales.is_neg() && !scales.is_conj(),
      "Hidden split requires materialized tensor values");
  TORCH_CHECK(!scales.requires_grad(), "Hidden split supports frozen inference only");
  TORCH_CHECK(packed.scalar_type() == (bits == 4 ? at::kByte : at::kChar) && scales.scalar_type() == at::kHalf,
      "Invalid packed hidden or FP16 scale dtype");
  const int64_t bytes = 64 * bits / 8;
  constexpr int ScaleColumns = 64 / GroupSize;
  TORCH_CHECK(packed.size(1) == siblings * bytes && scales.size(0) == packed.size(0) &&
      scales.size(1) == siblings * ScaleColumns, "Invalid concatenated rank64 hidden shape");
  c10::cuda::CUDAGuard guard(packed.device());
  std::vector<at::Tensor> output;
  output.reserve(2 * siblings);
  for (int branch = 0; branch < siblings; ++branch) {
    output.push_back(twinquant_integer_host::empty_output({packed.size(0), bytes}, packed.options()));
    output.push_back(twinquant_integer_host::empty_output({packed.size(0), ScaleColumns}, scales.options()));
  }
  if (packed.size(0) == 0) return output;
  // A contiguous byte tensor may have an odd storage offset. Keep that legal
  // through a byte-copy path instead of making an unaligned vector load.
  const bool aligned = (reinterpret_cast<uintptr_t>(packed.const_data_ptr()) & 3) == 0;
  const int shift = (bits == 4 ? 5 : 6) - (aligned ? 2 : 0);
  if (aligned) {
    if (siblings == 2) launch<2, uint32_t, ScaleColumns>(packed, scales, output, shift);
    else launch<3, uint32_t, ScaleColumns>(packed, scales, output, shift);
  } else {
    if (siblings == 2) launch<2, uint8_t, ScaleColumns>(packed, scales, output, shift);
    else launch<3, uint8_t, ScaleColumns>(packed, scales, output, shift);
  }
  return output;
}

}  // namespace twinquant_sibling_split
