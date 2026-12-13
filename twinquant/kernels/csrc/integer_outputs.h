#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/EmptyTensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

namespace twinquant_integer_host {

// Explicit buffered entry points install this scope for ONE operator call.
// Internal linkage keeps each extension's state isolated; thread locality and
// RAII prevent native callers, other workers and exceptions from inheriting it.
class OutputBuffers;
static thread_local OutputBuffers* active_output_buffers = nullptr;

class OutputBuffers {
  std::vector<at::Tensor> buffers_, inputs_;
  size_t cursor_ = 0;
  bool prepare_;
public:
  OutputBuffers(std::vector<at::Tensor> buffers, bool prepare, std::vector<at::Tensor> inputs)
      : buffers_(std::move(buffers)), inputs_(std::move(inputs)), prepare_(prepare) {
    TORCH_CHECK(active_output_buffers == nullptr, "Nested integer output-buffer scope");
    TORCH_CHECK(!prepare_ || buffers_.empty(), "Preparation requires empty buffers");
    if(prepare_) {
      cudaStreamCaptureStatus status;
      C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &status));
      TORCH_CHECK(status == cudaStreamCaptureStatusNone, "Integer workspace cannot allocate during capture");
    }
    for(size_t i=0;i<buffers_.size();++i) {
      const auto& b=buffers_[i];
      TORCH_CHECK(b.is_cuda()&&b.is_contiguous()&&!b.requires_grad()&&!b.is_neg()&&!b.is_conj(), "Invalid preallocated integer storage");
      for(const auto& input:inputs_)
        TORCH_CHECK(!input.defined() || !b.is_alias_of(input), "Integer workspace aliases an input");
      for(size_t j=0;j<i;++j)
        TORCH_CHECK(!b.is_alias_of(buffers_[j]), "Integer workspace buffers overlap");
    }
    active_output_buffers = this;
  }
  ~OutputBuffers(){active_output_buffers=nullptr;}
  at::Tensor next(at::IntArrayRef sizes,const at::TensorOptions& options) {
    if(prepare_) buffers_.push_back(at::detail::empty_cuda(sizes,options));
    TORCH_CHECK(cursor_<buffers_.size(), "Unprepared integer allocation during buffered execution");
    const auto& value=buffers_[cursor_++];
    TORCH_CHECK(value.sizes()==sizes && value.scalar_type()==c10::typeMetaToScalarType(options.dtype()) &&
                value.device()==options.device(), "Integer workspace geometry changed");
    return value;
  }
  std::vector<at::Tensor> finish() {
    TORCH_CHECK(cursor_==buffers_.size(), "Unused integer workspace buffers");
    return buffers_;
  }
};

// Only for outputs completely written by the following CUDA kernel, including
// padding. Keep the normal CUDA allocator/Graph pool while avoiding an extra
// deterministic empty-tensor fill. Never use this for zeroed accumulators or
// partially initialized workspace. Global deterministic settings stay intact.
inline at::Tensor empty_output(at::IntArrayRef sizes, const at::TensorOptions& options) {
  if(active_output_buffers) return active_output_buffers->next(sizes,options);
  return at::detail::empty_cuda(sizes, options);
}

}  // namespace twinquant_integer_host
