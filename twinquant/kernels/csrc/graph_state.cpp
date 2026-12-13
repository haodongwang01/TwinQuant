#include <ATen/ATen.h>
#include <torch/library.h>
#include <cstdint>

namespace {
// Read host metadata only. No tensor values are copied or modified, and no
// CUDA work is submitted. Retain exact identities and versions, not a hash.
std::tuple<at::Tensor, int64_t> tensor_signature(at::TensorList values) {
  auto supported = [](const at::Tensor& value) {
    return value.layout() == at::kStrided && !value.is_nested() &&
           !value.is_quantized() && (value.is_cpu() || value.is_cuda());
  };
  int64_t length = 0;
  for (const auto& value : values)
    length += 12 + (supported(value) ? 2 * value.dim() : 0);
  auto result = at::empty({length},
                         at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  auto* output = result.mutable_data_ptr<int64_t>();
  int64_t flags = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    const auto& value = values[i];
    const bool readable = supported(value);
    const bool versioned = !value.is_inference();
    auto* impl = value.unsafeGetTensorImpl();
    *output++ = reinterpret_cast<intptr_t>(impl);
    *output++ = readable ? reinterpret_cast<intptr_t>(value.const_data_ptr()) : 0;
    *output++ = versioned ? impl->version_counter().current_version() : -1;
    *output++ = static_cast<int64_t>(value.device().type());
    *output++ = value.device().index();
    *output++ = static_cast<int64_t>(value.scalar_type());
    *output++ = value.requires_grad();
    *output++ = static_cast<int64_t>(value.layout());
    *output++ = readable ? value.storage_offset() : 0;
    *output++ = readable ? value.dim() : -1;
    *output++ = value.is_conj();
    *output++ = value.is_neg();
    if (readable) {
      for (int64_t size : value.sizes()) *output++ = size;
      for (int64_t stride : value.strides()) *output++ = stride;
    }
    if (value.device() != values[0].device()) flags |= 1;
    if (value.requires_grad()) flags |= 2;
    if (!versioned) flags |= 4;
    if (!readable) flags |= 8;
  }
  return {result, flags};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(twinquant_sm90, m) {
  m.def("tensor_signature(Tensor[] values) -> (Tensor, int)", tensor_signature);
}
