// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using at::Tensor;
using Rows = std::vector<int64_t>;

struct Copy {
  uint8_t* dst;
  const uint8_t* src;
  size_t bytes;
  const void* allocation;
};

// Native NZ weight rows include physical padding. Keep the allocations alive
// and derive addresses from checked byte strides, never from logical strides.
struct ExpertPlan : torch::CustomClassHolder {
  ExpertPlan(std::vector<std::vector<Tensor>> chunks, std::vector<Tensor> pool, std::vector<Tensor> resident)
      : chunks_(std::move(chunks)), pool_(std::move(pool)), resident_(std::move(resident)) {
    TORCH_CHECK(!pool_.empty() && chunks_.size() == pool_.size() && resident_.size() == pool_.size(),
                "Expected matching weight bundles");
    experts_ = pool_[0].size(0);
    slots_ = resident_[0].size(0);
    TORCH_CHECK(experts_ > 0 && slots_ > 0 && slots_ <= experts_, "Invalid expert capacity");
    for (size_t i = 0; i < pool_.size(); ++i) {
      const auto& src = chunks_[i];
      TORCH_CHECK(!src.empty(), "Missing pinned expert storage");
      const int64_t width = src[0].size(1);
      TORCH_CHECK(width > 0, "Empty expert row");
      auto check = [&](const Tensor& t, int64_t n) {
        TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1 && t.device() == pool_[0].device() &&
                        t.storage_offset() == 0 && t.size(0) == n && t.storage().nbytes() / n >= size_t(width),
                    "Invalid native expert allocation");
      };
      check(pool_[i], experts_);
      check(resident_[i], slots_);
      widths_.push_back(width);
      std::vector<std::pair<const uint8_t*, const void*>> addresses;
      for (const auto& chunk : src) {
        TORCH_CHECK(chunk.device().is_cpu() && chunk.is_contiguous() && chunk.dim() == 2 && chunk.size(1) == width &&
                        chunk.scalar_type() == at::kByte && chunk.is_pinned(),
                    "Expected pinned expert bytes");
        auto base = chunk.data_ptr<uint8_t>();
        for (int64_t row = 0; row < chunk.size(0); ++row) addresses.emplace_back(base + row * width, base);
      }
      TORCH_CHECK(int64_t(addresses.size()) == experts_, "Incomplete expert table");
      addresses_.push_back(std::move(addresses));
    }
  }

  // Empty slots denotes a host gather. Otherwise row k reads resident slot
  // slots[k] and writes its original expert ID in the shared execution pool.
  void stage(Rows ids, Rows slots) {
    if (ids.empty()) return;
    const bool host = slots.empty();
    TORCH_CHECK(host || slots.size() == ids.size(), "Invalid resident selection");
    TORCH_CHECK(pool_[0].get_device() == c10_npu::getCurrentNPUStream().device_index(), "Wrong expert device");
    std::vector<Copy> copies;
    copies.reserve(ids.size() * pool_.size());
    for (size_t j = 0; j < pool_.size(); ++j) {
      auto dst = static_cast<uint8_t*>(pool_[j].data_ptr());
      auto device = static_cast<const uint8_t*>(resident_[j].data_ptr());
      const size_t bytes = widths_[j];
      const size_t start = copies.size();
      for (size_t k = 0; k < ids.size(); ++k) {
        const int64_t id = ids[k];
        TORCH_CHECK(id >= 0 && id < experts_ && (host || (slots[k] >= 0 && slots[k] < slots_)), "Invalid expert row");
        const auto* src = host ? addresses_[j][id].first : device + slots[k] * bytes;
        const void* allocation = host ? addresses_[j][id].second : device;
        auto target = dst + id * bytes;
        if (copies.size() > start && copies.back().allocation == allocation &&
            copies.back().dst + copies.back().bytes == target && copies.back().src + copies.back().bytes == src)
          copies.back().bytes += bytes;
        else
          copies.push_back({target, src, bytes, allocation});
      }
    }
    const auto kind = host ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_DEVICE;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApiV2("OmokExpertStage", [copies = std::move(copies), stream, kind]() -> int {
      for (auto& copy : copies) {
        auto rc = aclrtMemcpyAsync(copy.dst, copy.bytes, copy.src, copy.bytes, kind, stream);
        TORCH_CHECK(rc == ACL_SUCCESS, "Expert transfer failed with ACL error ", rc);
      }
      return 0;
    });
  }

 private:
  std::vector<std::vector<Tensor>> chunks_;
  std::vector<Tensor> pool_, resident_;
  std::vector<std::vector<std::pair<const uint8_t*, const void*>>> addresses_;
  std::vector<size_t> widths_;
  int64_t experts_, slots_;
};
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.class_<ExpertPlan>("OmokExpertPlan")
      .def(torch::init<std::vector<std::vector<Tensor>>, std::vector<Tensor>, std::vector<Tensor>>())
      .def("stage", &ExpertPlan::stage);
}
