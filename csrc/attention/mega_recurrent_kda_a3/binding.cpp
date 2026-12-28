// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_mega_kda(void*, int, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int, int, int,
                                int, int, int, int, int, float, float, int);

namespace {
using at::Tensor;
Tensor run(const Tensor& x, const Tensor& w, Tensor conv, Tensor state, const Tensor& gate, const Tensor& beta,
           const Tensor& a, const Tensor& dt, const Tensor& z, const Tensor& norm, const Tensor& starts,
           const Tensor& ids, const Tensor& accepted, double lower, double eps, bool fuse_norm) {
  const auto t = x.size(0), n = ids.size(0), pages = state.size(0);
  TORCH_CHECK(n > 0 && n <= 64 && n <= t && t <= n * 4, "Expected up to 64 unpadded MTP3 rows");
  TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                  x.get_device() == c10_npu::getCurrentNPUStream().device_index(),
              "Expected current NPU");
  TORCH_CHECK(pages > 0 && pages <= INT32_MAX && lower >= -5 && lower < 0 && eps > 0, "Invalid KDA arguments");
  const auto check = [&](const Tensor& v, at::ScalarType dtype, at::IntArrayRef shape, bool dense = true) {
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == dtype && v.sizes() == shape &&
                    (dense ? v.is_contiguous() : v.stride(-1) == 1),
                "Invalid A3 KDA tensor ", v.sizes());
  };
  check(x, at::kBFloat16, {t, 6144}, false);
  check(w, at::kBFloat16, {4, 6144});
  check(conv, at::kBFloat16, {pages, 6, 6144}, false);
  check(state, at::kBFloat16, {pages, 16, 128, 128}, false);
  check(gate, at::kBFloat16, {1, t, 16, 128});
  check(beta, at::kBFloat16, {1, t, 16}, false);
  check(a.view({-1}), at::kFloat, {16});
  check(dt, at::kFloat, {2048});
  check(z, at::kBFloat16, {t, 16, 128});
  check(norm, norm.scalar_type() == at::kFloat ? at::kFloat : at::kBFloat16, {128});
  check(starts, at::kInt, {n + 1});
  check(ids, at::kInt, {n, 4}, false);
  check(accepted, at::kInt, {n});
  auto dmaStride = [](int64_t stride, int64_t width) {
    return stride >= width && stride % 16 == 0 && stride <= 65535 * 16;
  };
  TORCH_CHECK(dmaStride(x.stride(0), 6144) && dmaStride(beta.stride(1), 16) && dmaStride(conv.stride(1), 6144) &&
                  conv.stride(0) >= 6 * conv.stride(1) && conv.stride(0) <= INT32_MAX && conv.stride(0) % 16 == 0 &&
                  state.stride(1) == 16384 && state.stride(2) == 128 && state.stride(0) >= 262144 &&
                  state.stride(0) <= INT32_MAX && state.stride(0) % 16 == 0 && ids.stride(0) >= 4 &&
                  ids.stride(0) <= INT32_MAX / 64,
              "Unsupported A3 KDA layout");
  auto output = at::empty_like(z);
  std::array<uint8_t*, 14> p;
  int index = 0;
  for (const auto& v : {x, w, conv, state, gate, beta, a, dt, z, norm, starts, ids, accepted, output}) {
    p[index++] = static_cast<uint8_t*>(v.data_ptr());
  }
  const int xs = x.stride(0), bs = beta.stride(1), cs = conv.stride(0), cr = conv.stride(1);
  const int ss = state.stride(0), is = ids.stride(0),
            norm_mode = fuse_norm ? int(norm.scalar_type() == at::kFloat) : -1;
  // Dispatch through the torch-npu task queue, including during ACL graph capture.
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApiV2("MegaRecurrentKdaA3", [=]() -> int {
    launch_mega_kda(stream, n, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13],
                    t, pages, xs, bs, cs, cr, ss, is, lower, eps, norm_mode);
    return 0;
  });
  return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "mega_recurrent_kda_a3(Tensor x, Tensor w, Tensor(a!) conv, Tensor(b!) state, Tensor gate, "
      "Tensor beta, Tensor a, Tensor dt, Tensor z, Tensor norm, Tensor starts, Tensor ids, "
      "Tensor accepted, float lower, float eps, bool fuse_norm=True) -> Tensor");
  m.impl("mega_recurrent_kda_a3", c10::DispatchKey::PrivateUse1, TORCH_FN(run));
}
