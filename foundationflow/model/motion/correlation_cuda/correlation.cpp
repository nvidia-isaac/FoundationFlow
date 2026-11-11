// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC
//
#include <torch/extension.h>

#include <vector>

torch::Tensor correlation_forward(const torch::Tensor& fmap1, const std::vector<torch::Tensor>& fmap2,
                                  const torch::Tensor& coords, int64_t radius);

std::vector<torch::Tensor> correlation_backward(const torch::Tensor& fmap1,
                                                const std::vector<torch::Tensor>& fmap2,
                                                const torch::Tensor& coords, const torch::Tensor& grad,
                                                int64_t radius);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &correlation_forward,
        "Correlation lookup: fmap1 (B,H,W,C), fmap2 levels (B,H/2^l,W/2^l,C), coords (B,H,W,2) -> "
        "(B, levels*(2r+1)^2, H, W)");
  m.def("backward", &correlation_backward,
        "Gradients of the correlation lookup with respect to fmap1 and each fmap2 level");
}
