/******************************************************************************
 * Copyright (c) 2025 Shanghai AI Lab.
 ******************************************************************************/
// Packaged as a model-private LALIC operator by CompressAI-Extend.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

torch::Tensor biwkv4_cuda_forward(
    torch::Tensor w,
    torch::Tensor u,
    torch::Tensor k,
    torch::Tensor v);

void check_biwkv4_inputs(
    const torch::Tensor& w,
    const torch::Tensor& u,
    const torch::Tensor& k,
    const torch::Tensor& v) {
    CHECK_INPUT(w);
    CHECK_INPUT(u);
    CHECK_INPUT(k);
    CHECK_INPUT(v);

    TORCH_CHECK(w.dim() == 1, "w must have shape (C,)");
    TORCH_CHECK(u.dim() == 1, "u must have shape (C,)");
    TORCH_CHECK(k.dim() == 3, "k must have shape (B, T, C)");
    TORCH_CHECK(v.dim() == 3, "v must have shape (B, T, C)");
    TORCH_CHECK(k.sizes() == v.sizes(), "k and v must have identical shapes");
    TORCH_CHECK(w.numel() == k.size(2), "w must have C entries");
    TORCH_CHECK(u.numel() == k.size(2), "u must have C entries");
    TORCH_CHECK(w.scalar_type() == k.scalar_type(), "w and k must share a dtype");
    TORCH_CHECK(u.scalar_type() == k.scalar_type(), "u and k must share a dtype");
    TORCH_CHECK(
        w.device() == k.device() && u.device() == k.device() && v.device() == k.device(),
        "all BiWKV4 tensors must be on the same CUDA device");
}

torch::Tensor biwkv4_forward(
    torch::Tensor w,
    torch::Tensor u,
    torch::Tensor k,
    torch::Tensor v) {
    check_biwkv4_inputs(w, u, k, v);
    return biwkv4_cuda_forward(w, u, k, v);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &biwkv4_forward, "BiWKV4 Forward(CUDA)");
}

TORCH_LIBRARY(caext_lalic_biwkv4, m) {
    m.def("forward", biwkv4_forward);
}
