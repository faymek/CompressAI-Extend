/******************************************************************************
* Copyright (c) 2025 Shanghai AI Lab.
******************************************************************************/
// Packaged as a model-private LALIC operator by CompressAI-Extend.
// BiWKV from VisionRWKV https://github.com/OpenGVLab/Vision-RWKV
// Derived from the LALIC author's dynamic-T_MAX forward implementation.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <THC/THCAtomics.cuh>
#include <cuda_runtime.h>

#define MIN_VALUE (-1e38)
#define CHANNEL_LEN 16
#define EPS (1e-6)
#define TOKEN_SPLIT 32

template <typename scalar_t>
__global__ void biwkv4_cuda_forward_kernel(
    size_t B,
    size_t T,
    size_t C,
    const scalar_t* __restrict__ _w,
    const scalar_t* __restrict__ _u,
    const scalar_t* __restrict__ _k,
    const scalar_t* __restrict__ _v,
    scalar_t* __restrict__ const _y) {
    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int token_id = threadIdx.x;
    const int _b = idx / C;
    const int _c = idx % C;
    const int _T = (T + TOKEN_SPLIT - 1) / TOKEN_SPLIT;
    const int _t = _T * token_id;
    const int _offset = _b * T * C + _c;
    const int _t_lim = T - _t;
    const int _tokenLength = min(_t_lim, _T);
    scalar_t u = _u[_c];
    scalar_t w = _w[_c];
    const scalar_t* __restrict__ const k = _k + _offset;
    const scalar_t* __restrict__ const v = _v + _offset;
    scalar_t* __restrict__ const y = _y + _offset;

    scalar_t a = 0, b = 0, c = 0, d = 0;
    scalar_t o1 = MIN_VALUE, o2 = MIN_VALUE;
    for (int i = _t; i < (_t + _tokenLength); i++) {
        const int ii = i * C;
        scalar_t no = max(o1, k[ii] - w * (i - _t));
        scalar_t e1 = exp(o1 - no);
        scalar_t e3 = exp(k[ii] - w * (i - _t) - no);
        c = e1 * c + e3 * v[ii];
        d = e1 * d + e3;
        o1 = no;
        const int ni = 2 * _t + _tokenLength - 1 - i;
        const int nini = ni * C;
        const int exp_w = _t + _tokenLength - ni;
        no = max(o2, k[nini] - w * exp_w);
        scalar_t e2 = exp(o2 - no);
        e3 = exp(k[nini] - w * exp_w - no);
        a = e2 * a + e3 * v[nini];
        b = e2 * b + e3;
        o2 = no;
    }

    scalar_t a2 = 0, b2 = 0, c2 = 0, d2 = 0;
    scalar_t o3 = MIN_VALUE, o4 = MIN_VALUE;
    for (int i = 0; i < token_id; i++) {
        const int exp_w = (token_id - i - 1) * _T;
        scalar_t no = max(__shfl_sync(0Xffffffff, o2, i) - w * exp_w, o4);
        a2 = a2 * exp(o4 - no) + __shfl_sync(0Xffffffff, a, i) * exp(__shfl_sync(0Xffffffff, o2, i) - w * exp_w - no);
        b2 = b2 * exp(o4 - no) + __shfl_sync(0Xffffffff, b, i) * exp(__shfl_sync(0Xffffffff, o2, i) - w * exp_w - no);
        o4 = no;
    }
    a = a2;
    b = b2;
    o2 = o4;

    for (int i = token_id; i < TOKEN_SPLIT; i++) {
        const int exp_w = (i - token_id) * _T;
        scalar_t no = max(__shfl_sync(0Xffffffff, o1, i) - w * exp_w, o3);
        c2 = c2 * exp(o3 - no) + __shfl_sync(0Xffffffff, c, i) * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no);
        d2 = d2 * exp(o3 - no) + __shfl_sync(0Xffffffff, d, i) * exp(__shfl_sync(0Xffffffff, o1, i) - w * exp_w - no);
        o3 = no;
    }

    c = c2 - exp(k[_t * C] - o3) * v[_t * C];
    d = d2 - exp(k[_t * C] - o3);
    o1 = o3;
    for (int i = _t; i < (_t + _tokenLength); i++) {
        const int ii = i * C;
        scalar_t no = max(o1, u + k[ii]);
        no = max(no, o2);
        scalar_t e1 = exp(o1 - no);
        scalar_t e2 = exp(o2 - no);
        scalar_t e3 = exp(u + k[ii] - no);
        y[ii] = (c * e1 + a * e2 + e3 * v[ii]) / (d * e1 + b * e2 + e3 + EPS);
        const int ii2 = ((i + 1) % T) * C;
        no = max(o2 - w, k[ii]);
        e2 = exp(o2 - w - no);
        e3 = exp(k[ii] - no);
        a = e2 * a + e3 * v[ii];
        b = e2 * b + e3;
        o2 = no;
        no = max(o1 + w, k[ii2] + w);
        e1 = exp(o1 + w - no);
        e3 = exp(k[ii2] + w - no);
        c = e1 * c - e3 * v[ii2];
        d = e1 * d - e3;
        o1 = no;
    }
}

torch::Tensor biwkv4_cuda_forward(
    torch::Tensor w,
    torch::Tensor u,
    torch::Tensor k,
    torch::Tensor v) {
    const auto batch_size = k.size(0);
    const auto num_tokens = k.size(1);
    const auto num_channels = k.size(2);
    auto y = torch::zeros_like(k);

    TORCH_CHECK(num_channels >= CHANNEL_LEN, "BiWKV4 requires at least 16 channels");
    const dim3 threads(TOKEN_SPLIT, CHANNEL_LEN);
    TORCH_CHECK(
        batch_size * num_channels % threads.y == 0,
        "BiWKV4 requires batch_size * channels to be divisible by 16");
    const dim3 blocks(batch_size * num_channels / threads.y);

    // PyTorch 2.11 removed the implicit DeprecatedTypeProperties conversion
    // accepted by the release-era ``k.type()`` macro argument.
    AT_DISPATCH_FLOATING_TYPES(k.scalar_type(), "bi_wkv_forward_cuda", ([&] {
        biwkv4_cuda_forward_kernel<scalar_t><<<blocks, threads>>>(
            batch_size,
            num_tokens,
            num_channels,
            w.data_ptr<scalar_t>(),
            u.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>());
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
