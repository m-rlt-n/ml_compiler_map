// LayerNorm over 2048 features, then GELU, fused into one CUDA kernel.
// One block per row; 256 threads; each thread holds 8 consecutive features.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

constexpr int FEATURES = 2048;
constexpr int THREADS = 256;
constexpr int PER_THREAD = FEATURES / THREADS;  // 8

// Sum of v over the block: shuffles within each warp, then across warps.
__device__ float block_sum(float v, float* shared) {
  for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  v = lane < THREADS / 32 ? shared[lane] : 0.f;
  for (int offset = 4; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
  __syncthreads();
  return v;
}

__global__ void ln_gelu_kernel(const float* __restrict__ h, const float* __restrict__ w,
                               const float* __restrict__ b, float* __restrict__ out) {
  __shared__ float shared[THREADS / 32];
  const int row = blockIdx.x, c0 = threadIdx.x * PER_THREAD;
  const float4* src = reinterpret_cast<const float4*>(h + row * FEATURES + c0);
  const float4 lo = src[0], hi = src[1];
  const float v[PER_THREAD] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  float s = 0.f;
  for (int i = 0; i < PER_THREAD; i++) s += v[i];
  const float mean = block_sum(s, shared) / FEATURES;
  float d[PER_THREAD], q = 0.f;
  for (int i = 0; i < PER_THREAD; i++) { d[i] = v[i] - mean; q += d[i] * d[i]; }
  const float rstd = rsqrtf(block_sum(q, shared) / FEATURES + 1e-5f);
  float g[PER_THREAD];
  for (int i = 0; i < PER_THREAD; i++) {
    const float y = d[i] * rstd * w[c0 + i] + b[c0 + i];
    g[i] = 0.5f * y * (1.f + erff(y * 0.70710678f));
  }
  float4* dst = reinterpret_cast<float4*>(out + row * FEATURES + c0);
  dst[0] = make_float4(g[0], g[1], g[2], g[3]);
  dst[1] = make_float4(g[4], g[5], g[6], g[7]);
}

at::Tensor ln_gelu_cuda(const at::Tensor& h, const at::Tensor& w, const at::Tensor& b) {
  TORCH_CHECK(h.is_cuda() && h.dim() == 2 && h.size(1) == FEATURES && h.is_contiguous(),
              "ln_gelu expects a contiguous (rows, 2048) CUDA tensor");
  auto out = at::empty_like(h);
  ln_gelu_kernel<<<h.size(0), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      h.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

TORCH_LIBRARY(mylib, m) { m.def("ln_gelu(Tensor h, Tensor w, Tensor b) -> Tensor"); }
TORCH_LIBRARY_IMPL(mylib, CUDA, m) { m.impl("ln_gelu", &ln_gelu_cuda); }
