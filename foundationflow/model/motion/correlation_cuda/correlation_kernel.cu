// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC
//
// Local correlation lookup for RAFT-style recurrent refinement.
//
// For each frame-1 pixel p with lookup point (x, y) in frame 2, the output holds the
// bilinearly sampled correlation <f1(p), f2(x + dx, y + dy)> for integer offsets
// dx, dy in [-R, R], in channel order dx-major (channel = (dx + R) * K + (dy + R)),
// scaled by 1/sqrt(C), with zeros outside frame 2.
//
// Bilinear sampling is linear, so each pixel first takes the D x D (D = 2R + 2) integer
// dot products around floor(x, y) and then blends neighbouring ones into the K x K
// (K = 2R + 1) outputs. A block covers a tile of pixels; with locally smooth lookup
// points their windows overlap, so the union of the windows is staged in shared memory
// once per channel chunk instead of being read from global memory by every pixel.
// Tiles whose union is too large (motion boundaries, far lookups) read global memory
// directly.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <vector>

namespace {

constexpr int kTileH = 4;
constexpr int kTileW = 8;
constexpr int kPixels = kTileH * kTileW;
// Largest staged window union, in frame-2 positions. A 4x8 tile with smooth motion
// needs (8 + 9) x (4 + 9) = 221; the margin absorbs locally varying motion.
constexpr int kMaxPositions = 512;
// The backward pass also keeps the tap gradients and frame-1 gradient in shared
// memory, so it stages a smaller union to stay within 48 KB.
constexpr int kMaxBackwardPositions = 352;
constexpr int kForwardChunk = 16;
constexpr int kBackwardChunk = 16;

struct Geometry {
  int height, width;    // frame-1 lookup grid
  int height2, width2;  // frame-2 feature map at this level
  int channels;
  int out_channels, out_offset;
  float coord_scale, value_scale;
};

struct Lookup {
  int x0, y0;      // top-left integer tap of the D x D window
  float ax, ay;    // bilinear fractions
  bool valid;      // pixel inside the grid with a finite lookup point
};

template <int R>
__device__ __forceinline__ Lookup make_lookup(
    const float* __restrict__ coords, int b, int py, int px, const Geometry& g) {
  constexpr int D = 2 * R + 2;
  Lookup l{0, 0, 0.f, 0.f, false};
  if (py >= g.height || px >= g.width) return l;
  const float* c = coords + ((static_cast<size_t>(b) * g.height + py) * g.width + px) * 2;
  const float x = c[0] * g.coord_scale;
  const float y = c[1] * g.coord_scale;
  if (!isfinite(x) || !isfinite(y)) return l;
  float fx = floorf(x), fy = floorf(y);
  l.ax = x - fx;
  l.ay = y - fy;
  // Clamping far-away points keeps the integer cast defined; their windows stay
  // entirely outside frame 2 either way.
  fx = fminf(fmaxf(fx, -static_cast<float>(D + R + 1)), static_cast<float>(g.width2 + D + R));
  fy = fminf(fmaxf(fy, -static_cast<float>(D + R + 1)), static_cast<float>(g.height2 + D + R));
  l.x0 = static_cast<int>(fx) - R;
  l.y0 = static_cast<int>(fy) - R;
  l.valid = true;
  return l;
}

// Union of the in-image parts of the tile's windows.
struct Box {
  int x0, y0, width, positions;
};

template <int R>
__device__ __forceinline__ Box tile_box(const Lookup& l, int lane_row, const Geometry& g, int* s_box) {
  constexpr int D = 2 * R + 2;
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    s_box[0] = INT_MAX; s_box[1] = INT_MAX; s_box[2] = INT_MIN; s_box[3] = INT_MIN;
  }
  __syncthreads();
  if (lane_row == 0 && l.valid) {
    const int x0 = max(l.x0, 0), x1 = min(l.x0 + D - 1, g.width2 - 1);
    const int y0 = max(l.y0, 0), y1 = min(l.y0 + D - 1, g.height2 - 1);
    if (x0 <= x1 && y0 <= y1) {
      atomicMin(&s_box[0], x0); atomicMin(&s_box[1], y0);
      atomicMax(&s_box[2], x1); atomicMax(&s_box[3], y1);
    }
  }
  __syncthreads();
  Box box{0, 0, 0, 0};
  if (s_box[2] >= s_box[0]) {
    box.x0 = s_box[0];
    box.y0 = s_box[1];
    box.width = s_box[2] - s_box[0] + 1;
    box.positions = box.width * (s_box[3] - s_box[1] + 1);
  }
  return box;
}

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 load4(const float* p) {
  return __ldg(reinterpret_cast<const float4*>(p));
}

// Stage the box of frame 2 and the tile of frame 1 for channels [c0, c0 + CC).
template <int CC>
__device__ __forceinline__ void stage_chunk(
    const float* __restrict__ fmap1, const float* __restrict__ fmap2, int b, int c0,
    const Box& box, float* f2s, float* f1s, const Geometry& g, int tid, int threads) {
  constexpr int V = CC / 4, S = CC + 4;
  for (int i = tid; i < box.positions * V; i += threads) {
    const int pos = i / V, v = i % V, c = c0 + 4 * v;
    float4 value = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < g.channels) {
      const int x = box.x0 + pos % box.width, y = box.y0 + pos / box.width;
      value = load4(fmap2 + ((static_cast<size_t>(b) * g.height2 + y) * g.width2 + x) * g.channels + c);
    }
    *reinterpret_cast<float4*>(f2s + pos * S + 4 * v) = value;
  }
  for (int i = tid; i < kPixels * V; i += threads) {
    const int q = i / V, v = i % V, c = c0 + 4 * v;
    const int qy = blockIdx.y * kTileH + q / kTileW, qx = blockIdx.x * kTileW + q % kTileW;
    float4 value = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < g.channels && qy < g.height && qx < g.width) {
      value = load4(fmap1 + ((static_cast<size_t>(b) * g.height + qy) * g.width + qx) * g.channels + c);
    }
    *reinterpret_cast<float4*>(f1s + q * S + 4 * v) = value;
  }
}

template <int R, int CC>
__global__ void __launch_bounds__(kPixels * (2 * R + 2))
correlation_forward_kernel(
    const float* __restrict__ fmap1, const float* __restrict__ fmap2,
    const float* __restrict__ coords, float* __restrict__ out, const Geometry g) {
  constexpr int D = 2 * R + 2, K = 2 * R + 1, S = CC + 4, V = CC / 4;
  constexpr int threads = kPixels * D, zero_row = kMaxPositions * S;
  extern __shared__ float4 shared4[];
  float* f2s = reinterpret_cast<float*>(shared4);   // (kMaxPositions + 1) x S, last row zero
  float* f1s = f2s + (kMaxPositions + 1) * S;       // kPixels x S
  float* taps = f2s;                                // kPixels x (D * D + 1), after the dot products
  __shared__ int s_box[4];
  __shared__ float s_frac[kPixels][2];

  const int b = blockIdx.z, p = threadIdx.x, row = threadIdx.y, tid = row * kPixels + p;
  const int py = blockIdx.y * kTileH + p / kTileW, px = blockIdx.x * kTileW + p % kTileW;
  const Lookup l = make_lookup<R>(coords, b, py, px, g);
  if (row == 0) { s_frac[p][0] = l.ax; s_frac[p][1] = l.ay; }
  const Box box = tile_box<R>(l, row, g, s_box);
  const bool staged = box.positions <= kMaxPositions;

  const int y = l.y0 + row;
  const bool row_inside = l.valid && y >= 0 && y < g.height2;
  // Shared-memory offset of each tap in this thread's window row (zero row outside frame 2).
  int offset[D];
#pragma unroll
  for (int dx = 0; dx < D; ++dx) {
    const int x = l.x0 + dx;
    const bool inside = row_inside && x >= 0 && x < g.width2;
    offset[dx] = inside ? ((y - box.y0) * box.width + (x - box.x0)) * S : zero_row;
  }

  float acc[D];
#pragma unroll
  for (int dx = 0; dx < D; ++dx) acc[dx] = 0.f;

  if (staged) {
    for (int i = tid; i < S; i += threads) f2s[zero_row + i] = 0.f;
    for (int c0 = 0; c0 < g.channels; c0 += CC) {
      __syncthreads();
      stage_chunk<CC>(fmap1, fmap2, b, c0, box, f2s, f1s, g, tid, threads);
      __syncthreads();
#pragma unroll
      for (int v = 0; v < V; ++v) {
        const float4 a = *reinterpret_cast<const float4*>(f1s + p * S + 4 * v);
#pragma unroll
        for (int dx = 0; dx < D; ++dx) {
          acc[dx] += dot4(a, *reinterpret_cast<const float4*>(f2s + offset[dx] + 4 * v));
        }
      }
    }
  } else if (row_inside) {
    const float* f1 = fmap1 + ((static_cast<size_t>(b) * g.height + py) * g.width + px) * g.channels;
    const float* f2 = fmap2 + (static_cast<size_t>(b) * g.height2 + y) * g.width2 * g.channels;
    for (int c = 0; c < g.channels; c += 4) {
      const float4 a = load4(f1 + c);
#pragma unroll
      for (int dx = 0; dx < D; ++dx) {
        const int x = l.x0 + dx;
        if (x >= 0 && x < g.width2) acc[dx] += dot4(a, load4(f2 + static_cast<size_t>(x) * g.channels + c));
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int dx = 0; dx < D; ++dx) taps[p * (D * D + 1) + row * D + dx] = acc[dx];
  __syncthreads();

  for (int i = tid; i < K * K * kPixels; i += threads) {
    const int k = i / kPixels, q = i % kPixels;
    const int qy = blockIdx.y * kTileH + q / kTileW, qx = blockIdx.x * kTileW + q % kTileW;
    if (qy >= g.height || qx >= g.width) continue;
    const int kx = k / K, ky = k % K;
    const float ax = s_frac[q][0], ay = s_frac[q][1];
    const float* t = taps + q * (D * D + 1) + ky * D + kx;
    const float value = (1.f - ay) * ((1.f - ax) * t[0] + ax * t[1]) +
                        ay * ((1.f - ax) * t[D] + ax * t[D + 1]);
    out[((static_cast<size_t>(b) * g.out_channels + g.out_offset + k) * g.height + qy) * g.width + qx] =
        value * g.value_scale;
  }
}

// Backward for a tile whose windows are too spread out to stage. Each warp owns whole
// pixels with its lanes over channels, so every frame-2 read and gradient atomic covers
// 32 consecutive floats, and the frame-1 gradient has a single writer. Kept out of line
// so its registers do not add to the staged path's.
template <int R>
__device__ __noinline__ void backward_unstaged(
    const float* __restrict__ fmap1, const float* __restrict__ fmap2, float* __restrict__ grad1,
    float* __restrict__ grad2, const float* taps, const int (*s_origin)[2], int b, int tid,
    const Geometry& g) {
  constexpr int D = 2 * R + 2, T = D * D + 1, threads = kPixels * D;
  const int lane = tid % 32;
  for (int q = tid / 32; q < kPixels; q += threads / 32) {
    const int qy = blockIdx.y * kTileH + q / kTileW, qx = blockIdx.x * kTileW + q % kTileW;
    const int x0 = s_origin[q][0], y0 = s_origin[q][1];
    if (qy >= g.height || qx >= g.width || x0 == INT_MIN / 2) continue;
    const size_t pixel = (static_cast<size_t>(b) * g.height + qy) * g.width + qx;
    for (int c = lane; c < g.channels; c += 32) {
      const float a = __ldg(fmap1 + pixel * g.channels + c);
      float s = 0.f;
      for (int ty = 0; ty < D; ++ty) {
        const int yy = y0 + ty;
        if (yy < 0 || yy >= g.height2) continue;
        const size_t row_at = (static_cast<size_t>(b) * g.height2 + yy) * g.width2;
#pragma unroll
        for (int tx = 0; tx < D; ++tx) {
          const int x = x0 + tx;
          const float w = taps[q * T + ty * D + tx];
          if (x < 0 || x >= g.width2 || w == 0.f) continue;
          const size_t at = (row_at + x) * g.channels + c;
          s += w * __ldg(fmap2 + at);
          atomicAdd(grad2 + at, w * a);
        }
      }
      grad1[pixel * g.channels + c] += s;
    }
  }
}

template <int R, int CC>
__global__ void __launch_bounds__(kPixels * (2 * R + 2))
correlation_backward_kernel(
    const float* __restrict__ fmap1, const float* __restrict__ fmap2,
    const float* __restrict__ coords, const float* __restrict__ grad,
    float* __restrict__ grad1, float* __restrict__ grad2, const Geometry g) {
  constexpr int D = 2 * R + 2, K = 2 * R + 1, S = CC + 4, V = CC / 4, T = D * D + 1;
  constexpr int threads = kPixels * D;
  constexpr int position_rounds = (kMaxBackwardPositions + threads - 1) / threads;
  extern __shared__ float4 shared4[];
  float* f2s = reinterpret_cast<float*>(shared4);   // frame-2 chunk, then its gradient
  float* f1s = f2s + kMaxBackwardPositions * S;     // kPixels x S
  float* taps = f1s + kPixels * S;                  // kPixels x T tap gradients
  float* g1s = taps + kPixels * T;                  // 2 x kPixels x CC frame-1 gradient halves
  __shared__ int s_box[4];
  __shared__ int s_origin[kPixels][2];

  const int b = blockIdx.z, p = threadIdx.x, row = threadIdx.y, tid = row * kPixels + p;
  const int py = blockIdx.y * kTileH + p / kTileW, px = blockIdx.x * kTileW + p % kTileW;
  const Lookup l = make_lookup<R>(coords, b, py, px, g);
  if (row == 0) {
    // Invalid pixels get an origin no frame-2 position can reach.
    s_origin[p][0] = l.valid ? l.x0 : INT_MIN / 2;
    s_origin[p][1] = l.valid ? l.y0 : INT_MIN / 2;
  }
  const Box box = tile_box<R>(l, row, g, s_box);
  const bool staged = box.positions <= kMaxBackwardPositions;

  // Gradient of the integer taps in this thread's window row: every output that
  // blends a tap passes back its bilinear weight.
  const int y = l.y0 + row;
  const bool row_inside = l.valid && y >= 0 && y < g.height2;
  float tap_grad[D];
#pragma unroll
  for (int dx = 0; dx < D; ++dx) {
    float s = 0.f;
    if (row_inside) {
      const size_t plane = static_cast<size_t>(g.height) * g.width;
      const float* go = grad + (static_cast<size_t>(b) * g.out_channels + g.out_offset) * plane +
                        static_cast<size_t>(py) * g.width + px;
#pragma unroll
      for (int sy = 0; sy < 2; ++sy) {
#pragma unroll
        for (int sx = 0; sx < 2; ++sx) {
          const int kx = dx - sx, ky = row - sy;
          if (kx < 0 || kx >= K || ky < 0 || ky >= K) continue;
          const float w = (sx ? l.ax : 1.f - l.ax) * (sy ? l.ay : 1.f - l.ay);
          s += w * __ldg(go + static_cast<size_t>(kx * K + ky) * plane);
        }
      }
    }
    tap_grad[dx] = s * g.value_scale;
  }

#pragma unroll
  for (int dx = 0; dx < D; ++dx) taps[p * T + row * D + dx] = tap_grad[dx];

  if (!staged) {
    __syncthreads();
    backward_unstaged<R>(fmap1, fmap2, grad1, grad2, taps, s_origin, b, tid, g);
    return;
  }

  for (int c0 = 0; c0 < g.channels; c0 += CC) {
    __syncthreads();
    stage_chunk<CC>(fmap1, fmap2, b, c0, box, f2s, f1s, g, tid, threads);
    __syncthreads();

    // Frame-1 gradient: each item owns one pixel, 4 channels and half of the window rows.
    for (int i = tid; i < 2 * V * kPixels; i += threads) {
      const int q = i % kPixels, v = (i / kPixels) % V, half = i / (kPixels * V);
      const int x0 = s_origin[q][0], y0 = s_origin[q][1];
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int ty = half * (D / 2); ty < (half + 1) * (D / 2); ++ty) {
        const int yy = y0 + ty - box.y0;
        if (y0 + ty < 0 || y0 + ty >= g.height2) continue;
#pragma unroll
        for (int tx = 0; tx < D; ++tx) {
          const int xx = x0 + tx;
          if (xx < 0 || xx >= g.width2) continue;
          const float w = taps[q * T + ty * D + tx];
          const float4 f = *reinterpret_cast<const float4*>(f2s + (yy * box.width + xx - box.x0) * S + 4 * v);
          s.x += w * f.x; s.y += w * f.y; s.z += w * f.z; s.w += w * f.w;
        }
      }
      *reinterpret_cast<float4*>(g1s + (half * kPixels + q) * CC + 4 * v) = s;
    }

    // Frame-2 gradient: each staged position sums over the tile pixels whose window covers it.
    float4 acc[position_rounds][V];
#pragma unroll
    for (int round = 0; round < position_rounds; ++round) {
#pragma unroll
      for (int v = 0; v < V; ++v) acc[round][v] = make_float4(0.f, 0.f, 0.f, 0.f);
      const int pos = tid + round * threads;
      if (pos >= box.positions) continue;
      const int x = box.x0 + pos % box.width, yy = box.y0 + pos / box.width;
      for (int q = 0; q < kPixels; ++q) {
        const unsigned tx = static_cast<unsigned>(x - s_origin[q][0]);
        const unsigned ty = static_cast<unsigned>(yy - s_origin[q][1]);
        if (tx >= D || ty >= D) continue;
        const float w = taps[q * T + ty * D + tx];
#pragma unroll
        for (int v = 0; v < V; ++v) {
          const float4 a = *reinterpret_cast<const float4*>(f1s + q * S + 4 * v);
          acc[round][v].x += w * a.x; acc[round][v].y += w * a.y;
          acc[round][v].z += w * a.z; acc[round][v].w += w * a.w;
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int round = 0; round < position_rounds; ++round) {
      const int pos = tid + round * threads;
      if (pos >= box.positions) continue;
#pragma unroll
      for (int v = 0; v < V; ++v) *reinterpret_cast<float4*>(f2s + pos * S + 4 * v) = acc[round][v];
    }
    __syncthreads();

    for (int i = tid; i < box.positions * CC; i += threads) {
      const int pos = i / CC, c = c0 + i % CC;
      const float value = f2s[pos * S + i % CC];
      if (c < g.channels && value != 0.f) {
        const int x = box.x0 + pos % box.width, yy = box.y0 + pos / box.width;
        atomicAdd(grad2 + ((static_cast<size_t>(b) * g.height2 + yy) * g.width2 + x) * g.channels + c, value);
      }
    }
    for (int i = tid; i < kPixels * CC; i += threads) {
      const int q = i / CC, c = c0 + i % CC;
      const int qy = blockIdx.y * kTileH + q / kTileW, qx = blockIdx.x * kTileW + q % kTileW;
      if (c < g.channels && qy < g.height && qx < g.width) {
        grad1[((static_cast<size_t>(b) * g.height + qy) * g.width + qx) * g.channels + c] +=
            g1s[q * CC + i % CC] + g1s[(kPixels + q) * CC + i % CC];
      }
    }
  }
}

void check_map(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 4, name, " must be (B, H, W, C)");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
}

struct Problem {
  int64_t batch, height, width, channels;
};

Problem check_inputs(const torch::Tensor& fmap1, const std::vector<torch::Tensor>& fmap2,
                     const torch::Tensor& coords, int64_t radius) {
  TORCH_CHECK(radius >= 1 && radius <= 4, "radius must be in [1, 4], got ", radius);
  TORCH_CHECK(!fmap2.empty(), "at least one frame-2 level is required");
  check_map(fmap1, "fmap1");
  const Problem pr{fmap1.size(0), fmap1.size(1), fmap1.size(2), fmap1.size(3)};
  TORCH_CHECK(pr.channels % 4 == 0, "channels must be a multiple of 4, got ", pr.channels);
  for (const auto& f : fmap2) {
    check_map(f, "fmap2");
    TORCH_CHECK(f.size(0) == pr.batch && f.size(3) == pr.channels,
                "fmap2 levels must match fmap1 in batch and channels");
    TORCH_CHECK(f.device() == fmap1.device(), "fmap2 must be on the fmap1 device");
  }
  TORCH_CHECK(coords.is_cuda() && coords.scalar_type() == torch::kFloat32 && coords.is_contiguous(),
              "coords must be a contiguous float32 CUDA tensor");
  TORCH_CHECK(coords.dim() == 4 && coords.size(0) == pr.batch && coords.size(1) == pr.height &&
                  coords.size(2) == pr.width && coords.size(3) == 2,
              "coords must be (B, H, W, 2) matching fmap1");
  TORCH_CHECK(coords.device() == fmap1.device(), "coords must be on the fmap1 device");
  return pr;
}

Geometry level_geometry(const Problem& pr, const torch::Tensor& fmap2, int64_t radius, size_t level,
                        size_t levels) {
  const int K = 2 * radius + 1;
  Geometry g;
  g.height = pr.height; g.width = pr.width;
  g.height2 = fmap2.size(1); g.width2 = fmap2.size(2);
  g.channels = pr.channels;
  g.out_channels = static_cast<int>(levels) * K * K;
  g.out_offset = static_cast<int>(level) * K * K;
  g.coord_scale = 1.f / static_cast<float>(1 << level);
  g.value_scale = 1.f / sqrtf(static_cast<float>(pr.channels));
  return g;
}

// Blocks get 48 KB of dynamic shared memory unless the kernel opts in to more.
template <typename Kernel>
void allow_shared(Kernel kernel, size_t bytes) {
  if (bytes > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
  }
}

template <int R>
void launch_forward(const torch::Tensor& fmap1, const torch::Tensor& fmap2, const torch::Tensor& coords,
                    torch::Tensor& out, const Geometry& g, cudaStream_t stream) {
  constexpr int CC = kForwardChunk;
  const dim3 grid((g.width + kTileW - 1) / kTileW, (g.height + kTileH - 1) / kTileH, fmap1.size(0));
  const dim3 block(kPixels, 2 * R + 2);
  const size_t shared = ((kMaxPositions + 1) * (CC + 4) + kPixels * (CC + 4)) * sizeof(float);
  allow_shared(correlation_forward_kernel<R, CC>, shared);
  correlation_forward_kernel<R, CC><<<grid, block, shared, stream>>>(
      fmap1.data_ptr<float>(), fmap2.data_ptr<float>(), coords.data_ptr<float>(), out.data_ptr<float>(), g);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int R>
void launch_backward(const torch::Tensor& fmap1, const torch::Tensor& fmap2, const torch::Tensor& coords,
                     const torch::Tensor& grad, torch::Tensor& grad1, torch::Tensor& grad2,
                     const Geometry& g, cudaStream_t stream) {
  constexpr int CC = kBackwardChunk;
  const dim3 grid((g.width + kTileW - 1) / kTileW, (g.height + kTileH - 1) / kTileH, fmap1.size(0));
  const dim3 block(kPixels, 2 * R + 2);
  const size_t shared = (kMaxBackwardPositions * (CC + 4) + kPixels * (CC + 4) +
                         kPixels * ((2 * R + 2) * (2 * R + 2) + 1) + 2 * kPixels * CC) * sizeof(float);
  allow_shared(correlation_backward_kernel<R, CC>, shared);
  correlation_backward_kernel<R, CC><<<grid, block, shared, stream>>>(
      fmap1.data_ptr<float>(), fmap2.data_ptr<float>(), coords.data_ptr<float>(), grad.data_ptr<float>(),
      grad1.data_ptr<float>(), grad2.data_ptr<float>(), g);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define DISPATCH_RADIUS(radius, ...)                      \
  switch (radius) {                                       \
    case 1: { constexpr int R = 1; __VA_ARGS__; break; }  \
    case 2: { constexpr int R = 2; __VA_ARGS__; break; }  \
    case 3: { constexpr int R = 3; __VA_ARGS__; break; }  \
    case 4: { constexpr int R = 4; __VA_ARGS__; break; }  \
  }

}  // namespace

torch::Tensor correlation_forward(const torch::Tensor& fmap1, const std::vector<torch::Tensor>& fmap2,
                                  const torch::Tensor& coords, int64_t radius) {
  const Problem pr = check_inputs(fmap1, fmap2, coords, radius);
  const c10::cuda::CUDAGuard guard(fmap1.device());
  const int K = 2 * radius + 1;
  auto out = torch::empty({pr.batch, static_cast<int64_t>(fmap2.size()) * K * K, pr.height, pr.width},
                          fmap1.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  for (size_t level = 0; level < fmap2.size(); ++level) {
    const Geometry g = level_geometry(pr, fmap2[level], radius, level, fmap2.size());
    DISPATCH_RADIUS(radius, launch_forward<R>(fmap1, fmap2[level], coords, out, g, stream));
  }
  return out;
}

std::vector<torch::Tensor> correlation_backward(const torch::Tensor& fmap1,
                                                const std::vector<torch::Tensor>& fmap2,
                                                const torch::Tensor& coords, const torch::Tensor& grad,
                                                int64_t radius) {
  const Problem pr = check_inputs(fmap1, fmap2, coords, radius);
  const int K = 2 * radius + 1;
  TORCH_CHECK(grad.is_cuda() && grad.scalar_type() == torch::kFloat32 && grad.is_contiguous(),
              "grad must be a contiguous float32 CUDA tensor");
  TORCH_CHECK(grad.dim() == 4 && grad.size(0) == pr.batch &&
                  grad.size(1) == static_cast<int64_t>(fmap2.size()) * K * K &&
                  grad.size(2) == pr.height && grad.size(3) == pr.width,
              "grad must match the forward output");
  TORCH_CHECK(grad.device() == fmap1.device(), "grad must be on the fmap1 device");
  const c10::cuda::CUDAGuard guard(fmap1.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  std::vector<torch::Tensor> grads;
  grads.push_back(torch::zeros_like(fmap1));
  for (size_t level = 0; level < fmap2.size(); ++level) {
    grads.push_back(torch::zeros_like(fmap2[level]));
    const Geometry g = level_geometry(pr, fmap2[level], radius, level, fmap2.size());
    DISPATCH_RADIUS(radius, launch_backward<R>(fmap1, fmap2[level], coords, grad, grads[0],
                                               grads.back(), g, stream));
  }
  return grads;
}
