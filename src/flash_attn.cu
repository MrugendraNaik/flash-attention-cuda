// =============================================================================
// FlashAttention (forward) from scratch in CUDA C++  vs.  naive 3-kernel attention
//
//   O = softmax(Q K^T / sqrt(d)) V        Q,K,V,O : [B*H, N, D], fp32, D = 64
//
// Naive:  S = QK^T (N x N materialised in HBM) -> row softmax -> O = P V
// Flash:  one fused kernel, K/V streamed through shared memory in tiles,
//         online softmax (running max m, running sum l), never writes S or P.
//
// Build:  make            (see Makefile; set ARCH for your GPU)
// Run:    ./flash_attn                        -> verification + benchmark sweep
//         ./flash_attn --n 4096 --causal      -> single config
//         ./flash_attn --profile --n 4096     -> one launch per kernel (for ncu)
// =============================================================================
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error: %s  (%s:%d)\n", cudaGetErrorString(err__),   \
              __FILE__, __LINE__);                                              \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)

constexpr unsigned FULL_MASK = 0xffffffffu;

// ----------------------------------------------------------------------------
// FlashAttention kernel configuration
// ----------------------------------------------------------------------------
constexpr int HEAD_DIM      = 64;               // D
constexpr int BR            = 16;               // query rows per thread block
constexpr int BC            = 32;               // keys per K/V tile (= warp size)
constexpr int FA_WARPS      = 4;
constexpr int FA_THREADS    = FA_WARPS * 32;    // 128
constexpr int ROWS_PER_WARP = BR / FA_WARPS;    // 4
static_assert(HEAD_DIM == 64, "each lane owns 2 output dims: D must be 64");
static_assert(BC == 32, "one key per lane");
static_assert(BR % FA_WARPS == 0, "BR must divide evenly among warps");

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, off));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
  return v;
}

// Work decomposition
//   grid  = (ceil(N / BR), B*H)    block = 128 threads (4 warps)
//   Each warp owns ROWS_PER_WARP query rows. For a K/V tile of 32 keys,
//   lane j computes the score against key j, the warp reduces max/sum with
//   shuffles, then every lane accumulates 2 of the 64 output dimensions.
//
// Shared memory (static, ~20.5 KB):
//   sQ [BR][D]      query tile, pre-multiplied by 1/sqrt(d)
//   sK [BC][D+1]    +1 padding: lane j reads row j  -> conflict-free columns
//   sV [BC][D]      lanes read consecutive columns -> conflict-free
__global__ void __launch_bounds__(FA_THREADS)
flash_attn_fwd_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                      const float* __restrict__ V, float* __restrict__ O,
                      int N, float scale, bool causal) {
  __shared__ float sQ[BR][HEAD_DIM];
  __shared__ float sK[BC][HEAD_DIM + 1];
  __shared__ float sV[BC][HEAD_DIM];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q0   = blockIdx.x * BR;
  const size_t head_off = static_cast<size_t>(blockIdx.y) * N * HEAD_DIM;

  const float* Qh = Q + head_off;
  const float* Kh = K + head_off;
  const float* Vh = V + head_off;
  float*       Oh = O + head_off;

  // ---- load Q tile once (coalesced), fold the softmax scale in here ----
  for (int i = tid; i < BR * HEAD_DIM; i += FA_THREADS) {
    const int r = i / HEAD_DIM, c = i % HEAD_DIM, q = q0 + r;
    sQ[r][c] = (q < N) ? Qh[static_cast<size_t>(q) * HEAD_DIM + c] * scale : 0.f;
  }

  // ---- per-row online-softmax state, kept in registers ----
  float m[ROWS_PER_WARP], l[ROWS_PER_WARP], acc0[ROWS_PER_WARP], acc1[ROWS_PER_WARP];
#pragma unroll
  for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
    m[rr] = -INFINITY; l[rr] = 0.f; acc0[rr] = 0.f; acc1[rr] = 0.f;
  }

  // Causal: keys beyond the last query row of this block are always masked,
  // so whole tiles can be skipped (≈2x less work).
  const int kv_end = causal ? min(N, q0 + BR) : N;

  for (int k0 = 0; k0 < kv_end; k0 += BC) {
    __syncthreads();  // previous tile fully consumed (and sQ visible on iter 0)
    for (int i = tid; i < BC * HEAD_DIM; i += FA_THREADS) {
      const int r = i / HEAD_DIM, c = i % HEAD_DIM, k = k0 + r;
      const bool ok = k < N;
      const size_t g = static_cast<size_t>(k) * HEAD_DIM + c;
      sK[r][c] = ok ? Kh[g] : 0.f;
      sV[r][c] = ok ? Vh[g] : 0.f;
    }
    __syncthreads();

    const int key = k0 + lane;

#pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
      const int r = warp * ROWS_PER_WARP + rr;
      const int q = q0 + r;

      // s = (q · k_lane) / sqrt(d)   — sQ[r][c] is a broadcast read
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < HEAD_DIM; ++c) s = fmaf(sQ[r][c], sK[lane][c], s);

      const bool valid = (key < N) && (!causal || key <= q);
      s = valid ? s : -INFINITY;

      // online softmax update
      const float m_new = fmaxf(m[rr], warp_max(s));
      const float p     = (s == -INFINITY) ? 0.f : __expf(s - m_new);
      const float corr  = (m[rr] == -INFINITY) ? 0.f : __expf(m[rr] - m_new);

      l[rr]    = l[rr] * corr + warp_sum(p);
      acc0[rr] *= corr;
      acc1[rr] *= corr;

      // acc += P_tile · V_tile : broadcast p_j from lane j, lane owns dims lane, lane+32
#pragma unroll
      for (int j = 0; j < BC; ++j) {
        const float pj = __shfl_sync(FULL_MASK, p, j);
        acc0[rr] = fmaf(pj, sV[j][lane], acc0[rr]);
        acc1[rr] = fmaf(pj, sV[j][lane + 32], acc1[rr]);
      }
      m[rr] = m_new;
    }
  }

  // ---- normalise and write O (coalesced: lanes write consecutive dims) ----
#pragma unroll
  for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
    const int q = q0 + warp * ROWS_PER_WARP + rr;
    if (q < N) {
      const float inv = (l[rr] > 0.f) ? 1.f / l[rr] : 0.f;
      Oh[static_cast<size_t>(q) * HEAD_DIM + lane]      = acc0[rr] * inv;
      Oh[static_cast<size_t>(q) * HEAD_DIM + lane + 32] = acc1[rr] * inv;
    }
  }
}

// ----------------------------------------------------------------------------
// Naive baseline: 3 kernels, materialises the N x N score matrix per head
// ----------------------------------------------------------------------------
constexpr int TILE = 16;

// S[bh][i][j] = scale * Q[bh][i] · K[bh][j]
__global__ void naive_scores_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                    float* __restrict__ S, int N, float scale) {
  __shared__ float sQ[TILE][TILE];
  __shared__ float sK[TILE][TILE + 1];
  const int bh = blockIdx.z;
  const int row = blockIdx.y * TILE + threadIdx.y;      // query index
  const int col = blockIdx.x * TILE + threadIdx.x;      // key index
  const int krow = blockIdx.x * TILE + threadIdx.y;     // key row loaded by this thread
  const float* Qh = Q + static_cast<size_t>(bh) * N * HEAD_DIM;
  const float* Kh = K + static_cast<size_t>(bh) * N * HEAD_DIM;

  float acc = 0.f;
  for (int t = 0; t < HEAD_DIM; t += TILE) {
    sQ[threadIdx.y][threadIdx.x] =
        (row < N) ? Qh[static_cast<size_t>(row) * HEAD_DIM + t + threadIdx.x] : 0.f;
    sK[threadIdx.y][threadIdx.x] =
        (krow < N) ? Kh[static_cast<size_t>(krow) * HEAD_DIM + t + threadIdx.x] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc = fmaf(sQ[threadIdx.y][k], sK[threadIdx.x][k], acc);
    __syncthreads();
  }
  if (row < N && col < N)
    S[static_cast<size_t>(bh) * N * N + static_cast<size_t>(row) * N + col] = acc * scale;
}

// In-place row softmax on S (optionally causal). One block per row.
constexpr int SM_THREADS = 256;
__global__ void naive_softmax_kernel(float* __restrict__ S, int N, bool causal) {
  __shared__ float red[SM_THREADS / 32];
  const int row = blockIdx.x, bh = blockIdx.y;
  float* Sr = S + static_cast<size_t>(bh) * N * N + static_cast<size_t>(row) * N;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int limit = causal ? row + 1 : N;   // keys [limit, N) are masked

  float mx = -INFINITY;
  for (int j = threadIdx.x; j < limit; j += SM_THREADS) mx = fmaxf(mx, Sr[j]);
  mx = warp_max(mx);
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = (lane < SM_THREADS / 32) ? red[lane] : -INFINITY;
  mx = warp_max(mx);            // every warp computes the block max
  __syncthreads();

  float sum = 0.f;
  for (int j = threadIdx.x; j < limit; j += SM_THREADS) {
    const float e = __expf(Sr[j] - mx);
    Sr[j] = e;
    sum += e;
  }
  sum = warp_sum(sum);
  if (lane == 0) red[warp] = sum;
  __syncthreads();
  sum = (lane < SM_THREADS / 32) ? red[lane] : 0.f;
  sum = warp_sum(sum);

  const float inv = 1.f / sum;
  for (int j = threadIdx.x; j < N; j += SM_THREADS) Sr[j] = (j < limit) ? Sr[j] * inv : 0.f;
}

// O[bh][i][c] = sum_j P[bh][i][j] * V[bh][j][c]
__global__ void naive_pv_kernel(const float* __restrict__ P, const float* __restrict__ V,
                                float* __restrict__ O, int N) {
  __shared__ float sP[TILE][TILE];
  __shared__ float sV[TILE][TILE];
  const int bh = blockIdx.z;
  const int row = blockIdx.y * TILE + threadIdx.y;   // query index
  const int col = blockIdx.x * TILE + threadIdx.x;   // output dim
  const float* Ph = P + static_cast<size_t>(bh) * N * N;
  const float* Vh = V + static_cast<size_t>(bh) * N * HEAD_DIM;

  float acc = 0.f;
  for (int t = 0; t < N; t += TILE) {
    const int pj = t + threadIdx.x, vj = t + threadIdx.y;
    sP[threadIdx.y][threadIdx.x] =
        (row < N && pj < N) ? Ph[static_cast<size_t>(row) * N + pj] : 0.f;
    sV[threadIdx.y][threadIdx.x] = (vj < N) ? Vh[static_cast<size_t>(vj) * HEAD_DIM + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc = fmaf(sP[threadIdx.y][k], sV[k][threadIdx.x], acc);
    __syncthreads();
  }
  if (row < N) O[static_cast<size_t>(bh) * N * HEAD_DIM + static_cast<size_t>(row) * HEAD_DIM + col] = acc;
}

// ----------------------------------------------------------------------------
// Host launchers
// ----------------------------------------------------------------------------
void launch_flash(const float* Q, const float* K, const float* V, float* O,
                  int BH, int N, bool causal, cudaStream_t s = 0) {
  dim3 grid((N + BR - 1) / BR, BH);
  flash_attn_fwd_kernel<<<grid, FA_THREADS, 0, s>>>(Q, K, V, O, N,
                                                    1.f / std::sqrt(float(HEAD_DIM)), causal);
}

void launch_naive(const float* Q, const float* K, const float* V, float* O, float* S,
                  int BH, int N, bool causal, cudaStream_t s = 0) {
  const float scale = 1.f / std::sqrt(float(HEAD_DIM));
  dim3 blk(TILE, TILE);
  dim3 g1((N + TILE - 1) / TILE, (N + TILE - 1) / TILE, BH);
  naive_scores_kernel<<<g1, blk, 0, s>>>(Q, K, S, N, scale);
  naive_softmax_kernel<<<dim3(N, BH), SM_THREADS, 0, s>>>(S, N, causal);
  dim3 g3(HEAD_DIM / TILE, (N + TILE - 1) / TILE, BH);
  naive_pv_kernel<<<g3, blk, 0, s>>>(S, V, O, N);
}

// ----------------------------------------------------------------------------
// CPU reference (double precision) for correctness
// ----------------------------------------------------------------------------
void cpu_attention(const std::vector<float>& Q, const std::vector<float>& K,
                   const std::vector<float>& V, std::vector<float>& O,
                   int BH, int N, bool causal) {
  const double scale = 1.0 / std::sqrt(double(HEAD_DIM));
  std::vector<double> s(N);
  for (int bh = 0; bh < BH; ++bh) {
    const size_t off = static_cast<size_t>(bh) * N * HEAD_DIM;
    for (int i = 0; i < N; ++i) {
      const int limit = causal ? i + 1 : N;
      double mx = -1e300;
      for (int j = 0; j < limit; ++j) {
        double d = 0;
        for (int c = 0; c < HEAD_DIM; ++c)
          d += double(Q[off + size_t(i) * HEAD_DIM + c]) * K[off + size_t(j) * HEAD_DIM + c];
        s[j] = d * scale;
        mx = std::max(mx, s[j]);
      }
      double sum = 0;
      for (int j = 0; j < limit; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
      for (int c = 0; c < HEAD_DIM; ++c) {
        double acc = 0;
        for (int j = 0; j < limit; ++j) acc += s[j] * V[off + size_t(j) * HEAD_DIM + c];
        O[off + size_t(i) * HEAD_DIM + c] = float(acc / sum);
      }
    }
  }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

// ----------------------------------------------------------------------------
// Benchmark helpers
// ----------------------------------------------------------------------------
struct Buffers {
  float *Q = nullptr, *K = nullptr, *V = nullptr, *O_flash = nullptr, *O_naive = nullptr, *S = nullptr;
  size_t qkv_elems = 0, s_elems = 0;
  void alloc(int BH, int N, bool with_naive) {
    qkv_elems = size_t(BH) * N * HEAD_DIM;
    CUDA_CHECK(cudaMalloc(&Q, qkv_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&K, qkv_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&V, qkv_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&O_flash, qkv_elems * sizeof(float)));
    if (with_naive) {
      s_elems = size_t(BH) * N * N;
      CUDA_CHECK(cudaMalloc(&O_naive, qkv_elems * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&S, s_elems * sizeof(float)));
    }
  }
  void free_all() {
    for (float* p : {Q, K, V, O_flash, O_naive, S}) if (p) CUDA_CHECK(cudaFree(p));
    *this = Buffers{};
  }
};

std::vector<float> random_vec(size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

template <typename F>
float time_ms(F&& fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaGetLastError());
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(b));
  CUDA_CHECK(cudaEventSynchronize(b));
  CUDA_CHECK(cudaGetLastError());
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  return ms / iters;
}

struct Args {
  int B = 2, H = 8, N = -1, iters = 20;
  bool causal = false, profile = false, no_naive = false, verify = true;
  std::string csv = "results.csv";
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (k == "--b") a.B = std::atoi(next());
    else if (k == "--h") a.H = std::atoi(next());
    else if (k == "--n") a.N = std::atoi(next());
    else if (k == "--iters") a.iters = std::atoi(next());
    else if (k == "--csv") a.csv = next();
    else if (k == "--causal") a.causal = true;
    else if (k == "--profile") a.profile = true;
    else if (k == "--no-naive") a.no_naive = true;
    else if (k == "--no-verify") a.verify = false;
    else {
      printf("usage: %s [--b B] [--h H] [--n N] [--causal] [--iters I] [--csv file]\n"
             "          [--no-naive] [--no-verify] [--profile]\n", argv[0]);
      std::exit(k == "--help" ? 0 : 1);
    }
  }
  return a;
}

// Verify both GPU paths against the double-precision CPU reference
bool verify_against_cpu(bool causal) {
  const int BH = 2, N = 200;  // N not a multiple of BR/BC -> exercises edge masking
  const size_t n = size_t(BH) * N * HEAD_DIM;
  auto hQ = random_vec(n, 1), hK = random_vec(n, 2), hV = random_vec(n, 3);
  std::vector<float> ref(n), out_f(n), out_n(n);
  cpu_attention(hQ, hK, hV, ref, BH, N, causal);

  Buffers d; d.alloc(BH, N, true);
  CUDA_CHECK(cudaMemcpy(d.Q, hQ.data(), n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d.K, hK.data(), n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d.V, hV.data(), n * 4, cudaMemcpyHostToDevice));
  launch_flash(d.Q, d.K, d.V, d.O_flash, BH, N, causal);
  launch_naive(d.Q, d.K, d.V, d.O_naive, d.S, BH, N, causal);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(out_f.data(), d.O_flash, n * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(out_n.data(), d.O_naive, n * 4, cudaMemcpyDeviceToHost));
  d.free_all();

  const float ef = max_abs_diff(out_f, ref), en = max_abs_diff(out_n, ref);
  const float tol = 1e-4f;
  printf("  verify (causal=%d, N=%d): flash max|err| = %.2e   naive max|err| = %.2e   %s\n",
         causal, N, ef, en, (ef < tol && en < tol) ? "PASS" : "FAIL");
  return ef < tol && en < tol;
}

int main(int argc, char** argv) {
  Args args = parse(argc, argv);

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s  (sm_%d%d, %d SMs, %.1f GB)\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

  // ---------------- profiling mode: exactly one launch of each kernel -------
  if (args.profile) {
    const int N = args.N > 0 ? args.N : 4096, BH = args.B * args.H;
    Buffers d; d.alloc(BH, N, !args.no_naive);
    auto h = random_vec(d.qkv_elems, 7);
    for (float* p : {d.Q, d.K, d.V})
      CUDA_CHECK(cudaMemcpy(p, h.data(), d.qkv_elems * 4, cudaMemcpyHostToDevice));
    launch_flash(d.Q, d.K, d.V, d.O_flash, BH, N, args.causal);
    if (!args.no_naive) launch_naive(d.Q, d.K, d.V, d.O_naive, d.S, BH, N, args.causal);
    CUDA_CHECK(cudaDeviceSynchronize());
    d.free_all();
    printf("profile run done (B=%d H=%d N=%d causal=%d)\n", args.B, args.H, N, args.causal);
    return 0;
  }

  // ---------------- correctness ---------------------------------------------
  if (args.verify) {
    printf("\nCorrectness vs double-precision CPU reference\n");
    const bool ok_full   = verify_against_cpu(false);   // run both, report both
    const bool ok_causal = verify_against_cpu(true);
    if (!(ok_full && ok_causal)) { fprintf(stderr, "verification failed\n"); return 1; }
  }

  // ---------------- benchmark sweep -----------------------------------------
  std::vector<int> Ns = args.N > 0 ? std::vector<int>{args.N}
                                   : std::vector<int>{512, 1024, 2048, 4096, 8192};
  const int BH = args.B * args.H;
  // naive needs a BH x N x N fp32 buffer; skip it when that would not fit
  const size_t naive_budget = size_t(prop.totalGlobalMem * 0.6);

  FILE* csv = std::fopen(args.csv.c_str(), "w");
  if (csv) std::fprintf(csv, "B,H,N,D,causal,naive_ms,flash_ms,speedup,flash_tflops,"
                             "naive_tflops,flash_ideal_GBps,max_abs_diff\n");

  printf("\nB=%d H=%d D=%d causal=%d  (avg of %d iters)\n", args.B, args.H, HEAD_DIM,
         args.causal, args.iters);
  printf("%7s %12s %12s %9s %13s %13s %12s\n", "N", "naive (ms)", "flash (ms)", "speedup",
         "flash TFLOPS", "naive TFLOPS", "max|diff|");

  for (int N : Ns) {
    const size_t s_bytes = size_t(BH) * N * N * sizeof(float);
    const bool run_naive = !args.no_naive && s_bytes < naive_budget;
    Buffers d; d.alloc(BH, N, run_naive);
    auto hQ = random_vec(d.qkv_elems, 11), hK = random_vec(d.qkv_elems, 12),
         hV = random_vec(d.qkv_elems, 13);
    CUDA_CHECK(cudaMemcpy(d.Q, hQ.data(), d.qkv_elems * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.K, hK.data(), d.qkv_elems * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.V, hV.data(), d.qkv_elems * 4, cudaMemcpyHostToDevice));

    // 2 matmuls x 2*N*N*D flops each; causal does ~half the work
    const double flops = 4.0 * BH * double(N) * N * HEAD_DIM * (args.causal ? 0.5 : 1.0);
    // minimum HBM traffic for flash: read Q,K,V once + write O once
    const double ideal_bytes = 4.0 * d.qkv_elems * sizeof(float);

    const float flash_ms = time_ms([&] {
      launch_flash(d.Q, d.K, d.V, d.O_flash, BH, N, args.causal);
    }, 3, args.iters);

    float naive_ms = NAN, diff = NAN;
    if (run_naive) {
      naive_ms = time_ms([&] {
        launch_naive(d.Q, d.K, d.V, d.O_naive, d.S, BH, N, args.causal);
      }, 3, args.iters);
      std::vector<float> a(d.qkv_elems), b(d.qkv_elems);
      CUDA_CHECK(cudaMemcpy(a.data(), d.O_flash, d.qkv_elems * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b.data(), d.O_naive, d.qkv_elems * 4, cudaMemcpyDeviceToHost));
      diff = max_abs_diff(a, b);
    }

    const double ftf = flops / (flash_ms * 1e-3) / 1e12;
    const double ntf = run_naive ? flops / (naive_ms * 1e-3) / 1e12 : NAN;
    const double sp  = run_naive ? naive_ms / flash_ms : NAN;
    const double gbs = ideal_bytes / (flash_ms * 1e-3) / 1e9;

    if (run_naive)
      printf("%7d %12.3f %12.3f %8.2fx %13.2f %13.2f %12.2e\n", N, naive_ms, flash_ms, sp, ftf, ntf, diff);
    else
      printf("%7d %12s %12.3f %9s %13.2f %13s %12s\n", N, "skipped*", flash_ms, "-", ftf, "-", "-");

    if (csv) std::fprintf(csv, "%d,%d,%d,%d,%d,%.4f,%.4f,%.3f,%.3f,%.3f,%.1f,%.3e\n",
                          args.B, args.H, N, HEAD_DIM, args.causal, naive_ms, flash_ms,
                          sp, ftf, ntf, gbs, diff);
    d.free_all();
  }
  if (csv) { std::fclose(csv); printf("\nresults written to %s\n", args.csv.c_str()); }
  printf("* naive skipped when the N x N score buffer would not fit in memory "
         "(that is the point of FlashAttention)\n");
  return 0;
}
