// Native AVX2 + FMA + Persistent Thread Pool Unquantized BF16 MoE Expert Engine (v2)
// for Qwen4-35B-A3B.
//
// Zero weight quantization: every single weight is 100% bit-exact BF16!
// New in v2:
//  1. Persistent Spin-Wait + Yield C++ Thread Pool (zero OpenMP vcomp140 wakeup overhead).
//  2. Bit-Exact Lossless 4-Bit Exponent LUT format (`Lut4Expert`, ~4.57 MiB vs 6.00 MiB raw,
//     0 mismatched bits, 0 inner-loop branches via exact +0.0f escape masking + post-fixup).
//  3. Neuron-major `down_T[512, 2048]` AXPY accumulation (100% sequential DDR5 streaming,
//     zero horizontal sums, trivial O(m) sparse skipping).
//  4. Optional Goldmine 3 `up_proj`-guided sparse CPU GEMM (`neuron_top_m` = 192 / 256 / 512):
//     computes `up = X @ W_up^T`, selects top-m neurons by `|up_j| * ||down_T[j]||_2`, and
//     reads ONLY those active rows of `W_gate` and `W_down_T` from DDR5!

#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static constexpr int Q4_H = 2048;
static constexpr int Q4_I = 512;
static constexpr int LUT4_ROW_BLOCKS = Q4_H / 16;          // 128 blocks of 16 weights
static constexpr int LUT4_ROW_BYTES  = LUT4_ROW_BLOCKS * 24; // 3,072 bytes per row
static constexpr int LUT4_MAT_BYTES  = Q4_I * LUT4_ROW_BYTES; // 1,572,864 bytes (1.500 MiB)
static constexpr uint32_t LUT4_MAX_ESCAPES = 16384;         // >20x observed Qwen4 escape count (~700)

struct Lut4Escape {
    uint16_t col;
    uint16_t orig_bf16;
};

struct alignas(64) Lut4Expert {
    uint8_t  lut[16];
    uint32_t num_escapes;
    uint32_t overflow;
    uint32_t esc_offsets[3 * Q4_I + 1];   // 0..511: gate, 512..1023: up, 1024..1535: down_T
    float    down_norms[Q4_I];            // L2 norm of each down_T[j, 0..2047]
    alignas(64) uint8_t gate_data[LUT4_MAT_BYTES];
    alignas(64) uint8_t up_data[LUT4_MAT_BYTES];
    alignas(64) uint8_t dnT_data[LUT4_MAT_BYTES];
    alignas(64) Lut4Escape escapes[LUT4_MAX_ESCAPES];
};

// ============================================================================
// Persistent Spin-Yield C++ Thread Pool (No OpenMP barrier/wakeup overhead!)
// ============================================================================
namespace {

using TaskFn = void(*)(int task_id, int tid, void* ctx);

class PersistentPool {
public:
    explicit PersistentPool(int n_threads)
        : n_threads_(std::max(1, n_threads)),
          stop_(false),
          gen_(0),
          total_tasks_(0),
          next_task_(0),
          done_workers_(0),
          cur_fn_(nullptr),
          cur_ctx_(nullptr) {
        workers_.reserve(n_threads_ - 1);
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back(&PersistentPool::worker_loop, this, t);
        }
    }

    int num_threads() const { return n_threads_; }

    // Execute [0, total_tasks) dynamically across `use_threads` (calling thread is tid=0).
    void run(int total_tasks, TaskFn fn, void* ctx, int use_threads = 0) {
        if (total_tasks <= 0) return;
        int active = (use_threads > 0 && use_threads < n_threads_) ? use_threads : n_threads_;
        if (active <= 1 || total_tasks == 1) {
            for (int t = 0; t < total_tasks; ++t) fn(t, 0, ctx);
            return;
        }

        std::lock_guard<std::mutex> call_lk(call_mtx_);
        cur_fn_ = fn;
        cur_ctx_ = ctx;
        total_tasks_ = total_tasks;
        active_threads_ = active;
        next_task_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(wake_mtx_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        wake_cv_.notify_all();

        // Main thread participates as tid = 0
        consume_tasks(0);

        // Wait for all active worker threads (spin briefly then yield)
        const int target_workers = active - 1;
        int spins = 0;
        while (done_workers_.load(std::memory_order_acquire) < target_workers) {
            if (spins < 4096) {
                _mm_pause();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    void consume_tasks(int tid) {
        TaskFn fn = cur_fn_;
        void* ctx = cur_ctx_;
        int total = total_tasks_;
        for (;;) {
            int task = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (task >= total) break;
            fn(task, tid, ctx);
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            // Brief spin-wait (covers ~20-50 us gap without starving Windows WDDM GPU driver!)
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int s = 0; s < 2048; ++s) {
                    _mm_pause();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen_gen) break;
                }
            }
            if (g == seen_gen) {
                std::unique_lock<std::mutex> lk(wake_mtx_);
                wake_cv_.wait(lk, [&] {
                    return gen_.load(std::memory_order_acquire) != seen_gen || stop_.load(std::memory_order_relaxed);
                });
                if (stop_.load(std::memory_order_relaxed)) return;
                g = gen_.load(std::memory_order_acquire);
            }
            seen_gen = g;
            if (tid < active_threads_) {
                consume_tasks(tid);
                done_workers_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    int n_threads_;
    std::atomic<bool> stop_;
    std::atomic<uint64_t> gen_;
    int total_tasks_;
    int active_threads_ = 1;
    std::atomic<int> next_task_;
    std::atomic<int> done_workers_;
    TaskFn cur_fn_;
    void* cur_ctx_;
    std::mutex call_mtx_;
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    std::vector<std::thread> workers_;
};

static std::mutex g_pool_init_mtx;
static PersistentPool* g_pool = nullptr;

static PersistentPool* get_pool() {
    PersistentPool* p = g_pool;
    if (p) return p;
    std::lock_guard<std::mutex> lk(g_pool_init_mtx);
    if (!g_pool) {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw < 1) hw = 8;
        g_pool = new PersistentPool(hw);
    }
    return g_pool;
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    __m128 sums = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline __m256 load_bf16_8(const uint16_t* ptr) {
    __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    __m256i w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16);
    return _mm256_castsi256_ps(w32);
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float safe_silu(float gv) {
    if (gv < -80.0f) return 0.0f;
    if (gv >  80.0f) return gv;
    return gv / (1.0f + std::exp(-gv));
}

// Decode 16 weights from a 24-byte Lut4 block into two exact FP32 __m256 vectors!
static inline void decode_lut4_16(
    const uint8_t* __restrict p,
    const __m128i lut_v,
    const __m128i mask_0f,
    const __m256i mask_em,
    __m256& wf0,
    __m256& wf1
) {
    __m128i b   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    __m128i n0  = _mm_and_si128(b, mask_0f);
    __m128i n1  = _mm_and_si128(_mm_srli_epi16(b, 4), mask_0f);
    __m128i e0  = _mm_shuffle_epi8(lut_v, n0);
    __m128i e1  = _mm_shuffle_epi8(lut_v, n1);
    __m128i lo0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8));
    __m128i lo1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 16));
    __m128i r0  = _mm_unpacklo_epi8(lo0, e0);
    __m128i r1  = _mm_unpacklo_epi8(lo1, e1);
    __m256i u0  = _mm256_cvtepu16_epi32(r0);
    __m256i u1  = _mm256_cvtepu16_epi32(r1);
    __m256i f0  = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(u0, 15), mask_em), _mm256_slli_epi32(u0, 31));
    __m256i f1  = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(u1, 15), mask_em), _mm256_slli_epi32(u1, 31));
    wf0 = _mm256_castsi256_ps(f0);
    wf1 = _mm256_castsi256_ps(f1);
}

// ============================================================================
// Raw BF16 Row GEMM (register-tiled for M = 1, 2, 3, 4, and general M >= 5)
// ============================================================================
static void bf16_gemm_rows(
    const float* __restrict X,
    const uint16_t* __restrict W,
    float* __restrict Y,
    int M,
    int K,
    int r0,
    int r1,
    int out_stride
) {
    if (M == 1) {
        const float* x0 = X;
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint16_t* w0 = W + (size_t)r * K;
            const uint16_t* w1 = w0 + K;
            const uint16_t* w2 = w1 + K;
            const uint16_t* w3 = w2 + K;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 xv = _mm256_loadu_ps(x0 + k);
                a0 = _mm256_fmadd_ps(load_bf16_8(w0 + k), xv, a0);
                a1 = _mm256_fmadd_ps(load_bf16_8(w1 + k), xv, a1);
                a2 = _mm256_fmadd_ps(load_bf16_8(w2 + k), xv, a2);
                a3 = _mm256_fmadd_ps(load_bf16_8(w3 + k), xv, a3);
            }
            Y[r]     = hsum256_ps(a0);
            Y[r + 1] = hsum256_ps(a1);
            Y[r + 2] = hsum256_ps(a2);
            Y[r + 3] = hsum256_ps(a3);
        }
        for (; r < r1; ++r) {
            const uint16_t* w0 = W + (size_t)r * K;
            __m256 a0 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                a0 = _mm256_fmadd_ps(load_bf16_8(w0 + k), _mm256_loadu_ps(x0 + k), a0);
            }
            Y[r] = hsum256_ps(a0);
        }
        return;
    }

    if (M == 2) {
        const float* x0 = X;
        const float* x1 = X + K;
        float* y0 = Y;
        float* y1 = Y + out_stride;
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint16_t* w0 = W + (size_t)r * K;
            const uint16_t* w1 = w0 + K;
            const uint16_t* w2 = w1 + K;
            const uint16_t* w3 = w2 + K;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 xv0 = _mm256_loadu_ps(x0 + k);
                __m256 xv1 = _mm256_loadu_ps(x1 + k);
                __m256 wf;
                wf = load_bf16_8(w0 + k); a00 = _mm256_fmadd_ps(wf, xv0, a00); a01 = _mm256_fmadd_ps(wf, xv1, a01);
                wf = load_bf16_8(w1 + k); a10 = _mm256_fmadd_ps(wf, xv0, a10); a11 = _mm256_fmadd_ps(wf, xv1, a11);
                wf = load_bf16_8(w2 + k); a20 = _mm256_fmadd_ps(wf, xv0, a20); a21 = _mm256_fmadd_ps(wf, xv1, a21);
                wf = load_bf16_8(w3 + k); a30 = _mm256_fmadd_ps(wf, xv0, a30); a31 = _mm256_fmadd_ps(wf, xv1, a31);
            }
            y0[r] = hsum256_ps(a00);     y1[r] = hsum256_ps(a01);
            y0[r + 1] = hsum256_ps(a10); y1[r + 1] = hsum256_ps(a11);
            y0[r + 2] = hsum256_ps(a20); y1[r + 2] = hsum256_ps(a21);
            y0[r + 3] = hsum256_ps(a30); y1[r + 3] = hsum256_ps(a31);
        }
        for (; r < r1; ++r) {
            const uint16_t* w0 = W + (size_t)r * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 wf = load_bf16_8(w0 + k);
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
            }
            y0[r] = hsum256_ps(a0);
            y1[r] = hsum256_ps(a1);
        }
        return;
    }

    if (M == 3) {
        const float* x0 = X;
        const float* x1 = X + K;
        const float* x2 = X + 2 * K;
        float* y0 = Y;
        float* y1 = Y + out_stride;
        float* y2 = Y + 2 * out_stride;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const uint16_t* w0 = W + (size_t)r * K;
            const uint16_t* w1 = w0 + K;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 xv0 = _mm256_loadu_ps(x0 + k);
                __m256 xv1 = _mm256_loadu_ps(x1 + k);
                __m256 xv2 = _mm256_loadu_ps(x2 + k);
                __m256 wf0 = load_bf16_8(w0 + k);
                a00 = _mm256_fmadd_ps(wf0, xv0, a00);
                a01 = _mm256_fmadd_ps(wf0, xv1, a01);
                a02 = _mm256_fmadd_ps(wf0, xv2, a02);
                __m256 wf1 = load_bf16_8(w1 + k);
                a10 = _mm256_fmadd_ps(wf1, xv0, a10);
                a11 = _mm256_fmadd_ps(wf1, xv1, a11);
                a12 = _mm256_fmadd_ps(wf1, xv2, a12);
            }
            y0[r] = hsum256_ps(a00);     y1[r] = hsum256_ps(a01);     y2[r] = hsum256_ps(a02);
            y0[r + 1] = hsum256_ps(a10); y1[r + 1] = hsum256_ps(a11); y2[r + 1] = hsum256_ps(a12);
        }
        for (; r < r1; ++r) {
            const uint16_t* w0 = W + (size_t)r * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 wf = load_bf16_8(w0 + k);
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
                a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + k), a2);
            }
            y0[r] = hsum256_ps(a0); y1[r] = hsum256_ps(a1); y2[r] = hsum256_ps(a2);
        }
        return;
    }

    if (M == 4) {
        const float* x0 = X;
        const float* x1 = X + K;
        const float* x2 = X + 2 * K;
        const float* x3 = X + 3 * K;
        float* y0 = Y;
        float* y1 = Y + out_stride;
        float* y2 = Y + 2 * out_stride;
        float* y3 = Y + 3 * out_stride;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const uint16_t* w0 = W + (size_t)r * K;
            const uint16_t* w1 = w0 + K;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 xv0 = _mm256_loadu_ps(x0 + k);
                __m256 xv1 = _mm256_loadu_ps(x1 + k);
                __m256 xv2 = _mm256_loadu_ps(x2 + k);
                __m256 xv3 = _mm256_loadu_ps(x3 + k);
                __m256 wf0 = load_bf16_8(w0 + k);
                a00 = _mm256_fmadd_ps(wf0, xv0, a00);
                a01 = _mm256_fmadd_ps(wf0, xv1, a01);
                a02 = _mm256_fmadd_ps(wf0, xv2, a02);
                a03 = _mm256_fmadd_ps(wf0, xv3, a03);
                __m256 wf1 = load_bf16_8(w1 + k);
                a10 = _mm256_fmadd_ps(wf1, xv0, a10);
                a11 = _mm256_fmadd_ps(wf1, xv1, a11);
                a12 = _mm256_fmadd_ps(wf1, xv2, a12);
                a13 = _mm256_fmadd_ps(wf1, xv3, a13);
            }
            y0[r] = hsum256_ps(a00);     y1[r] = hsum256_ps(a01);     y2[r] = hsum256_ps(a02);     y3[r] = hsum256_ps(a03);
            y0[r + 1] = hsum256_ps(a10); y1[r + 1] = hsum256_ps(a11); y2[r + 1] = hsum256_ps(a12); y3[r + 1] = hsum256_ps(a13);
        }
        for (; r < r1; ++r) {
            const uint16_t* w0 = W + (size_t)r * K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 wf = load_bf16_8(w0 + k);
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
                a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + k), a2);
                a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + k), a3);
            }
            y0[r] = hsum256_ps(a0); y1[r] = hsum256_ps(a1); y2[r] = hsum256_ps(a2); y3[r] = hsum256_ps(a3);
        }
        return;
    }

    const int ROW_STRIP = 16;
    for (int rs = r0; rs < r1; rs += ROW_STRIP) {
        int re = std::min(rs + ROW_STRIP, r1);
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mb = std::min(4, M - m0);
            bf16_gemm_rows(
                X + (size_t)m0 * K, W, Y + (size_t)m0 * out_stride,
                mb, K, rs, re, out_stride
            );
        }
    }
}

// ============================================================================
// Bit-Exact 4-Bit-LUT Fused AVX2 Dot-Product Micro-Kernel (K = 2048)
// ============================================================================
static inline void lut4_dot_row(
    const float* __restrict X,           // [M, 2048]
    const uint8_t* __restrict row_ptr,   // 3072 bytes (128 blocks x 24B)
    const __m128i lut_v,
    const Lut4Escape* __restrict escapes,
    uint32_t esc_b,
    uint32_t esc_e,
    float* __restrict out_vals,          // [M]
    int M
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i mask_em = _mm256_set1_epi32(0x7FFF0000);

    if (M == 1) {
        __m256 a0 = _mm256_setzero_ps();
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 wf0, wf1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, wf0, wf1);
            a0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(X + k), a0);
            a0 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(X + k + 8), a0);
        }
        float sum = hsum256_ps(a0);
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            sum += bf16_to_f32(escapes[i].orig_bf16) * X[escapes[i].col];
        }
        out_vals[0] = sum;
        return;
    }

    if (M == 2) {
        const float* x0 = X;
        const float* x1 = X + Q4_H;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 wf0, wf1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, wf0, wf1);
            a0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x0 + k), a0);
            a1 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x1 + k), a1);
            a0 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x0 + k + 8), a0);
            a1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x1 + k + 8), a1);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1);
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            uint16_t col = escapes[i].col;
            float wf = bf16_to_f32(escapes[i].orig_bf16);
            s0 += wf * x0[col];
            s1 += wf * x1[col];
        }
        out_vals[0] = s0;
        out_vals[1] = s1;
        return;
    }

    if (M == 3) {
        const float* x0 = X;
        const float* x1 = X + Q4_H;
        const float* x2 = X + 2 * Q4_H;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 wf0, wf1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, wf0, wf1);
            a0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x0 + k), a0);
            a1 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x1 + k), a1);
            a2 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x2 + k), a2);
            a0 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x0 + k + 8), a0);
            a1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x1 + k + 8), a1);
            a2 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x2 + k + 8), a2);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2);
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            uint16_t col = escapes[i].col;
            float wf = bf16_to_f32(escapes[i].orig_bf16);
            s0 += wf * x0[col];
            s1 += wf * x1[col];
            s2 += wf * x2[col];
        }
        out_vals[0] = s0; out_vals[1] = s1; out_vals[2] = s2;
        return;
    }

    if (M == 4) {
        const float* x0 = X;
        const float* x1 = X + Q4_H;
        const float* x2 = X + 2 * Q4_H;
        const float* x3 = X + 3 * Q4_H;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 wf0, wf1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, wf0, wf1);
            a0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x0 + k), a0);
            a1 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x1 + k), a1);
            a2 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x2 + k), a2);
            a3 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x3 + k), a3);
            a0 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x0 + k + 8), a0);
            a1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x1 + k + 8), a1);
            a2 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x2 + k + 8), a2);
            a3 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x3 + k + 8), a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            uint16_t col = escapes[i].col;
            float wf = bf16_to_f32(escapes[i].orig_bf16);
            s0 += wf * x0[col]; s1 += wf * x1[col]; s2 += wf * x2[col]; s3 += wf * x3[col];
        }
        out_vals[0] = s0; out_vals[1] = s1; out_vals[2] = s2; out_vals[3] = s3;
        return;
    }

    // M >= 5: sub-blocks of 4 tokens (row_ptr stays L1-resident across sub-blocks!)
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mb = std::min(4, M - m0);
        lut4_dot_row(X + (size_t)m0 * Q4_H, row_ptr, lut_v, escapes, esc_b, esc_e, out_vals + m0, mb);
    }
}

// 2-row fused Lut4 dot product for M=1 and M=2 to maximize DDR5 + FMA throughput!
static void lut4_gemm_range(
    const float* __restrict X,           // [M, 2048]
    const uint8_t* __restrict mat_data,  // [512, 3072]
    const __m128i lut_v,
    const Lut4Escape* __restrict escapes,
    const uint32_t* __restrict esc_offs, // base offset for this matrix's rows
    float* __restrict Y,                 // [M, out_stride]
    int M,
    int r0,
    int r1,
    int out_stride
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i mask_em = _mm256_set1_epi32(0x7FFF0000);

    if (M == 1) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t* p0 = mat_data + (size_t)r * LUT4_ROW_BYTES;
            const uint8_t* p1 = p0 + LUT4_ROW_BYTES;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            for (int k = 0; k < Q4_H; k += 16, p0 += 24, p1 += 24) {
                __m256 xv0 = _mm256_loadu_ps(X + k);
                __m256 xv1 = _mm256_loadu_ps(X + k + 8);
                __m256 w0, w1;
                decode_lut4_16(p0, lut_v, mask_0f, mask_em, w0, w1);
                a0 = _mm256_fmadd_ps(w0, xv0, a0);
                a0 = _mm256_fmadd_ps(w1, xv1, a0);
                decode_lut4_16(p1, lut_v, mask_0f, mask_em, w0, w1);
                a1 = _mm256_fmadd_ps(w0, xv0, a1);
                a1 = _mm256_fmadd_ps(w1, xv1, a1);
            }
            float s0 = hsum256_ps(a0);
            for (uint32_t i = esc_offs[r]; i < esc_offs[r + 1]; ++i)
                s0 += bf16_to_f32(escapes[i].orig_bf16) * X[escapes[i].col];
            float s1 = hsum256_ps(a1);
            for (uint32_t i = esc_offs[r + 1]; i < esc_offs[r + 2]; ++i)
                s1 += bf16_to_f32(escapes[i].orig_bf16) * X[escapes[i].col];
            Y[r - r0]     = s0;
            Y[r - r0 + 1] = s1;
        }
        for (; r < r1; ++r) {
            float v;
            lut4_dot_row(X, mat_data + (size_t)r * LUT4_ROW_BYTES, lut_v, escapes, esc_offs[r], esc_offs[r + 1], &v, 1);
            Y[r - r0] = v;
        }
        return;
    }

    float tmp[64];
    std::vector<float> tmp_big;
    float* dst_tmp = (M <= 64) ? tmp : (tmp_big.resize(M), tmp_big.data());
    for (int r = r0; r < r1; ++r) {
        lut4_dot_row(X, mat_data + (size_t)r * LUT4_ROW_BYTES, lut_v, escapes, esc_offs[r], esc_offs[r + 1], dst_tmp, M);
        int rl = r - r0;
        for (int m = 0; m < M; ++m) {
            Y[(size_t)m * out_stride + rl] = dst_tmp[m];
        }
    }
}

// ============================================================================
// Bit-Exact 4-Bit-LUT AXPY for down_T[j, 0..2047]:
//   For each token m in 0..M-1: Y[m, 0..2047] += h_vals[m] * down_T[j, 0..2047]
//   Reads down_T[j] ONCE sequentially from DDR5 across all M tokens!
// ============================================================================
static inline void lut4_axpy_row(
    const uint8_t* __restrict row_ptr,   // 3072 bytes
    const __m128i lut_v,
    const Lut4Escape* __restrict escapes,
    uint32_t esc_b,
    uint32_t esc_e,
    const float* __restrict h_vals,      // [M]
    float* __restrict Y,                 // [M, 2048]
    int M
) {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i mask_em = _mm256_set1_epi32(0x7FFF0000);

    if (M == 1) {
        __m256 hv = _mm256_set1_ps(h_vals[0]);
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 w0, w1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, w0, w1);
            _mm256_storeu_ps(Y + k,     _mm256_fmadd_ps(hv, w0, _mm256_loadu_ps(Y + k)));
            _mm256_storeu_ps(Y + k + 8, _mm256_fmadd_ps(hv, w1, _mm256_loadu_ps(Y + k + 8)));
        }
        float h0 = h_vals[0];
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            Y[escapes[i].col] += h0 * bf16_to_f32(escapes[i].orig_bf16);
        }
        return;
    }

    if (M == 2) {
        __m256 hv0 = _mm256_set1_ps(h_vals[0]);
        __m256 hv1 = _mm256_set1_ps(h_vals[1]);
        float* y0 = Y;
        float* y1 = Y + Q4_H;
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 w0, w1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, w0, w1);
            _mm256_storeu_ps(y0 + k,     _mm256_fmadd_ps(hv0, w0, _mm256_loadu_ps(y0 + k)));
            _mm256_storeu_ps(y0 + k + 8, _mm256_fmadd_ps(hv0, w1, _mm256_loadu_ps(y0 + k + 8)));
            _mm256_storeu_ps(y1 + k,     _mm256_fmadd_ps(hv1, w0, _mm256_loadu_ps(y1 + k)));
            _mm256_storeu_ps(y1 + k + 8, _mm256_fmadd_ps(hv1, w1, _mm256_loadu_ps(y1 + k + 8)));
        }
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            uint16_t col = escapes[i].col;
            float wf = bf16_to_f32(escapes[i].orig_bf16);
            y0[col] += h_vals[0] * wf;
            y1[col] += h_vals[1] * wf;
        }
        return;
    }

    if (M == 3) {
        __m256 hv0 = _mm256_set1_ps(h_vals[0]);
        __m256 hv1 = _mm256_set1_ps(h_vals[1]);
        __m256 hv2 = _mm256_set1_ps(h_vals[2]);
        float* y0 = Y;
        float* y1 = Y + Q4_H;
        float* y2 = Y + 2 * Q4_H;
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 w0, w1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, w0, w1);
            _mm256_storeu_ps(y0 + k,     _mm256_fmadd_ps(hv0, w0, _mm256_loadu_ps(y0 + k)));
            _mm256_storeu_ps(y0 + k + 8, _mm256_fmadd_ps(hv0, w1, _mm256_loadu_ps(y0 + k + 8)));
            _mm256_storeu_ps(y1 + k,     _mm256_fmadd_ps(hv1, w0, _mm256_loadu_ps(y1 + k)));
            _mm256_storeu_ps(y1 + k + 8, _mm256_fmadd_ps(hv1, w1, _mm256_loadu_ps(y1 + k + 8)));
            _mm256_storeu_ps(y2 + k,     _mm256_fmadd_ps(hv2, w0, _mm256_loadu_ps(y2 + k)));
            _mm256_storeu_ps(y2 + k + 8, _mm256_fmadd_ps(hv2, w1, _mm256_loadu_ps(y2 + k + 8)));
        }
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            uint16_t col = escapes[i].col;
            float wf = bf16_to_f32(escapes[i].orig_bf16);
            y0[col] += h_vals[0] * wf;
            y1[col] += h_vals[1] * wf;
            y2[col] += h_vals[2] * wf;
        }
        return;
    }

    if (M == 4) {
        __m256 hv0 = _mm256_set1_ps(h_vals[0]);
        __m256 hv1 = _mm256_set1_ps(h_vals[1]);
        __m256 hv2 = _mm256_set1_ps(h_vals[2]);
        __m256 hv3 = _mm256_set1_ps(h_vals[3]);
        float* y0 = Y;
        float* y1 = Y + Q4_H;
        float* y2 = Y + 2 * Q4_H;
        float* y3 = Y + 3 * Q4_H;
        const uint8_t* p = row_ptr;
        for (int k = 0; k < Q4_H; k += 16, p += 24) {
            __m256 w0, w1;
            decode_lut4_16(p, lut_v, mask_0f, mask_em, w0, w1);
            _mm256_storeu_ps(y0 + k,     _mm256_fmadd_ps(hv0, w0, _mm256_loadu_ps(y0 + k)));
            _mm256_storeu_ps(y0 + k + 8, _mm256_fmadd_ps(hv0, w1, _mm256_loadu_ps(y0 + k + 8)));
            _mm256_storeu_ps(y1 + k,     _mm256_fmadd_ps(hv1, w0, _mm256_loadu_ps(y1 + k)));
            _mm256_storeu_ps(y1 + k + 8, _mm256_fmadd_ps(hv1, w1, _mm256_loadu_ps(y1 + k + 8)));
            _mm256_storeu_ps(y2 + k,     _mm256_fmadd_ps(hv2, w0, _mm256_loadu_ps(y2 + k)));
            _mm256_storeu_ps(y2 + k + 8, _mm256_fmadd_ps(hv2, w1, _mm256_loadu_ps(y2 + k + 8)));
            _mm256_storeu_ps(y3 + k,     _mm256_fmadd_ps(hv3, w0, _mm256_loadu_ps(y3 + k)));
            _mm256_storeu_ps(y3 + k + 8, _mm256_fmadd_ps(hv3, w1, _mm256_loadu_ps(y3 + k + 8)));
        }
        for (uint32_t i = esc_b; i < esc_e; ++i) {
            uint16_t col = escapes[i].col;
            float wf = bf16_to_f32(escapes[i].orig_bf16);
            y0[col] += h_vals[0] * wf;
            y1[col] += h_vals[1] * wf;
            y2[col] += h_vals[2] * wf;
            y3[col] += h_vals[3] * wf;
        }
        return;
    }

    // M >= 5: process in groups of 4 tokens (row_ptr stays L1-resident!)
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mb = std::min(4, M - m0);
        lut4_axpy_row(row_ptr, lut_v, escapes, esc_b, esc_e, h_vals + m0, Y + (size_t)m0 * Q4_H, mb);
    }
}

// Persistent reusable scratch buffers
static std::vector<float> g_X_gathered;
static std::vector<float> g_H_act;
static std::vector<float> g_Y_exp_out;
static std::vector<float> g_Y_chunk_part;

// Helper: pack a 512x2048 matrix from (exp_u8, lo_u8) into Lut4 format and optionally compute row L2 norms
static void pack_mat_lut4_fast(
    const uint8_t* __restrict exp_mat,
    const uint8_t* __restrict lo_mat,
    uint8_t e0,
    const uint8_t* __restrict lut16,
    uint8_t* __restrict dst_data,
    uint32_t* __restrict esc_offsets,
    int esc_row_base,
    Lut4Escape* __restrict escapes,
    uint32_t& esc_cursor,
    uint32_t& overflow_flag,
    float* __restrict row_norms_out
) {
    const __m128i lut_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut16));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i e0_v = _mm_set1_epi8((char)e0);
    const __m256i mask_em = _mm256_set1_epi32(0x7FFF0000);

    for (int r = 0; r < Q4_I; ++r) {
        esc_offsets[esc_row_base + r] = esc_cursor;
        const uint8_t* erow = exp_mat + (size_t)r * Q4_H;
        const uint8_t* lrow = lo_mat  + (size_t)r * Q4_H;
        uint8_t* out_p = dst_data + (size_t)r * LUT4_ROW_BYTES;
        __m256 n_acc0 = _mm256_setzero_ps();
        __m256 n_acc1 = _mm256_setzero_ps();
        float esc_norm_sq = 0.0f;

        for (int b = 0; b < LUT4_ROW_BLOCKS; ++b) {
            const uint8_t* eb = erow + b * 16;
            const uint8_t* lb = lrow + b * 16;
            uint8_t* pb = out_p + b * 24;

            __m128i ev = _mm_loadu_si128(reinterpret_cast<const __m128i*>(eb));
            __m128i d  = _mm_sub_epi8(ev, e0_v);
            __m128i cv = _mm_min_epu8(d, mask_0f);
            __m128i hi = _mm_srli_si128(cv, 8);
            __m128i packed = _mm_or_si128(cv, _mm_slli_epi16(hi, 4));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(pb), packed);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(pb + 8), _mm_loadu_si128(reinterpret_cast<const __m128i*>(lb)));

            int esc_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(cv, mask_0f));
            if (esc_mask) {
                while (esc_mask) {
                    unsigned long k;
                    _BitScanForward(&k, (unsigned long)esc_mask);
                    esc_mask &= (esc_mask - 1);
                    pb[8 + k] = 0;
                    uint16_t rot = (uint16_t)(((uint16_t)eb[k] << 8) | lb[k]);
                    uint16_t orig = (uint16_t)((rot >> 1) | (rot << 15));
                    if (esc_cursor < LUT4_MAX_ESCAPES) {
                        escapes[esc_cursor++] = { (uint16_t)(b * 16 + k), orig };
                    } else {
                        overflow_flag = 1;
                    }
                    if (row_norms_out) {
                        float v = bf16_to_f32(orig);
                        esc_norm_sq += v * v;
                    }
                }
            }

            if (row_norms_out) {
                __m256 w0, w1;
                decode_lut4_16(pb, lut_v, mask_0f, mask_em, w0, w1);
                n_acc0 = _mm256_fmadd_ps(w0, w0, n_acc0);
                n_acc1 = _mm256_fmadd_ps(w1, w1, n_acc1);
            }
        }
        if (row_norms_out) {
            float ns = hsum256_ps(_mm256_add_ps(n_acc0, n_acc1)) + esc_norm_sq;
            row_norms_out[r] = std::sqrt(std::max(0.0f, ns));
        }
    }
    esc_offsets[esc_row_base + Q4_I] = esc_cursor;
}

static void pack_mat_lut4(
    const uint8_t* __restrict exp_mat,
    const uint8_t* __restrict lo_mat,
    const uint8_t* __restrict inv_lut,
    const uint8_t* __restrict lut16,
    uint8_t* __restrict dst_data,
    uint32_t* __restrict esc_offsets,
    int esc_row_base,
    Lut4Escape* __restrict escapes,
    uint32_t& esc_cursor,
    uint32_t& overflow_flag,
    float* __restrict row_norms_out
) {
    const __m128i lut_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut16));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i mask_em = _mm256_set1_epi32(0x7FFF0000);

    for (int r = 0; r < Q4_I; ++r) {
        esc_offsets[esc_row_base + r] = esc_cursor;
        const uint8_t* erow = exp_mat + (size_t)r * Q4_H;
        const uint8_t* lrow = lo_mat  + (size_t)r * Q4_H;
        uint8_t* out_p = dst_data + (size_t)r * LUT4_ROW_BYTES;
        __m256 n_acc0 = _mm256_setzero_ps();
        __m256 n_acc1 = _mm256_setzero_ps();
        float esc_norm_sq = 0.0f;

        for (int b = 0; b < LUT4_ROW_BLOCKS; ++b) {
            const uint8_t* eb = erow + b * 16;
            const uint8_t* lb = lrow + b * 16;
            uint8_t* pb = out_p + b * 24;

            uint8_t c0 = inv_lut[eb[0]],  c8  = inv_lut[eb[8]];
            uint8_t c1 = inv_lut[eb[1]],  c9  = inv_lut[eb[9]];
            uint8_t c2 = inv_lut[eb[2]],  c10 = inv_lut[eb[10]];
            uint8_t c3 = inv_lut[eb[3]],  c11 = inv_lut[eb[11]];
            uint8_t c4 = inv_lut[eb[4]],  c12 = inv_lut[eb[12]];
            uint8_t c5 = inv_lut[eb[5]],  c13 = inv_lut[eb[13]];
            uint8_t c6 = inv_lut[eb[6]],  c14 = inv_lut[eb[14]];
            uint8_t c7 = inv_lut[eb[7]],  c15 = inv_lut[eb[15]];

            pb[0] = (uint8_t)(c0 | (c8  << 4));
            pb[1] = (uint8_t)(c1 | (c9  << 4));
            pb[2] = (uint8_t)(c2 | (c10 << 4));
            pb[3] = (uint8_t)(c3 | (c11 << 4));
            pb[4] = (uint8_t)(c4 | (c12 << 4));
            pb[5] = (uint8_t)(c5 | (c13 << 4));
            pb[6] = (uint8_t)(c6 | (c14 << 4));
            pb[7] = (uint8_t)(c7 | (c15 << 4));

            // Fast vectorized copy of all 16 lo bytes
            _mm_storeu_si128(reinterpret_cast<__m128i*>(pb + 8), _mm_loadu_si128(reinterpret_cast<const __m128i*>(lb)));

            // Check if ANY of the 16 codes == 15 (false for 99.65% of blocks!)
            uint8_t c_arr[16] = {c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15};
            __m128i cv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_arr));
            int esc_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(cv, mask_0f));
            if (esc_mask) {
                while (esc_mask) {
                    unsigned long k;
                    _BitScanForward(&k, (unsigned long)esc_mask);
                    esc_mask &= (esc_mask - 1);
                    pb[8 + k] = 0;
                    uint16_t rot = (uint16_t)(((uint16_t)eb[k] << 8) | lb[k]);
                    uint16_t orig = (uint16_t)((rot >> 1) | (rot << 15));
                    if (esc_cursor < LUT4_MAX_ESCAPES) {
                        escapes[esc_cursor++] = { (uint16_t)(b * 16 + k), orig };
                    } else {
                        overflow_flag = 1;
                    }
                    if (row_norms_out) {
                        float v = bf16_to_f32(orig);
                        esc_norm_sq += v * v;
                    }
                }
            }

            if (row_norms_out) {
                __m256 w0, w1;
                decode_lut4_16(pb, lut_v, mask_0f, mask_em, w0, w1);
                n_acc0 = _mm256_fmadd_ps(w0, w0, n_acc0);
                n_acc1 = _mm256_fmadd_ps(w1, w1, n_acc1);
            }
        }
        if (row_norms_out) {
            float ns = hsum256_ps(_mm256_add_ps(n_acc0, n_acc1)) + esc_norm_sq;
            row_norms_out[r] = std::sqrt(std::max(0.0f, ns));
        }
    }
    esc_offsets[esc_row_base + Q4_I] = esc_cursor;
}

// Fast SSE2 8x8 block transpose of [2048, 512] -> [512, 2048] bytes (~0.18 ms!)
static void transpose_2048x512_u8(const uint8_t* __restrict src, uint8_t* __restrict dst) {
    for (int r0 = 0; r0 < Q4_H; r0 += 8) {
        for (int c0 = 0; c0 < Q4_I; c0 += 8) {
            __m128i r0v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 0) * Q4_I + c0));
            __m128i r1v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 1) * Q4_I + c0));
            __m128i r2v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 2) * Q4_I + c0));
            __m128i r3v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 3) * Q4_I + c0));
            __m128i r4v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 4) * Q4_I + c0));
            __m128i r5v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 5) * Q4_I + c0));
            __m128i r6v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 6) * Q4_I + c0));
            __m128i r7v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (size_t)(r0 + 7) * Q4_I + c0));

            __m128i a0 = _mm_unpacklo_epi8(r0v, r1v);
            __m128i a1 = _mm_unpacklo_epi8(r2v, r3v);
            __m128i a2 = _mm_unpacklo_epi8(r4v, r5v);
            __m128i a3 = _mm_unpacklo_epi8(r6v, r7v);

            __m128i b0 = _mm_unpacklo_epi16(a0, a1);
            __m128i b1 = _mm_unpackhi_epi16(a0, a1);
            __m128i b2 = _mm_unpacklo_epi16(a2, a3);
            __m128i b3 = _mm_unpackhi_epi16(a2, a3);

            __m128i c0v = _mm_unpacklo_epi32(b0, b2);
            __m128i c1v = _mm_unpackhi_epi32(b0, b2);
            __m128i c2v = _mm_unpacklo_epi32(b1, b3);
            __m128i c3v = _mm_unpackhi_epi32(b1, b3);

            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 0) * Q4_H + r0), c0v);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 1) * Q4_H + r0), _mm_srli_si128(c0v, 8));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 2) * Q4_H + r0), c1v);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 3) * Q4_H + r0), _mm_srli_si128(c1v, 8));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 4) * Q4_H + r0), c2v);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 5) * Q4_H + r0), _mm_srli_si128(c2v, 8));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 6) * Q4_H + r0), c3v);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (size_t)(c0 + 7) * Q4_H + r0), _mm_srli_si128(c3v, 8));
        }
    }
}

} // anonymous namespace

extern "C" {

EXPORT uint64_t lut4_expert_nbytes() {
    return (uint64_t)sizeof(Lut4Expert);
}

EXPORT int bf16_moe_get_max_threads() {
    return get_pool()->num_threads();
}

// ============================================================================
// Bit-Exact 4-Bit-LUT Pack & Unpack
// ============================================================================
EXPORT int lut4_pack_from_rot_opt(
    const uint8_t* exp_plane,
    const uint8_t* lo_plane,
    void* dst_lut4_blob,
    int compute_norms
) {
    constexpr size_t GU_ELEMS = (size_t)2 * Q4_I * Q4_H;
    constexpr size_t DN_ELEMS = (size_t)Q4_H * Q4_I;
    constexpr size_t TOTAL_ELEMS = GU_ELEMS + DN_ELEMS;

    uint32_t counts[256] = {};
    uint32_t total_samples = 0;
    for (size_t i = 0; i < TOTAL_ELEMS; i += 8) {
        counts[exp_plane[i]]++;
        total_samples++;
    }

    // Check best contiguous 15-exponent window [e0 .. e0+14] (matches general top-15 on Qwen4 with 30x faster AVX2 pack!)
    uint32_t win_sum = 0;
    for (int i = 0; i < 15; ++i) win_sum += counts[i];
    uint32_t best_win = win_sum;
    int best_e0 = 0;
    for (int e0 = 1; e0 <= 256 - 15; ++e0) {
        win_sum = win_sum - counts[e0 - 1] + counts[e0 + 14];
        if (win_sum > best_win) {
            best_win = win_sum;
            best_e0 = e0;
        }
    }
    bool use_fast_win = ((total_samples - best_win) * 8 <= 8192);

    Lut4Expert* out = reinterpret_cast<Lut4Expert*>(dst_lut4_blob);
    uint32_t esc_cursor = 0;
    uint32_t overflow = 0;

    thread_local std::vector<uint8_t> tl_dnT_exp(DN_ELEMS);
    thread_local std::vector<uint8_t> tl_dnT_lo(DN_ELEMS);
    transpose_2048x512_u8(exp_plane + GU_ELEMS, tl_dnT_exp.data());
    transpose_2048x512_u8(lo_plane + GU_ELEMS, tl_dnT_lo.data());

    if (use_fast_win) {
        for (int c = 0; c < 15; ++c) out->lut[c] = (uint8_t)(best_e0 + c);
        out->lut[15] = 0;
        out->overflow = 0;
        pack_mat_lut4_fast(exp_plane, lo_plane, (uint8_t)best_e0, out->lut, out->gate_data, out->esc_offsets, 0, out->escapes, esc_cursor, overflow, nullptr);
        pack_mat_lut4_fast(exp_plane + (size_t)Q4_I * Q4_H, lo_plane + (size_t)Q4_I * Q4_H, (uint8_t)best_e0, out->lut, out->up_data, out->esc_offsets, Q4_I, out->escapes, esc_cursor, overflow, nullptr);
        pack_mat_lut4_fast(
            tl_dnT_exp.data(), tl_dnT_lo.data(), (uint8_t)best_e0, out->lut,
            out->dnT_data, out->esc_offsets, 2 * Q4_I, out->escapes, esc_cursor, overflow,
            compute_norms ? out->down_norms : nullptr
        );
    } else {
        int order[256];
        for (int i = 0; i < 256; ++i) order[i] = i;
        std::partial_sort(order, order + 15, order + 256, [&](int a, int b) {
            return counts[a] > counts[b];
        });
        uint8_t inv_lut[256];
        std::memset(inv_lut, 15, 256);
        for (int c = 0; c < 15; ++c) {
            out->lut[c] = (uint8_t)order[c];
            inv_lut[order[c]] = (uint8_t)c;
        }
        out->lut[15] = 0;
        out->overflow = 0;
        pack_mat_lut4(exp_plane, lo_plane, inv_lut, out->lut, out->gate_data, out->esc_offsets, 0, out->escapes, esc_cursor, overflow, nullptr);
        pack_mat_lut4(exp_plane + (size_t)Q4_I * Q4_H, lo_plane + (size_t)Q4_I * Q4_H, inv_lut, out->lut, out->up_data, out->esc_offsets, Q4_I, out->escapes, esc_cursor, overflow, nullptr);
        pack_mat_lut4(
            tl_dnT_exp.data(), tl_dnT_lo.data(), inv_lut, out->lut,
            out->dnT_data, out->esc_offsets, 2 * Q4_I, out->escapes, esc_cursor, overflow,
            compute_norms ? out->down_norms : nullptr
        );
    }
    out->num_escapes = esc_cursor;
    out->overflow = overflow;
    return overflow ? -1 : (int)esc_cursor;
}

EXPORT int lut4_pack_from_rot(
    const uint8_t* exp_plane,
    const uint8_t* lo_plane,
    void* dst_lut4_blob
) {
    return lut4_pack_from_rot_opt(exp_plane, lo_plane, dst_lut4_blob, 1);
}

EXPORT void bf16_rot_split_avx2(
    const uint16_t* src,
    uint8_t* dst_exp,
    uint8_t* dst_lo,
    uint64_t n_elems,
    int num_threads
) {
    struct Ctx {
        const uint16_t* src;
        uint8_t* dst_exp;
        uint8_t* dst_lo;
        int64_t n_vec;
        int64_t chunk_vec;
    };
    int64_t n_vec = (int64_t)(n_elems / 16);
    int use_t = (num_threads == 1 || n_vec < 8192) ? 1 : (num_threads > 0 ? num_threads : get_pool()->num_threads());
    int tasks = (use_t == 1) ? 1 : use_t * 2;
    int64_t chunk_vec = (n_vec + tasks - 1) / tasks;
    Ctx ctx{ src, dst_exp, dst_lo, n_vec, chunk_vec };

    get_pool()->run(tasks, [](int task_id, int, void* vp) {
        auto* c = reinterpret_cast<Ctx*>(vp);
        int64_t i0 = (int64_t)task_id * c->chunk_vec;
        int64_t i1 = std::min(i0 + c->chunk_vec, c->n_vec);
        const __m256i mask_lo = _mm256_set1_epi16(0x00FF);
        for (int64_t i = i0; i < i1; ++i) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c->src + i * 16));
            __m256i rot = _mm256_or_si256(_mm256_slli_epi16(v, 1), _mm256_srli_epi16(v, 15));
            __m256i hi = _mm256_srli_epi16(rot, 8);
            __m256i lo = _mm256_and_si256(rot, mask_lo);
            __m256i hi_p = _mm256_packus_epi16(hi, hi);
            __m256i lo_p = _mm256_packus_epi16(lo, lo);
            __m128i hi_16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(hi_p), _mm256_extracti128_si256(hi_p, 1));
            __m128i lo_16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(lo_p), _mm256_extracti128_si256(lo_p, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c->dst_exp + i * 16), hi_16);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c->dst_lo + i * 16), lo_16);
        }
    }, &ctx, use_t);

    for (uint64_t i = (uint64_t)n_vec * 16; i < n_elems; ++i) {
        uint16_t u = src[i];
        uint16_t rot = (uint16_t)((u << 1) | (u >> 15));
        dst_exp[i] = (uint8_t)(rot >> 8);
        dst_lo[i]  = (uint8_t)(rot & 0xFF);
    }
}

EXPORT void bf16_rot_merge_avx2(
    const uint8_t* src_exp,
    const uint8_t* src_lo,
    uint16_t* dst,
    uint64_t n_elems,
    int num_threads
) {
    struct Ctx {
        const uint8_t* src_exp;
        const uint8_t* src_lo;
        uint16_t* dst;
        int64_t n_vec;
        int64_t chunk_vec;
    };
    int64_t n_vec = (int64_t)(n_elems / 16);
    int use_t = (num_threads == 1 || n_vec < 8192) ? 1 : (num_threads > 0 ? num_threads : get_pool()->num_threads());
    int tasks = (use_t == 1) ? 1 : use_t * 2;
    int64_t chunk_vec = (n_vec + tasks - 1) / tasks;
    Ctx ctx{ src_exp, src_lo, dst, n_vec, chunk_vec };

    get_pool()->run(tasks, [](int task_id, int, void* vp) {
        auto* c = reinterpret_cast<Ctx*>(vp);
        int64_t i0 = (int64_t)task_id * c->chunk_vec;
        int64_t i1 = std::min(i0 + c->chunk_vec, c->n_vec);
        for (int64_t i = i0; i < i1; ++i) {
            __m128i exp8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->src_exp + i * 16));
            __m128i lo8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->src_lo + i * 16));
            __m256i exp16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp8), 8);
            __m256i lo16  = _mm256_cvtepu8_epi16(lo8);
            __m256i rot = _mm256_or_si256(exp16, lo16);
            __m256i orig = _mm256_or_si256(_mm256_srli_epi16(rot, 1), _mm256_slli_epi16(rot, 15));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c->dst + i * 16), orig);
        }
    }, &ctx, use_t);

    for (uint64_t i = (uint64_t)n_vec * 16; i < n_elems; ++i) {
        uint16_t rot = (uint16_t)(((uint16_t)src_exp[i] << 8) | (uint16_t)src_lo[i]);
        dst[i] = (uint16_t)((rot >> 1) | (rot << 15));
    }
}

EXPORT int lut4_pack_from_bf16(
    const uint16_t* gu_bf16,    // [1024, 2048]
    const uint16_t* dn_bf16,    // [2048, 512]
    void* dst_lut4_blob
) {
    constexpr size_t GU_ELEMS = (size_t)2 * Q4_I * Q4_H;
    constexpr size_t DN_ELEMS = (size_t)Q4_H * Q4_I;
    constexpr size_t TOTAL_ELEMS = GU_ELEMS + DN_ELEMS;
    thread_local std::vector<uint8_t> tl_exp(TOTAL_ELEMS);
    thread_local std::vector<uint8_t> tl_lo(TOTAL_ELEMS);
    bf16_rot_split_avx2(gu_bf16, tl_exp.data(), tl_lo.data(), GU_ELEMS, 1);
    bf16_rot_split_avx2(dn_bf16, tl_exp.data() + GU_ELEMS, tl_lo.data() + GU_ELEMS, DN_ELEMS, 1);
    return lut4_pack_from_rot(tl_exp.data(), tl_lo.data(), dst_lut4_blob);
}

EXPORT void lut4_unpack_to_bf16(
    const void* src_lut4_blob,
    uint16_t* dst_gu_bf16,      // [1024, 2048]
    uint16_t* dst_dn_bf16       // [2048, 512]
) {
    const Lut4Expert* ex = reinterpret_cast<const Lut4Expert*>(src_lut4_blob);
    auto unpack_mat = [&](const uint8_t* mat, int esc_base, uint16_t* dst_rowmajor, bool transpose_out) {
        for (int r = 0; r < Q4_I; ++r) {
            const uint8_t* p = mat + (size_t)r * LUT4_ROW_BYTES;
            for (int b = 0; b < LUT4_ROW_BLOCKS; ++b, p += 24) {
                for (int k = 0; k < 8; ++k) {
                    uint8_t byte = p[k];
                    uint8_t e0 = ex->lut[byte & 0x0F];
                    uint8_t e1 = ex->lut[byte >> 4];
                    uint16_t rot0 = (uint16_t)(((uint16_t)e0 << 8) | p[8 + k]);
                    uint16_t rot1 = (uint16_t)(((uint16_t)e1 << 8) | p[16 + k]);
                    uint16_t u0 = (uint16_t)((rot0 >> 1) | (rot0 << 15));
                    uint16_t u1 = (uint16_t)((rot1 >> 1) | (rot1 << 15));
                    int c0 = b * 16 + k;
                    int c1 = b * 16 + k + 8;
                    if (!transpose_out) {
                        dst_rowmajor[(size_t)r * Q4_H + c0] = u0;
                        dst_rowmajor[(size_t)r * Q4_H + c1] = u1;
                    } else {
                        dst_rowmajor[(size_t)c0 * Q4_I + r] = u0;
                        dst_rowmajor[(size_t)c1 * Q4_I + r] = u1;
                    }
                }
            }
            for (uint32_t i = ex->esc_offsets[esc_base + r]; i < ex->esc_offsets[esc_base + r + 1]; ++i) {
                uint16_t col = ex->escapes[i].col;
                uint16_t orig = ex->escapes[i].orig_bf16;
                if (!transpose_out) {
                    dst_rowmajor[(size_t)r * Q4_H + col] = orig;
                } else {
                    dst_rowmajor[(size_t)col * Q4_I + r] = orig;
                }
            }
        }
    };
    unpack_mat(ex->gate_data, 0, dst_gu_bf16, false);
    unpack_mat(ex->up_data, Q4_I, dst_gu_bf16 + (size_t)Q4_I * Q4_H, false);
    unpack_mat(ex->dnT_data, 2 * Q4_I, dst_dn_bf16, true);
}

// Fast zero-transpose unpack for GPU L1 Hot-Star Cache:
//   dst_gu_bf16  : [1024, 2048] BF16 (gate[512, 2048] + up[512, 2048])
//   dst_dnT_bf16 : [512,  2048] BF16 (neuron-major down^T, direct cuBLAS NN!)
EXPORT void lut4_unpack_to_gpu_bf16(
    const void* src_lut4_blob,
    uint16_t* dst_gu_bf16,
    uint16_t* dst_dnT_bf16
) {
    const Lut4Expert* ex = reinterpret_cast<const Lut4Expert*>(src_lut4_blob);
    const __m128i lut_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ex->lut));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    auto unpack_mat_fast = [&](const uint8_t* mat, int esc_base, uint16_t* dst) {
        for (int r = 0; r < Q4_I; ++r) {
            const uint8_t* p = mat + (size_t)r * LUT4_ROW_BYTES;
            uint16_t* row_dst = dst + (size_t)r * Q4_H;
            for (int b = 0; b < LUT4_ROW_BLOCKS; ++b, p += 24) {
                __m128i nib = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
                __m128i n0 = _mm_and_si128(nib, mask_0f);
                __m128i n1 = _mm_and_si128(_mm_srli_epi16(nib, 4), mask_0f);
                __m128i e0 = _mm_shuffle_epi8(lut_v, n0);
                __m128i e1 = _mm_shuffle_epi8(lut_v, n1);
                __m128i lo0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8));
                __m128i lo1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 16));
                __m128i rot0 = _mm_unpacklo_epi8(lo0, e0);
                __m128i rot1 = _mm_unpacklo_epi8(lo1, e1);
                __m128i u0 = _mm_or_si128(_mm_srli_epi16(rot0, 1), _mm_slli_epi16(rot0, 15));
                __m128i u1 = _mm_or_si128(_mm_srli_epi16(rot1, 1), _mm_slli_epi16(rot1, 15));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(row_dst + b * 16), u0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(row_dst + b * 16 + 8), u1);
            }
            for (uint32_t i = ex->esc_offsets[esc_base + r]; i < ex->esc_offsets[esc_base + r + 1]; ++i) {
                row_dst[ex->escapes[i].col] = ex->escapes[i].orig_bf16;
            }
        }
    };
    unpack_mat_fast(ex->gate_data, 0, dst_gu_bf16);
    unpack_mat_fast(ex->up_data, Q4_I, dst_gu_bf16 + (size_t)Q4_I * Q4_H);
    unpack_mat_fast(ex->dnT_data, 2 * Q4_I, dst_dnT_bf16);
}

EXPORT void lut4_unpack_to_rot(
    const void* src_lut4_blob,
    uint8_t* dst_exp,            // 3,145,728 bytes
    uint8_t* dst_lo              // 3,145,728 bytes
) {
    const Lut4Expert* ex = reinterpret_cast<const Lut4Expert*>(src_lut4_blob);
    constexpr size_t GU_ELEMS = (size_t)2 * Q4_I * Q4_H;
    auto unpack_mat = [&](const uint8_t* mat, int esc_base, uint8_t* exp_out, uint8_t* lo_out, bool transpose_out) {
        for (int r = 0; r < Q4_I; ++r) {
            const uint8_t* p = mat + (size_t)r * LUT4_ROW_BYTES;
            for (int b = 0; b < LUT4_ROW_BLOCKS; ++b, p += 24) {
                for (int k = 0; k < 8; ++k) {
                    uint8_t byte = p[k];
                    uint8_t e0 = ex->lut[byte & 0x0F];
                    uint8_t e1 = ex->lut[byte >> 4];
                    int c0 = b * 16 + k;
                    int c1 = b * 16 + k + 8;
                    if (!transpose_out) {
                        size_t idx0 = (size_t)r * Q4_H + c0;
                        size_t idx1 = (size_t)r * Q4_H + c1;
                        exp_out[idx0] = e0; lo_out[idx0] = p[8 + k];
                        exp_out[idx1] = e1; lo_out[idx1] = p[16 + k];
                    } else {
                        size_t idx0 = (size_t)c0 * Q4_I + r;
                        size_t idx1 = (size_t)c1 * Q4_I + r;
                        exp_out[idx0] = e0; lo_out[idx0] = p[8 + k];
                        exp_out[idx1] = e1; lo_out[idx1] = p[16 + k];
                    }
                }
            }
            for (uint32_t i = ex->esc_offsets[esc_base + r]; i < ex->esc_offsets[esc_base + r + 1]; ++i) {
                uint16_t col = ex->escapes[i].col;
                uint16_t orig = ex->escapes[i].orig_bf16;
                uint16_t rot = (uint16_t)((orig << 1) | (orig >> 15));
                uint8_t e = (uint8_t)(rot >> 8);
                uint8_t l = (uint8_t)(rot & 0xFF);
                size_t idx = transpose_out ? ((size_t)col * Q4_I + r) : ((size_t)r * Q4_H + col);
                exp_out[idx] = e;
                lo_out[idx] = l;
            }
        }
    };
    unpack_mat(ex->gate_data, 0, dst_exp, dst_lo, false);
    unpack_mat(ex->up_data, Q4_I, dst_exp + (size_t)Q4_I * Q4_H, dst_lo + (size_t)Q4_I * Q4_H, false);
    unpack_mat(ex->dnT_data, 2 * Q4_I, dst_exp + GU_ELEMS, dst_lo + GU_ELEMS, true);
}

// ============================================================================
// Persistent-Pool Raw BF16 MoE Forward Batch (backward-compatible v1 API!)
// ============================================================================
EXPORT void bf16_moe_forward_batch(
    const float* X,
    float* Y,
    int N_tokens,
    int H,
    int I,
    int num_experts,
    const uint64_t* gate_up_ptrs,
    const uint64_t* down_ptrs,
    const int32_t* exp_offsets,
    const int32_t* tok_indices,
    const float* tok_weights,
    int num_threads
) {
    std::memset(Y, 0, (size_t)N_tokens * H * sizeof(float));
    if (num_experts <= 0 || N_tokens <= 0) return;

    PersistentPool* pool = get_pool();
    int max_t = (num_threads > 0) ? std::min(num_threads, pool->num_threads()) : pool->num_threads();

    int chunks = 1;
    if (num_experts < 2 * max_t) chunks = 4;
    else if (num_experts < 4 * max_t) chunks = 2;

    int i_chunk = I / chunks;
    int h_chunk = H / chunks;

    int total_assign = exp_offsets[num_experts];
    if (g_X_gathered.size() < (size_t)total_assign * H) g_X_gathered.resize((size_t)total_assign * H);
    if (g_H_act.size() < (size_t)total_assign * I)      g_H_act.resize((size_t)total_assign * I);
    if (g_Y_exp_out.size() < (size_t)total_assign * H)  g_Y_exp_out.resize((size_t)total_assign * H);

    for (int e = 0; e < num_experts; ++e) {
        int start = exp_offsets[e];
        int end = exp_offsets[e + 1];
        for (int idx = start; idx < end; ++idx) {
            std::memcpy(g_X_gathered.data() + (size_t)idx * H, X + (size_t)tok_indices[idx] * H, (size_t)H * sizeof(float));
        }
    }

    struct Ctx {
        int H, I, chunks, i_chunk, h_chunk;
        const uint64_t* gate_up_ptrs;
        const uint64_t* down_ptrs;
        const int32_t* exp_offsets;
        float* X_g;
        float* H_a;
        float* Y_e;
    } ctx { H, I, chunks, i_chunk, h_chunk, gate_up_ptrs, down_ptrs, exp_offsets,
            g_X_gathered.data(), g_H_act.data(), g_Y_exp_out.data() };

    int total_tasks = num_experts * chunks;

    // Phase 1: gate_up_proj + SwiGLU
    pool->run(total_tasks, [](int task, int, void* vp) {
        auto* c = reinterpret_cast<Ctx*>(vp);
        int e = task / c->chunks;
        int ch = task % c->chunks;
        int start = c->exp_offsets[e];
        int M = c->exp_offsets[e + 1] - start;
        if (M <= 0) return;

        int r0 = ch * c->i_chunk;
        int r1 = (ch == c->chunks - 1) ? c->I : (r0 + c->i_chunk);
        int len = r1 - r0;
        const float* Xe = c->X_g + (size_t)start * c->H;
        const uint16_t* W_gate = reinterpret_cast<const uint16_t*>(c->gate_up_ptrs[e]);
        const uint16_t* W_up   = W_gate + (size_t)c->I * c->H;

        thread_local std::vector<float> g_buf;
        thread_local std::vector<float> u_buf;
        size_t need = (size_t)M * len;
        if (g_buf.size() < need) g_buf.resize(need);
        if (u_buf.size() < need) u_buf.resize(need);

        bf16_gemm_rows(Xe, W_gate + (size_t)r0 * c->H, g_buf.data(), M, c->H, 0, len, len);
        bf16_gemm_rows(Xe, W_up   + (size_t)r0 * c->H, u_buf.data(), M, c->H, 0, len, len);

        for (int m = 0; m < M; ++m) {
            float* dst = c->H_a + (size_t)(start + m) * c->I + r0;
            const float* gp = g_buf.data() + (size_t)m * len;
            const float* up = u_buf.data() + (size_t)m * len;
            for (int j = 0; j < len; ++j) {
                dst[j] = safe_silu(gp[j]) * up[j];
            }
        }
    }, &ctx, max_t);

    // Phase 2: down_proj
    pool->run(total_tasks, [](int task, int, void* vp) {
        auto* c = reinterpret_cast<Ctx*>(vp);
        int e = task / c->chunks;
        int ch = task % c->chunks;
        int start = c->exp_offsets[e];
        int M = c->exp_offsets[e + 1] - start;
        if (M <= 0) return;

        int r0 = ch * c->h_chunk;
        int r1 = (ch == c->chunks - 1) ? c->H : (r0 + c->h_chunk);
        const float* He = c->H_a + (size_t)start * c->I;
        const uint16_t* W_dn = reinterpret_cast<const uint16_t*>(c->down_ptrs[e]);
        float* Ye = c->Y_e + (size_t)start * c->H;

        bf16_gemm_rows(He, W_dn, Ye, M, c->I, r0, r1, c->H);
    }, &ctx, max_t);

    // Weighted reduction into Y
    for (int idx = 0; idx < total_assign; ++idx) {
        int t = tok_indices[idx];
        float w = tok_weights[idx];
        float* y_dst = Y + (size_t)t * H;
        const float* y_src = g_Y_exp_out.data() + (size_t)idx * H;
        __m256 wv = _mm256_set1_ps(w);
        for (int k = 0; k < H; k += 8) {
            __m256 cur = _mm256_loadu_ps(y_dst + k);
            __m256 add = _mm256_loadu_ps(y_src + k);
            _mm256_storeu_ps(y_dst + k, _mm256_fmadd_ps(wv, add, cur));
        }
    }
}

// ============================================================================
// Bit-Exact 4-Bit-LUT Fused AVX2 MoE Forward Batch
// Supports BOTH exact 512-neuron mode (`neuron_top_m >= 512`) AND
// Goldmine 3 `up_proj`-guided sparse mode (`neuron_top_m < 512`, e.g. 192 / 256)!
// ============================================================================
EXPORT void lut4_moe_forward_batch(
    const float* X,
    float* Y,
    int N_tokens,
    int num_experts,
    const uint64_t* lut4_ptrs,
    const int32_t* exp_offsets,
    const int32_t* tok_indices,
    const float* tok_weights,
    int neuron_top_m,       // <= 0 or >= 512 -> 100% exact 512 neurons; else up_proj-guided top-m!
    int num_threads
) {
    std::memset(Y, 0, (size_t)N_tokens * Q4_H * sizeof(float));
    if (num_experts <= 0 || N_tokens <= 0) return;

    PersistentPool* pool = get_pool();
    int max_t = (num_threads > 0) ? std::min(num_threads, pool->num_threads()) : pool->num_threads();
    bool sparse = (neuron_top_m > 0 && neuron_top_m < Q4_I);
    int top_m = sparse ? neuron_top_m : Q4_I;

    int total_assign = exp_offsets[num_experts];
    if (g_X_gathered.size() < (size_t)total_assign * Q4_H) g_X_gathered.resize((size_t)total_assign * Q4_H);
    if (g_Y_exp_out.size() < (size_t)total_assign * Q4_H)  g_Y_exp_out.resize((size_t)total_assign * Q4_H);

    for (int e = 0; e < num_experts; ++e) {
        int start = exp_offsets[e];
        int end = exp_offsets[e + 1];
        for (int idx = start; idx < end; ++idx) {
            std::memcpy(g_X_gathered.data() + (size_t)idx * Q4_H, X + (size_t)tok_indices[idx] * Q4_H, (size_t)Q4_H * sizeof(float));
        }
    }

    // Fixed chunks=4 guarantees:
    //  1. 100% batch-size & expert-count invariant FP32 accumulation order (ch=0+1+2+3),
    //  2. Full 20-core P+E saturation & 4x smaller E-core straggler tail even when GPU L1
    //     offloads half the experts (leaving 8-16 CPU experts/layer)!
    int chunks = 4;

    if (!sparse) {
        // Exact 512-neuron fused single-phase per (expert, neuron_chunk):
        // Reads gate[r0..r1], up[r0..r1], and down_T[r0..r1] in ONE single parallel dispatch!
        // When chunks == 1, writes directly into g_Y_exp_out; when chunks > 1, writes into g_Y_chunk_part and reduces!
        if (chunks > 1) {
            size_t need = (size_t)total_assign * chunks * Q4_H;
            if (g_Y_chunk_part.size() < need) g_Y_chunk_part.resize(need);
        }

        struct ExactCtx {
            int chunks, i_chunk, total_assign;
            const uint64_t* lut4_ptrs;
            const int32_t* exp_offsets;
            float* X_g;
            float* Y_dst;
        } ctx { chunks, Q4_I / chunks, total_assign, lut4_ptrs, exp_offsets, g_X_gathered.data(),
                (chunks == 1) ? g_Y_exp_out.data() : g_Y_chunk_part.data() };

        pool->run(num_experts * chunks, [](int task, int, void* vp) {
            auto* c = reinterpret_cast<ExactCtx*>(vp);
            int e = task / c->chunks;
            int ch = task % c->chunks;
            int start = c->exp_offsets[e];
            int M = c->exp_offsets[e + 1] - start;
            if (M <= 0) return;

            int r0 = ch * c->i_chunk;
            int r1 = (ch == c->chunks - 1) ? Q4_I : (r0 + c->i_chunk);
            int len = r1 - r0;

            const Lut4Expert* ex = reinterpret_cast<const Lut4Expert*>(c->lut4_ptrs[e]);
            const __m128i lut_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ex->lut));
            const float* Xe = c->X_g + (size_t)start * Q4_H;

            float* Ye = (c->chunks == 1)
                ? (c->Y_dst + (size_t)start * Q4_H)
                : (c->Y_dst + ((size_t)ch * c->total_assign + start) * Q4_H);
            std::memset(Ye, 0, (size_t)M * Q4_H * sizeof(float));

            // Fused per-neuron or small-strip execution keeps gate/up results in L1 registers!
            float g_vals[64], u_vals[64], h_vals[64];
            std::vector<float> g_big, u_big, h_big;
            float* gp = (M <= 64) ? g_vals : (g_big.resize(M), g_big.data());
            float* up = (M <= 64) ? u_vals : (u_big.resize(M), u_big.data());
            float* hp = (M <= 64) ? h_vals : (h_big.resize(M), h_big.data());

            // Compute gate & up for this chunk, then AXPY down_T!
            thread_local std::vector<float> tl_g;
            thread_local std::vector<float> tl_u;
            size_t need = (size_t)M * len;
            if (tl_g.size() < need) tl_g.resize(need);
            if (tl_u.size() < need) tl_u.resize(need);

            lut4_gemm_range(Xe, ex->gate_data, lut_v, ex->escapes, ex->esc_offsets,          tl_g.data(), M, r0, r1, len);
            lut4_gemm_range(Xe, ex->up_data,   lut_v, ex->escapes, ex->esc_offsets + Q4_I,   tl_u.data(), M, r0, r1, len);

            const uint32_t* dn_esc = ex->esc_offsets + 2 * Q4_I;
            for (int j = r0; j < r1; ++j) {
                int jl = j - r0;
                for (int m = 0; m < M; ++m) {
                    float gv = tl_g[(size_t)m * len + jl];
                    float uv = tl_u[(size_t)m * len + jl];
                    hp[m] = safe_silu(gv) * uv;
                }
                lut4_axpy_row(
                    ex->dnT_data + (size_t)j * LUT4_ROW_BYTES,
                    lut_v, ex->escapes, dn_esc[j], dn_esc[j + 1],
                    hp, Ye, M
                );
            }
            (void)gp; (void)up;
        }, &ctx, max_t);

        if (chunks > 1) {
            for (int idx = 0; idx < total_assign; ++idx) {
                float* dst = g_Y_exp_out.data() + (size_t)idx * Q4_H;
                const float* p0 = g_Y_chunk_part.data() + (size_t)idx * Q4_H;
                std::memcpy(dst, p0, Q4_H * sizeof(float));
                for (int ch = 1; ch < chunks; ++ch) {
                    const float* pc = g_Y_chunk_part.data() + ((size_t)ch * total_assign + idx) * Q4_H;
                    for (int k = 0; k < Q4_H; k += 8) {
                        _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(pc + k)));
                    }
                }
            }
        }
    } else {
        // ====================================================================
        // Goldmine 3 `up_proj`-guided sparse mode (`neuron_top_m < 512`):
        // v4 2-Stream Sequential DDR5 Layout + Software Prefetching:
        //   1. Full sequential up_proj [M, 512]
        //   2. Per-expert top-m selection + ascending sort
        //   3A. Sequential gate_data stream -> SwiGLU into tl_h[top_m, M]
        //   3B. Sequential dnT_data stream -> AXPY into Ye[M, 2048]
        // Eliminates alternating gate/dnT stream thrashing & extra pool barrier!
        // ====================================================================
        std::vector<int> order(num_experts);
        for (int e = 0; e < num_experts; ++e) order[e] = e;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            int ma = exp_offsets[a + 1] - exp_offsets[a];
            int mb = exp_offsets[b + 1] - exp_offsets[b];
            return ma > mb;
        });

        struct SparseCtx {
            int top_m;
            const int* order;
            const uint64_t* lut4_ptrs;
            const int32_t* exp_offsets;
            float* X_g;
            float* Y_e;
        } ctx { top_m, order.data(), lut4_ptrs, exp_offsets, g_X_gathered.data(), g_Y_exp_out.data() };

        pool->run(num_experts, [](int task_idx, int, void* vp) {
            auto* c = reinterpret_cast<SparseCtx*>(vp);
            int e = c->order[task_idx];
            int start = c->exp_offsets[e];
            int M = c->exp_offsets[e + 1] - start;
            if (M <= 0) return;

            const Lut4Expert* ex = reinterpret_cast<const Lut4Expert*>(c->lut4_ptrs[e]);
            const __m128i lut_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ex->lut));
            const float* Xe = c->X_g + (size_t)start * Q4_H;
            float* Ye = c->Y_e + (size_t)start * Q4_H;
            std::memset(Ye, 0, (size_t)M * Q4_H * sizeof(float));

            // Step 1: Compute full up_proj [M, 512] (single sequential DDR5 stream!)
            thread_local std::vector<float> tl_u;
            if (tl_u.size() < (size_t)M * Q4_I) tl_u.resize((size_t)M * Q4_I);
            lut4_gemm_range(Xe, ex->up_data, lut_v, ex->escapes, ex->esc_offsets + Q4_I, tl_u.data(), M, 0, Q4_I, Q4_I);

            // Step 2: Expert-batch top-m selection + ascending sort for sequential prefetching
            float scores[Q4_I];
            int idxs[Q4_I];
            int top_m = c->top_m;
            if (M == 1) {
                const float* u0 = tl_u.data();
                for (int j = 0; j < Q4_I; ++j) {
                    scores[j] = std::fabs(u0[j]) * ex->down_norms[j];
                    idxs[j] = j;
                }
            } else {
                for (int j = 0; j < Q4_I; ++j) {
                    float mx = std::fabs(tl_u[j]);
                    for (int m = 1; m < M; ++m) {
                        float v = std::fabs(tl_u[(size_t)m * Q4_I + j]);
                        if (v > mx) mx = v;
                    }
                    scores[j] = mx * ex->down_norms[j];
                    idxs[j] = j;
                }
            }
            std::nth_element(idxs, idxs + top_m, idxs + Q4_I, [&](int a, int b) {
                return scores[a] > scores[b];
            });
            std::sort(idxs, idxs + top_m);

            // Step 3A: Stream ONLY gate_data[idxs[0..top_m-1]] sequentially -> compute SwiGLU h_buf[k, m]!
            thread_local std::vector<float> tl_h;
            if (tl_h.size() < (size_t)top_m * M) tl_h.resize((size_t)top_m * M);
            float g_vals[64];
            std::vector<float> g_big;
            float* gp = (M <= 64) ? g_vals : (g_big.resize(M), g_big.data());
            const uint32_t* g_esc = ex->esc_offsets;

            for (int k = 0; k < top_m; ++k) {
                int j = idxs[k];
                if (k + 1 < top_m) {
                    const char* pf = reinterpret_cast<const char*>(ex->gate_data + (size_t)idxs[k + 1] * LUT4_ROW_BYTES);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 512, _MM_HINT_T0);
                }
                lut4_dot_row(
                    Xe, ex->gate_data + (size_t)j * LUT4_ROW_BYTES,
                    lut_v, ex->escapes, g_esc[j], g_esc[j + 1], gp, M
                );
                float* hk = tl_h.data() + (size_t)k * M;
                for (int m = 0; m < M; ++m) {
                    hk[m] = safe_silu(gp[m]) * tl_u[(size_t)m * Q4_I + j];
                }
            }

            // Step 3B: Stream ONLY dnT_data[idxs[0..top_m-1]] sequentially -> AXPY into Ye!
            const uint32_t* dn_esc = ex->esc_offsets + 2 * Q4_I;
            for (int k = 0; k < top_m; ++k) {
                int j = idxs[k];
                if (k + 1 < top_m) {
                    const char* pf = reinterpret_cast<const char*>(ex->dnT_data + (size_t)idxs[k + 1] * LUT4_ROW_BYTES);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 512, _MM_HINT_T0);
                }
                lut4_axpy_row(
                    ex->dnT_data + (size_t)j * LUT4_ROW_BYTES,
                    lut_v, ex->escapes, dn_esc[j], dn_esc[j + 1],
                    tl_h.data() + (size_t)k * M, Ye, M
                );
            }
        }, &ctx, max_t);
    }

    // Weighted reduction into Y
    for (int idx = 0; idx < total_assign; ++idx) {
        int t = tok_indices[idx];
        float w = tok_weights[idx];
        float* y_dst = Y + (size_t)t * Q4_H;
        const float* y_src = g_Y_exp_out.data() + (size_t)idx * Q4_H;
        __m256 wv = _mm256_set1_ps(w);
        for (int k = 0; k < Q4_H; k += 8) {
            __m256 cur = _mm256_loadu_ps(y_dst + k);
            __m256 add = _mm256_loadu_ps(y_src + k);
            _mm256_storeu_ps(y_dst + k, _mm256_fmadd_ps(wv, add, cur));
        }
    }
}

// ============================================================================
// Persistent-Pool Raw BF16 Linear Projection (for lm_head / MTP 64K shortlist!)
// ============================================================================
EXPORT void bf16_linear_cpu(
    const float* X,
    const uint16_t* W,
    float* Y,
    int M,
    int K,
    int N_out,
    int num_threads
) {
    if (M <= 0 || N_out <= 0 || K <= 0) return;
    PersistentPool* pool = get_pool();
    int max_t = (num_threads > 0) ? std::min(num_threads, pool->num_threads()) : pool->num_threads();
    const int BLOCK = 512;
    int n_blocks = (N_out + BLOCK - 1) / BLOCK;

    struct Ctx {
        const float* X;
        const uint16_t* W;
        float* Y;
        int M, K, N_out, BLOCK;
    } ctx { X, W, Y, M, K, N_out, BLOCK };

    pool->run(n_blocks, [](int b, int, void* vp) {
        auto* c = reinterpret_cast<Ctx*>(vp);
        int r0 = b * c->BLOCK;
        int r1 = std::min(r0 + c->BLOCK, c->N_out);
        bf16_gemm_rows(c->X, c->W, c->Y, c->M, c->K, r0, r1, c->N_out);
    }, &ctx, max_t);
}

} // extern "C"
