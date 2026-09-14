/**
 * ggml-xdna.cpp — ggml backend for AMD XDNA2 NPU (RyzenAI-npu5)
 *
 * Architecture:
 *   - Handles GGML_OP_MUL_MAT by tiling and dispatching to the NPU via XRT.
 *   - All other ops fall back to the CPU backend automatically because
 *     supports_op() returns false for them.
 *   - Uses the mlir-aie xclbin dispatch model: a compiled xclbin encodes a
 *     fixed tile size (TILE_M × TILE_K × TILE_N); we tile larger matrices
 *     at the host level and call the kernel once per tile.
 *
 * Kernel contract (matches mlir-aie matrix_multiplication int8 build):
 *   The MLIR_AIE kernel is invoked as:
 *     kernel(opcode, bo_instr, instr_count, bo_a, bo_b, bo_c, bo_tmp, bo_trace)
 *   where:
 *     opcode     = 3 (standard DPU execute opcode)
 *     bo_instr   = instruction buffer loaded from _sequence.bin
 *     instr_count= number of 32-bit instruction words
 *     bo_a       = int8 input  [TILE_M × TILE_K]
 *     bo_b       = int8 input  [TILE_K × TILE_N]  (column-major / transposed)
 *     bo_c       = int8/int16/int32 output [TILE_M × TILE_N]
 *     bo_tmp     = scratch buffer (1 byte minimum)
 *     bo_trace   = trace buffer  (1 byte minimum, unused)
 *
 *   Matrix dimensions are baked into the xclbin at compile time.
 *   Use GGML_XDNA_TILE_M / _K / _N to tell the backend what tile size
 *   the xclbin was compiled for (defaults: 32 × 32 × 32).
 *
 * Environment variables:
 *   GGML_XDNA_XCLBIN_PATH   — path to compiled xclbin  (required to dispatch)
 *   GGML_XDNA_INSTR_PATH    — path to _sequence.bin    (required to dispatch)
 *   GGML_XDNA_TILE_M        — tile rows    (default 32, range 1–131072)
 *   GGML_XDNA_TILE_K        — tile inner   (default 32, range 1–131072)
 *   GGML_XDNA_TILE_N        — tile cols    (default 32, range 1–131072)
 *   GGML_XDNA_MIN_BATCH     — minimum M×N×K to offload (default 32768)
 *   GGML_XDNA_MIN_N         — minimum N (activation batch) to offload (default 2)
 *                             Set to 1 to include decode (N=1). Combine with
 *                             GGML_XDNA_MAX_N=1 for NPU-decode-only mode where
 *                             a faster backend (e.g. Vulkan) handles prefill.
 *   GGML_XDNA_MAX_N         — maximum N to offload (default 131072, i.e. no cap)
 *                             Set to 1 with MIN_N=1 to restrict NPU to decode only,
 *                             letting Vulkan handle large-batch prefill ops.
 *   GGML_XDNA_TRACE         — enable AIE trace capture (0/1/true/false, default: disabled)
 *   GGML_XDNA_TRACE_SIZE    — trace buffer size in bytes (4096–1048576, default: 8192)
 *                             Must match the trace BD config baked into the xclbin.
 *                             Mismatch produces corrupt / truncated trace output.
 *   GGML_XDNA_TRACE_DIR     — directory for trace output files (default: ./trace-output/)
 *   GGML_XDNA_TRACE_MAX_FILES — max trace files kept; oldest deleted on overflow (default: 100)
 *   GGML_XDNA_PROFILE       — enable lightweight host-side phase timing (default: disabled)
 *   GGML_XDNA_PROFILE_EVERY — print cumulative timing every N offloaded matmuls (default: 32)
 *   GGML_XDNA_WEIGHT_SLAB_MB — persistent parent BO slab size for staged weights (default: 512 MiB)
 *
 * Optional extra xclbin slots (e.g. different K dimensions or tile_n for decode):
 *   GGML_XDNA_XCLBIN_PATH_2..8 — path to xclbin        (all three required per slot)
 *   GGML_XDNA_INSTR_PATH_2..8  — path to _sequence.bin
 *   GGML_XDNA_TILE_K2..8       — K dimension (required)
 *   GGML_XDNA_TILE_M2..8       — tile rows   (default 32)
 *   GGML_XDNA_TILE_N2..8       — tile cols   (default 32)
 *
 *   Typical two-tier setup (prefill + decode):
 *     Slots 1–4:  tile_n=256 xclbins for prefill (large N)
 *     Slots 5–8:  tile_n=32  xclbins for decode  (small N, same K values)
 *   find_slot() picks the slot with the largest tile_n ≤ N, so the decode
 *   xclbins are selected automatically when N ≤ 32 (with MIN_N=1 set).
 *
 * Build the xclbin with:
 *   cd mlir-aie/programming_examples/basic/matrix_multiplication/single_core
 *   make dtype_in=i8 dtype_out=i32 AIE_TARGET=aie2p \
 *        M=32 K=32 N=32 m=32 k=32 n=32
 *   # produces: build/single_core_32x32x32_32x32x32.xclbin
 *   #           build/single_core_sequence.bin
 */

#include "ggml-xdna.h"
#include "ggml-impl.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_xclbin.h>

#include "ggml-xdna-quant.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <dirent.h>     // opendir, readdir
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <strings.h>    // strcasecmp (POSIX, not in <cstring>)
#include <sys/stat.h>   // stat, mkdir
#include <unistd.h>     // access, W_OK
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

// Trace buffer size constants (GGML_XDNA_TRACE_SIZE validation bounds)
#define XDNA_TRACE_BUF_SIZE_DEFAULT  8192
#define XDNA_TRACE_BUF_SIZE_MIN      4096
#define XDNA_TRACE_BUF_SIZE_MAX      1048576
#define XDNA_TRACE_MAX_FILES_DEFAULT 100

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

// File-scope env helper — validates range and warns on out-of-range values.
// Shared by the context constructor and try_init_context optional-slot parsing.
static int64_t xdna_env_int(const char * name, int64_t def, int64_t max_val) {
    const char * v = std::getenv(name);
    if (!v) { return def; }
    char * endptr = nullptr;
    errno = 0;
    const int64_t val = std::strtoll(v, &endptr, 10);
    if (errno != 0 || endptr == v || *endptr != '\0' || val <= 0 || val > max_val) {
        GGML_LOG_WARN("ggml_xdna: %s=%s is invalid or out of range (1–%lld), "
                      "using default %lld\n",
                      name, v, (long long)max_val, (long long)def);
        return def;
    }
    return val;
}

// Returns true for "1"/"true" (case-insensitive), false for "0"/"false"/unset.
// Warns on unrecognized values and returns the default.
static bool xdna_env_bool(const char * name, bool def) {
    const char * v = std::getenv(name);
    if (!v) { return def; }
    if (strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0) { return true; }
    if (strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0) { return false; }
    GGML_LOG_WARN("ggml_xdna: %s='%s' unrecognized (use 0/1/true/false), "
                  "using default %s\n", name, v, def ? "true" : "false");
    return def;
}

struct ggml_backend_xdna_context {
    xrt::device device;

    // Per-xclbin slot — up to MAX_SLOTS with different K or tile_n dimensions.
    // Slot 0 is the primary (GGML_XDNA_XCLBIN_PATH / GGML_XDNA_TILE_K).
    // Slots 1–7 are optional extras (_2 / _3 / ... / _8 env suffix).
    // Typical layout: slots 0–3 = prefill (tile_n=256), slots 4–7 = decode (tile_n=32).
    static constexpr int MAX_SLOTS = 8;
    struct XclbinSlot {
        std::unique_ptr<xrt::hw_context> hw_ctx;
        std::unique_ptr<xrt::kernel>     kernel;
        std::vector<uint32_t>            instr_data;
        xrt::bo                          bo_instr;
        xrt::bo                          bo_b, bo_c, bo_tmp, bo_trace;
        int8_t *                         mapped_b = nullptr;
        int32_t *                        mapped_c = nullptr;
        int64_t tile_m = 32;
        int64_t tile_k = 0;   // 0 = slot disabled
        int64_t tile_n = 32;
        bool    b_col_major = false; // kernel consumes B as column-major [K,N]
        bool    ready  = false;
        int64_t trace_buf_size = 4;  // bytes; enlarged when GGML_XDNA_TRACE=1

    };
    XclbinSlot slots[MAX_SLOTS];

    // True when slot 0 is ready (primary xclbin loaded).
    bool kernel_ready = false;

    // Minimum M*N*K to bother sending to the NPU.
    int64_t min_batch = 32768;

    // Minimum useful fraction of the selected fixed AIE MxN tile, in percent.
    // Avoids offloading shapes that spend most AIE cycles computing zero padding.
    int64_t min_tile_util_pct = 50;

    // Activation batch range to offload to NPU [min_n, max_n].
    // Set min_n=1, max_n=1 for NPU-decode-only mode (Vulkan handles prefill).
    int64_t min_n = 1;
    int64_t max_n = 131072;

    // Per-tile NPU kernel timeout in milliseconds.
    int64_t timeout_ms = 5000;

    // True for the process-lifetime singleton allocated in ggml_backend_xdna_reg().
    // Used by ggml_backend_xdna_free() to skip deletion of the singleton.
    bool is_probe_singleton = false;

    // Weight cache: quantise each weight tensor once; reuse on subsequent tokens.
    // Key = src0->data pointer (stable for model weights across forward passes).
    // Note: no size bound — grows monotonically with distinct weight pointers loaded.
    // For typical LLM inference this is bounded by the model's layer count.
    struct WeightEntry {
        std::vector<int8_t> quant;   // [M*K] int8
        std::vector<float>  scales;  // [M]   per-row scales
        int64_t cached_m = 0;        // M at quantisation time (for invalidation)
        int64_t cached_k = 0;        // K at quantisation time (for invalidation)

        // Pre-staged XRT BOs: one per (slot_idx, tile_row_index).
        // key   = ((uint64_t)slot_idx << 32) | (uint64_t)(m0 / tile_m)
        // value = host_only xrt::bo, memcpy'd and sync'd once at first use.
        // Destroyed automatically when this entry is erased (M/K dimension change).
        std::unordered_map<uint64_t, xrt::bo> tile_bos;
    };
    std::unordered_map<const void *, WeightEntry> weight_cache;

    // Persistent XRT weight slabs, one monotonic arena chain per xclbin slot.
    // XRT BO allocation on Strix is expensive (~30 ms), so many tensors share a
    // large parent BO and dispatch through cheap sub-buffer views. Regions are not
    // reclaimed until backend teardown; model weights are immutable in normal use.
    struct WeightSlab {
        std::unique_ptr<xrt::bo> bo;
        int8_t * mapped = nullptr;
        size_t capacity = 0;
        size_t used = 0;
    };
    std::vector<WeightSlab> weight_slabs[MAX_SLOTS];
    size_t weight_slab_bytes = 512ull * 1024 * 1024;

    // Scratch buffers (resized on demand, host-visible).
    std::vector<int8_t>  quant_b;   // quantised activation matrix [N*K]
    std::vector<float>   fp32_buf;  // temp F32 for dequant of src types
    std::vector<float>   scales_b;  // per-row quant scales for src1 (activations)

    // Tile scratch buffers (resized per-call in mul_mat, avoiding heap churn).
    std::vector<int8_t>  tile_a;
    std::vector<int8_t>  tile_b;
    std::vector<int32_t> tile_c;

    // Lightweight host-side profiler. All fields are cumulative and updated while
    // dispatch_mutex is held, so no atomics are required.
    struct ProfileStats {
        uint64_t calls = 0;
        uint64_t tiles = 0;
        uint64_t weight_cache_misses = 0;
        double total_ms = 0.0;
        double weight_prepare_ms = 0.0;
        double activation_copy_ms = 0.0;
        double activation_quant_ms = 0.0;
        double b_pack_ms = 0.0;
        double weight_stage_ms = 0.0;
        double weight_tile_pack_ms = 0.0;
        double weight_bo_alloc_ms = 0.0;
        double weight_bo_memcpy_ms = 0.0;
        double weight_bo_sync_ms = 0.0;
        double b_memcpy_ms = 0.0;
        double b_sync_ms = 0.0;
        double activation_pack_ms = 0.0;
        double kernel_submit_ms = 0.0;
        double kernel_wait_ms = 0.0;
        double c_sync_ms = 0.0;
        double c_memcpy_ms = 0.0;
        double scatter_ms = 0.0;
    } profile;
    bool    profile_enabled = false;
    int64_t profile_every   = 32;

    // Graph-level trace for discovering fusion/reuse opportunities. Disabled by
    // default; when enabled, only the first graph_trace_calls graph_compute calls
    // are printed so long benchmarks do not produce unbounded logs.
    bool     graph_trace       = false;
    int64_t  graph_trace_calls = 1;
    uint64_t graph_calls       = 0;

    // AIE trace capture (GGML_XDNA_TRACE*)
    bool        trace_enabled   = false;
    std::string trace_dir;
    int64_t     trace_max_files = XDNA_TRACE_MAX_FILES_DEFAULT;

    // Serialises concurrent mul_mat calls across all ggml_backend_t handles that
    // share this singleton context. The NPU dispatches one kernel at a time anyway;
    // this mutex prevents the scratch-buffer data race when the ggml scheduler
    // issues concurrent graph_compute calls on multiple handles.
    std::mutex dispatch_mutex;

    explicit ggml_backend_xdna_context() {
        // Slot 0 tile dims read here; extras are read during try_init_context.
        slots[0].tile_m = xdna_env_int("GGML_XDNA_TILE_M", 32, 131072);
        slots[0].tile_k = xdna_env_int("GGML_XDNA_TILE_K", 32, 131072);
        slots[0].tile_n = xdna_env_int("GGML_XDNA_TILE_N", 32, 131072);
        slots[0].b_col_major = xdna_env_bool("GGML_XDNA_B_COL_MAJ", false);
        min_batch       = xdna_env_int("GGML_XDNA_MIN_BATCH", 32768, INT64_MAX);
        min_tile_util_pct = xdna_env_int("GGML_XDNA_MIN_TILE_UTIL_PCT", 50, 100);
        min_n           = xdna_env_int("GGML_XDNA_MIN_N",     2,     131072);
        max_n           = xdna_env_int("GGML_XDNA_MAX_N",     131072, INT64_MAX);
        timeout_ms      = xdna_env_int("GGML_XDNA_TIMEOUT_MS", 5000, INT64_MAX);
        profile_enabled = xdna_env_bool("GGML_XDNA_PROFILE", false);
        profile_every   = xdna_env_int("GGML_XDNA_PROFILE_EVERY", 32, INT64_MAX);
        graph_trace       = xdna_env_bool("GGML_XDNA_GRAPH_TRACE", false);
        graph_trace_calls = xdna_env_int("GGML_XDNA_GRAPH_TRACE_CALLS", 1, 1000000);
        weight_slab_bytes = (size_t) xdna_env_int("GGML_XDNA_WEIGHT_SLAB_MB", 512, 8192) * 1024ull * 1024ull;
    }

    // Returns the index of the best slot for (K, N), or -1 if none match K.
    //
    // Selection rule: among all ready slots with matching tile_k, prefer the one
    // whose tile_n is the largest value ≤ N (best fit without waste).  If every
    // matching slot has tile_n > N (decode case where N=1 < tile_n=32), fall back
    // to the slot with the smallest tile_n (minimises zero-padding waste).
    int find_slot(int64_t K, int64_t N) const {
        int best_idx        = -1;
        int64_t best_tile_n = -1;   // largest tile_n ≤ N seen so far
        int fallback_idx    = -1;
        int64_t fallback_tn = INT64_MAX; // smallest tile_n > N seen so far

        for (int i = 0; i < MAX_SLOTS; i++) {
            if (!slots[i].ready || slots[i].tile_k != K) { continue; }
            const int64_t tn = slots[i].tile_n;
            if (tn <= N) {
                if (tn > best_tile_n) { best_tile_n = tn; best_idx = i; }
            } else {
                if (tn < fallback_tn) { fallback_tn = tn; fallback_idx = i; }
            }
        }
        return (best_idx >= 0) ? best_idx : fallback_idx;
    }
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static std::vector<uint32_t> load_instr_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw std::runtime_error("cannot open instruction file: " + path);
    }
    const auto size = f.tellg();
    if (size < 0) {
        throw std::runtime_error("instruction file: seek failed: " + path);
    }
    if (size > 4 * 1024 * 1024) {
        throw std::runtime_error("instruction file exceeds 4 MB limit: " + path);
    }
    if (size % 4 != 0) {
        throw std::runtime_error("instruction file size not a multiple of 4: " + path);
    }
    f.seekg(0);
    std::vector<uint32_t> data(size / 4);
    f.read(reinterpret_cast<char *>(data.data()), size);
    return data;
}

// ---------------------------------------------------------------------------
// Tile dispatch
// ---------------------------------------------------------------------------

// Dispatch one TILE_M × TILE_K × TILE_N matmul tile using pre-allocated BOs.
// a_tile: int8 [tile_m × tile_k] (row-major)
// b_tile: int8 [tile_k × tile_n] (row-major, transposed inside kernel)
// c_tile: int32 [tile_m × tile_n] output
// slot_idx: which xclbin slot to use (from ctx->find_slot(K)).
// Returns true on success, false on NPU timeout or hardware fault.
// Callers must propagate failure up to graph_compute as GGML_STATUS_FAILED.
static bool dispatch_tile(ggml_backend_xdna_context * ctx,
                          xrt::bo      & bo_a_staged,
                          const int8_t * b_tile,
                          int32_t      * c_tile,
                          int           slot_idx,
                          bool          upload_b) {
    auto & s          = ctx->slots[slot_idx];
    auto & kern       = *s.kernel;
    auto & instr      = s.bo_instr;
    auto & bo_b       = s.bo_b;
    auto & bo_c       = s.bo_c;
    auto & bo_tmp     = s.bo_tmp;
    auto & bo_trace   = s.bo_trace;
    auto & instr_data = s.instr_data;

    const int64_t tm = s.tile_m;   // still needed for bo_c memcpy in function tail
    const int64_t tk = s.tile_k;
    const int64_t tn = s.tile_n;

    using xdna_clock = std::chrono::steady_clock;
    auto phase_t0 = xdna_clock::now();
    // B is constant across all output-M tiles for a given activation N tile.
    // Upload it once before the first M tile, then reuse the slot BO. A null
    // b_tile means the caller already packed directly into the mapped BO.
    if (upload_b && b_tile) {
        std::memcpy(s.mapped_b, b_tile, (size_t)tk * tn * sizeof(int8_t));
    }
    auto phase_t1 = xdna_clock::now();
    if (upload_b) {
        bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    auto phase_t2 = xdna_clock::now();

    constexpr unsigned int opcode = 3;
    auto submit_t0 = xdna_clock::now();
    auto run = kern(opcode, instr,
                    static_cast<uint32_t>(instr_data.size()), // safe: load_instr_file enforces 4 MB / 4 = 1M word limit
                    bo_a_staged, bo_b, bo_c, bo_tmp, bo_trace);
    auto submit_t1 = xdna_clock::now();
    // env_int enforces val > 0, so timeout_ms is always >= 1 after construction.
    const ert_cmd_state run_state = run.wait(std::chrono::milliseconds(ctx->timeout_ms));
    auto phase_t3 = xdna_clock::now();
    if (ctx->profile_enabled) {
        ctx->profile.tiles++;
        ctx->profile.b_memcpy_ms += std::chrono::duration<double, std::milli>(phase_t1 - phase_t0).count();
        ctx->profile.b_sync_ms += std::chrono::duration<double, std::milli>(phase_t2 - phase_t1).count();
        ctx->profile.kernel_submit_ms += std::chrono::duration<double, std::milli>(submit_t1 - submit_t0).count();
        ctx->profile.kernel_wait_ms += std::chrono::duration<double, std::milli>(phase_t3 - submit_t1).count();
    }
    if (run_state != ERT_CMD_STATE_COMPLETED) {
        GGML_LOG_ERROR("ggml_xdna: NPU kernel dispatch failed (state=%d) — "
                       "disabling NPU and returning GGML_STATUS_FAILED\n",
                       static_cast<int>(run_state));
        // Prevent further dispatches on a potentially wedged NPU — subsequent
        // ops will fall back to CPU via supports_op() returning false.
        ctx->kernel_ready = false;
        return false;
    }

    auto phase_t4 = xdna_clock::now();
    bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    auto phase_t5 = xdna_clock::now();
    // kernel always fully overwrites bo_c (never accumulates); safe to read directly.
    if (c_tile) {
        std::memcpy(c_tile, s.mapped_c, (size_t)tm * tn * sizeof(int32_t));
    }
    auto phase_t6 = xdna_clock::now();
    if (ctx->profile_enabled) {
        ctx->profile.c_sync_ms += std::chrono::duration<double, std::milli>(phase_t5 - phase_t4).count();
        ctx->profile.c_memcpy_ms += std::chrono::duration<double, std::milli>(phase_t6 - phase_t5).count();
    }

    if (ctx->trace_enabled) {
        s.bo_trace.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const auto * trace_data = s.bo_trace.map<const uint8_t *>();

        auto now = std::chrono::system_clock::now();
        const auto time_t_val = std::chrono::system_clock::to_time_t(now);
        char ts[64];
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H-%M-%S", std::localtime(&time_t_val));

        char fname[512];
        snprintf(fname, sizeof(fname), "%s/%s-slot%d.bin",
                 ctx->trace_dir.c_str(), ts, slot_idx);

        FILE * f = fopen(fname, "wb");
        if (f) {
            fwrite(trace_data, 1, (size_t)s.trace_buf_size, f);
            fclose(f);
        } else {
            GGML_LOG_WARN("ggml_xdna: failed to write trace file '%s': %s\n",
                          fname, strerror(errno));
        }

        // Enforce max-files cap — delete oldest (name sort = chronological for ISO timestamps)
        DIR * dir = opendir(ctx->trace_dir.c_str());
        if (dir) {
            std::vector<std::string> files;
            struct dirent * ent;
            while ((ent = readdir(dir)) != nullptr) {
                if (strstr(ent->d_name, ".bin") && strstr(ent->d_name, "-slot")) {
                    files.push_back(ent->d_name);
                }
            }
            closedir(dir);
            if ((int64_t)files.size() > ctx->trace_max_files) {
                std::sort(files.begin(), files.end());
                const int64_t to_delete = (int64_t)files.size() - ctx->trace_max_files;
                for (int64_t i = 0; i < to_delete; i++) {
                    std::remove((ctx->trace_dir + "/" + files[i]).c_str());
                }
            }
        }
    }

    return true;
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void quant_f32_to_int8_avx512(const float * src, int8_t * dst,
                                     int64_t rows, int64_t cols, float * scales) {
    constexpr float kQuantZeroThreshold = 1e-8f;
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i inf_bits = _mm512_set1_epi32(0x7f800000);

#pragma omp parallel for schedule(static) if(rows >= 8 && cols >= 1024)
    for (int64_t r = 0; r < rows; ++r) {
        const float * row_src = src + r * cols;
        int8_t * row_dst = dst + r * cols;
        __m512 vmax = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= cols; i += 16) {
            const __m512 v = _mm512_loadu_ps(row_src + i);
            const __m512i absi = _mm512_and_epi32(_mm512_castps_si512(v), abs_mask);
            const __mmask16 finite = _mm512_cmp_epu32_mask(absi, inf_bits, _MM_CMPINT_LT);
            const __m512 av = _mm512_maskz_mov_ps(finite, _mm512_castsi512_ps(absi));
            vmax = _mm512_max_ps(vmax, av);
        }
        float max_abs = _mm512_reduce_max_ps(vmax);
        for (; i < cols; ++i) {
            const float v = row_src[i];
            if (std::isfinite(v)) { max_abs = std::max(max_abs, std::fabs(v)); }
        }
        if (max_abs < kQuantZeroThreshold) {
            std::memset(row_dst, 0, (size_t) cols);
            scales[r] = 0.0f;
            continue;
        }
        const float scale = max_abs / 127.0f;
        const float inv_scale = 127.0f / max_abs;
        scales[r] = scale;
        const __m512 vmul = _mm512_set1_ps(inv_scale);
        i = 0;
        for (; i + 16 <= cols; i += 16) {
            __m512 v = _mm512_loadu_ps(row_src + i);
            const __m512i absi = _mm512_and_epi32(_mm512_castps_si512(v), abs_mask);
            const __mmask16 finite = _mm512_cmp_epu32_mask(absi, inf_bits, _MM_CMPINT_LT);
            v = _mm512_maskz_mov_ps(finite, v);
            const __m512 qf = _mm512_mul_ps(v, vmul);
            const __m512i qi = _mm512_cvtps_epi32(qf);
            const __m128i q8 = _mm512_cvtsepi32_epi8(qi);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(row_dst + i), q8);
        }
        for (; i < cols; ++i) {
            const float raw = row_src[i];
            const float v = std::isfinite(raw) ? raw : 0.0f;
            const int32_t q = (int32_t) std::round(v * inv_scale);
            row_dst[i] = (int8_t) std::clamp(q, -127, 127);
        }
    }
}
#endif

static void quant_f32_to_int8_xdna(const float * src, int8_t * dst,
                                    int64_t rows, int64_t cols, float * scales) {
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq")) {
        quant_f32_to_int8_avx512(src, dst, rows, cols, scales);
        return;
    }
#endif
    quant_f32_to_int8(src, dst, rows, cols, scales);
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx512f,avx512dq")))
static void scatter_dequant_avx512(const int32_t * c, int64_t tn,
                                   float * out_col, const float * sa,
                                   float sb, int64_t valid_m) {
    const __m512 vsb = _mm512_set1_ps(sb);
    const __m512i lanes = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i stride = _mm512_set1_epi32((int) tn);
    const __m512i offsets = _mm512_mullo_epi32(lanes, stride);
    int64_t mi = 0;
    for (; mi + 16 <= valid_m; mi += 16) {
        const __m512i ci = _mm512_i32gather_epi32(offsets, c + mi * tn, 4);
        const __m512 cf = _mm512_cvtepi32_ps(ci);
        const __m512 va = _mm512_loadu_ps(sa + mi);
        const __m512 y = _mm512_mul_ps(_mm512_mul_ps(cf, va), vsb);
        _mm512_storeu_ps(out_col + mi, y);
    }
    for (; mi < valid_m; ++mi) {
        out_col[mi] = (float)c[mi * tn] * sa[mi] * sb;
    }
}
#endif

static void scatter_dequant_xdna(const int32_t * c, int64_t tn,
                                 float * out_col, const float * sa,
                                 float sb, int64_t valid_m) {
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) {
        scatter_dequant_avx512(c, tn, out_col, sa, sb, valid_m);
        return;
    }
#endif
    for (int64_t mi = 0; mi < valid_m; ++mi) {
        out_col[mi] = (float)c[mi * tn] * sa[mi] * sb;
    }
}

// Quantise an F32 activation tile and transpose it directly into the mapped
// XRT B buffer. This removes the full fp32 copy, full int8 intermediate, and
// separate transpose pass from the steady-state path.
static void quant_pack_f32_activation_tile(const struct ggml_tensor * src,
                                           int64_t n0, int64_t valid_n,
                                           int64_t K, int64_t tn,
                                           int8_t * dst, float * scales) {
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst != nullptr);
    constexpr float kQuantZeroThreshold = 1e-8f;

    if (valid_n < tn) {
        std::memset(dst, 0, (size_t) K * tn * sizeof(int8_t));
    }

    // Pass 1: one symmetric scale per activation row.
#pragma omp parallel for schedule(static) if(valid_n >= 8 && K >= 1024)
    for (int64_t ni = 0; ni < valid_n; ++ni) {
        const int64_t global_n = n0 + ni;
        const float * row = reinterpret_cast<const float *>(
            static_cast<const uint8_t *>(src->data) + global_n * src->nb[1]);
        float max_abs = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            const float v = row[k];
            if (std::isfinite(v)) {
                max_abs = std::max(max_abs, std::fabs(v));
            }
        }
        scales[global_n] = max_abs < kQuantZeroThreshold ? 0.0f : max_abs / 127.0f;
    }

    // Pass 2: quantise cache-sized source blocks, then transpose each block from
    // L1 into the AIE [K, tn] B layout. 32x128 int8 = 4 KiB per worker.
    constexpr int64_t kKBlock = 128;
    constexpr int64_t kNBlock = 32;
    const int64_t n_k_blocks = (K + kKBlock - 1) / kKBlock;
    const int64_t n_n_blocks = (valid_n + kNBlock - 1) / kNBlock;
    const int64_t n_blocks = n_k_blocks * n_n_blocks;

#pragma omp parallel for schedule(static) if(valid_n * K >= (1 << 18))
    for (int64_t bi = 0; bi < n_blocks; ++bi) {
        const int64_t kb = bi / n_n_blocks;
        const int64_t nb = bi - kb * n_n_blocks;
        const int64_t k0 = kb * kKBlock;
        const int64_t nb0 = nb * kNBlock;
        const int64_t k_len = std::min<int64_t>(kKBlock, K - k0);
        const int64_t n_len = std::min<int64_t>(kNBlock, valid_n - nb0);
        alignas(64) int8_t tmp[kNBlock * kKBlock];

        for (int64_t ni = 0; ni < n_len; ++ni) {
            const int64_t global_n = n0 + nb0 + ni;
            const float * row = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(src->data) + global_n * src->nb[1]);
            const float scale = scales[global_n];
            const float inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
            int8_t * qrow = tmp + ni * kKBlock;
            for (int64_t kk = 0; kk < k_len; ++kk) {
                const float raw = row[k0 + kk];
                const float v = std::isfinite(raw) ? raw : 0.0f;
                const int32_t q = scale > 0.0f
                    ? static_cast<int32_t>(std::round(v * inv_scale)) : 0;
                qrow[kk] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }

        for (int64_t kk = 0; kk < k_len; ++kk) {
            int8_t * out = dst + (k0 + kk) * tn + nb0;
            for (int64_t ni = 0; ni < n_len; ++ni) {
                out[ni] = tmp[ni * kKBlock + kk];
            }
        }
    }
}

// Direct Q2_0 -> symmetric per-row int8 conversion.  This is mathematically
// equivalent to dequantize_row_q2_0() followed by quant_f32_to_int8(), but
// avoids materialising and rereading an M*K float matrix.  Each Q2_0 code is
// one of {-1, 0, +1, +2} times the block fp16 scale, so only four int8 values
// need to be computed per 128-element block.
static void quant_q2_0_to_int8_direct(const void * src, size_t row_stride,
                                      int8_t * dst, int64_t rows, int64_t cols,
                                      float * scales) {
    GGML_ASSERT(cols % QK2_0 == 0);
    constexpr float kQuantZeroThreshold = 1e-8f;
    const int64_t blocks_per_row = cols / QK2_0;

#pragma omp parallel for schedule(static) if(rows >= 8 && cols >= 1024)
    for (int64_t r = 0; r < rows; ++r) {
        const auto * blocks = reinterpret_cast<const block_q2_0 *>(
            static_cast<const uint8_t *>(src) + r * row_stride);
        int8_t * out = dst + r * cols;

        float max_abs = 0.0f;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const float d = GGML_FP16_TO_FP32(blocks[b].d);
            if (!std::isfinite(d)) {
                continue;
            }

            // 0x55 is four packed q=1 codes, i.e. four exact zeros.
            // A q=3 pair has both bits set; the mask detects any such pair.
            int max_coeff = 0;
            for (uint8_t packed : blocks[b].qs) {
                if ((packed & (packed >> 1) & 0x55u) != 0) {
                    max_coeff = 2;
                    break;
                }
                if (packed != 0x55u) {
                    max_coeff = 1;
                }
            }
            max_abs = std::max(max_abs, std::fabs(d) * (float) max_coeff);
        }

        if (max_abs < kQuantZeroThreshold) {
            std::fill(out, out + cols, int8_t(0));
            scales[r] = 0.0f;
            continue;
        }

        const float scale = max_abs / 127.0f;
        const float inv_scale = 127.0f / max_abs;
        scales[r] = scale;

        int64_t o = 0;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const float d = GGML_FP16_TO_FP32(blocks[b].d);
            int8_t lut[4] = {0, 0, 0, 0};
            if (std::isfinite(d)) {
                for (int q = 0; q < 4; ++q) {
                    const float v = (float)(q - 1) * d;
                    const int32_t qi = (int32_t) std::round(v * inv_scale);
                    lut[q] = (int8_t) std::clamp(qi, -127, 127);
                }
            }
            for (uint8_t packed : blocks[b].qs) {
                out[o++] = lut[(packed      ) & 0x3u];
                out[o++] = lut[(packed >> 2) & 0x3u];
                out[o++] = lut[(packed >> 4) & 0x3u];
                out[o++] = lut[(packed >> 6) & 0x3u];
            }
        }
        GGML_ASSERT(o == cols);
    }
}

// ---------------------------------------------------------------------------
// Core matmul — tiled
// ---------------------------------------------------------------------------

// Returns false if any tile dispatch fails (NPU timeout/fault); caller returns GGML_STATUS_FAILED.
static bool ggml_backend_xdna_mul_mat(ggml_backend_xdna_context * ctx,
                                      struct ggml_tensor          * dst) {
    // Singleton context: serialise concurrent mul_mat calls across all handles
    // backed by this context (data race on scratch vectors).
    std::unique_lock<std::mutex> lk(ctx->dispatch_mutex);
    using xdna_clock = std::chrono::steady_clock;
    const auto call_t0 = xdna_clock::now();

    GGML_ASSERT(ctx->kernel_ready && "mul_mat called without a loaded kernel");
    const struct ggml_tensor * src0 = dst->src[0]; // weights     [K, M]
    const struct ggml_tensor * src1 = dst->src[1]; // activations [K, N]

    GGML_TENSOR_BINARY_OP_LOCALS

    // ggml GEMM: dst[M, N] = src1[N, K] * src0[M, K]^T
    const int64_t M = ne01; // weight rows
    const int64_t K = ne10; // inner dimension
    const int64_t N = ne11; // activation batch

    const int slot_idx = ctx->find_slot(K, N);
    if (slot_idx < 0) {
        GGML_LOG_ERROR("ggml_xdna: mul_mat called for K=%lld N=%lld with no matching slot — "
                       "supports_op should have prevented this\n", (long long)K, (long long)N);
        return false;
    }
    const auto & sl = ctx->slots[slot_idx];
    const int64_t tm = sl.tile_m;
    const int64_t tk = sl.tile_k;
    const int64_t tn = sl.tile_n;

    // --- Weight cache: quantise src0 once per unique tensor, reuse on every token ---
    // Double quantisation is intentional: AIE kernels accept only int8, so Q4_K_M (or
    // any ggml format) must be dequantised to F32 then re-quantised to symmetric int8
    // with per-row scales.  This is the standard approach for NPU backends without
    // native int4 kernel support.  Quality impact is measurable but acceptable.
    //
    // Cache key: src0->data pointer identity (stable for mmap'd model weights).
    // Assumption: pointer content does not change at the same (M, K) dimensions.
    // This would fail for in-place LoRA or model hot-reload at the same address.
    // Invalidate stale entry if the same pointer is reused for different dimensions.
    const auto weight_t0 = xdna_clock::now();
    {
        auto stale = ctx->weight_cache.find(src0->data);
        if (stale != ctx->weight_cache.end() &&
            (stale->second.cached_m != M || stale->second.cached_k != K)) {
            ctx->weight_cache.erase(stale);
        }
    }
    auto & entry = ctx->weight_cache[src0->data]; // inserts default-constructed entry on miss
    const bool direct_q2 = src0->type == GGML_TYPE_Q2_0;
    // scales is the prepared marker. Q2_0 deliberately does not keep a duplicate
    // expanded int8 copy: it is converted straight into the mapped XRT slab below.
    if (entry.scales.empty()) {
        if (ctx->profile_enabled) {
            ctx->profile.weight_cache_misses++;
            std::fprintf(stderr, "ggml_xdna profile: weight miss name=%s M=%lld K=%lld slot=%d type=%s\n",
                         src0->name, (long long) M, (long long) K, slot_idx, ggml_type_name(src0->type));
        }
        entry.scales.resize(M);
        entry.cached_m = M;
        entry.cached_k = K;

        if (!direct_q2) {
            entry.quant.resize(M * K);
            ctx->fp32_buf.resize(M * K);
            if (src0->type == GGML_TYPE_F32) {
                for (int64_t m = 0; m < M; m++) {
                    std::memcpy(ctx->fp32_buf.data() + m * K,
                                (const char *) src0->data + m * nb01,
                                K * sizeof(float));
                }
            } else {
                const auto * tt = ggml_get_type_traits(src0->type);
                for (int64_t m = 0; m < M; m++) {
                    tt->to_float((const char *) src0->data + m * nb01,
                                 ctx->fp32_buf.data() + m * K, K);
                }
            }
            quant_f32_to_int8(ctx->fp32_buf.data(), entry.quant.data(), M, K, entry.scales.data());
        }
    }
    const int8_t * qa = entry.quant.empty() ? nullptr : entry.quant.data();
    const float  * sa = entry.scales.data();
    const auto weight_t1 = xdna_clock::now();
    if (ctx->profile_enabled) {
        ctx->profile.weight_prepare_ms += std::chrono::duration<double, std::milli>(weight_t1 - weight_t0).count();
    }

    // --- Stage all weight tiles into a persistent parent slab. ---
    // The first tile key is also the staged marker for this weight/slot.
    const uint64_t first_tile_key = ((uint64_t) slot_idx << 32);
    if (entry.tile_bos.find(first_tile_key) == entry.tile_bos.end()) {
        const auto stage_t0 = xdna_clock::now();
        const int64_t n_m_tiles = (M + tm - 1) / tm;
        const size_t tile_bytes = (size_t) tm * tk * sizeof(int8_t);
        const size_t region_bytes = (size_t) n_m_tiles * tile_bytes;
        constexpr size_t kSlabAlign = 4096;
        auto align_up = [](size_t v, size_t a) { return (v + a - 1) & ~(a - 1); };

        auto & slabs = ctx->weight_slabs[slot_idx];
        ggml_backend_xdna_context::WeightSlab * slab = nullptr;
        size_t region_offset = 0;
        double alloc_ms = 0.0;

        if (!slabs.empty()) {
            auto & candidate = slabs.back();
            const size_t off = align_up(candidate.used, kSlabAlign);
            if (off <= candidate.capacity && region_bytes <= candidate.capacity - off) {
                slab = &candidate;
                region_offset = off;
            }
        }

        if (!slab) {
            const auto alloc_t0 = xdna_clock::now();
            const size_t capacity = align_up(std::max(ctx->weight_slab_bytes, region_bytes), kSlabAlign);
            ggml_backend_xdna_context::WeightSlab fresh;
            fresh.bo = std::make_unique<xrt::bo>(ctx->device, capacity,
                                                  xrt::bo::flags::host_only,
                                                  sl.kernel->group_id(3));
            fresh.mapped = fresh.bo->map<int8_t *>();
            fresh.capacity = capacity;
            fresh.used = 0;
            slabs.emplace_back(std::move(fresh));
            slab = &slabs.back();
            region_offset = 0;
            const auto alloc_t1 = xdna_clock::now();
            alloc_ms = std::chrono::duration<double, std::milli>(alloc_t1 - alloc_t0).count();
            if (ctx->profile_enabled) {
                std::fprintf(stderr, "ggml_xdna profile: allocated weight slab slot=%d size=%.1f MiB in %.3f ms\n",
                             slot_idx, (double) capacity / (1024.0 * 1024.0), alloc_ms);
            }
        }

        GGML_ASSERT(slab && slab->bo && region_offset + region_bytes <= slab->capacity);
        int8_t * arena_ptr = slab->mapped + region_offset;
        const auto pack_t0 = xdna_clock::now();
        if (direct_q2) {
            // Valid rows are contiguous across M tiles; only the final tile has padding.
            const auto direct_t0 = xdna_clock::now();
            quant_q2_0_to_int8_direct(src0->data, nb01, arena_ptr, M, K, entry.scales.data());
            const size_t valid_bytes = (size_t) M * K;
            if (valid_bytes < region_bytes) {
                std::memset(arena_ptr + valid_bytes, 0, region_bytes - valid_bytes);
            }
            const auto direct_t1 = xdna_clock::now();
            GGML_UNUSED(direct_t0);
            GGML_UNUSED(direct_t1);
        } else {
            GGML_ASSERT(qa != nullptr);
#pragma omp parallel for schedule(static) if(n_m_tiles * tm * tk >= (1 << 20))
            for (int64_t ti = 0; ti < n_m_tiles; ++ti) {
                const int64_t m0 = ti * tm;
                int8_t * tile_dst = arena_ptr + (size_t) ti * tile_bytes;
                const int64_t valid_m = std::min(tm, M - m0);
                for (int64_t mi = 0; mi < valid_m; ++mi) {
                    std::memcpy(tile_dst + mi * tk, qa + (m0 + mi) * K, K);
                }
                if (valid_m < tm) {
                    std::memset(tile_dst + valid_m * tk, 0, (size_t)(tm - valid_m) * tk);
                }
            }
        }
        const auto pack_t1 = xdna_clock::now();
        slab->bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, region_bytes, region_offset);
        const auto sync_t1 = xdna_clock::now();

        const auto sub_t0 = xdna_clock::now();
        for (int64_t ti = 0; ti < n_m_tiles; ++ti) {
            const uint64_t tile_key = ((uint64_t) slot_idx << 32) | (uint64_t) ti;
            xrt::bo sub(*slab->bo, tile_bytes, region_offset + (size_t) ti * tile_bytes);
            entry.tile_bos.emplace(tile_key, std::move(sub));
        }
        slab->used = region_offset + region_bytes;
        const auto stage_t1 = xdna_clock::now();

        if (ctx->profile_enabled) {
            ctx->profile.weight_stage_ms += std::chrono::duration<double, std::milli>(stage_t1 - stage_t0).count();
            ctx->profile.weight_tile_pack_ms += std::chrono::duration<double, std::milli>(pack_t1 - pack_t0).count();
            ctx->profile.weight_bo_alloc_ms += alloc_ms + std::chrono::duration<double, std::milli>(stage_t1 - sub_t0).count();
            ctx->profile.weight_bo_sync_ms += std::chrono::duration<double, std::milli>(sync_t1 - pack_t1).count();
        }
    }

    // Activations are F32 (enforced by supports_op). Quantise each N tile
    // directly into the mapped XRT B buffer below; no full N*K intermediates.
    ctx->scales_b.resize(N);

    // --- Tile buffers (reuse context-resident vectors to avoid per-call heap churn) ---
    // tile_k == K (exact, enforced by supports_op); AIE accumulates over K internally.
    // tile_a: [tm, K], tile_b: [K, tn] (transposed from quant_b[N,K]).
    const int64_t tile_a_sz = tm * tk;
    const int64_t tile_b_sz = tk * tn;
    const int64_t tile_c_sz = tm * tn;

    ctx->tile_a.resize(tile_a_sz);
    ctx->tile_b.resize(tile_b_sz);
    ctx->tile_c.resize(tile_c_sz);

    float * out = (float *) dst->data;

    // Report tile_bos cache stats once after the first token populates it.
    static bool bo_stats_logged = false;

    // Tile over N (outer) then M (inner).
    // tile_b depends only on n0, so it is computed once per n0 iteration rather
    // than once per (m0, n0) pair — avoids redundant K×tn transpose work when
    // M > tile_m (e.g. gate/up_proj with M=14336 has 7 m0 tiles but 1 n0 tile).
    for (int64_t n0 = 0; n0 < N; n0 += tn) {
        const int64_t valid_n = std::min(tn, N - n0);
        const auto act_pack_t0 = xdna_clock::now();
        if (sl.b_col_major) {
            // ggml stores activations as N contiguous rows of K floats. That is
            // exactly column-major storage for the kernel's conceptual B[K,N],
            // so quantise directly into the mapped BO with no transpose.
            const float * src_rows = reinterpret_cast<const float *>(src1->data) + n0 * K;
            quant_f32_to_int8_xdna(src_rows, sl.mapped_b, valid_n, K, ctx->scales_b.data() + n0);
            if (valid_n < tn) {
                std::memset(sl.mapped_b + valid_n * K, 0, (size_t)(tn - valid_n) * K);
            }
        } else {
            quant_pack_f32_activation_tile(src1, n0, valid_n, K, tn,
                                           sl.mapped_b, ctx->scales_b.data());
        }
        const auto act_pack_t1 = xdna_clock::now();
        if (ctx->profile_enabled) {
            ctx->profile.activation_pack_ms += std::chrono::duration<double, std::milli>(act_pack_t1 - act_pack_t0).count();
        }

        for (int64_t m0 = 0; m0 < M; m0 += tm) {
            // Cache key encodes both slot and tile row to handle multi-slot setups.
            const uint64_t tile_key = ((uint64_t)slot_idx << 32) |
                                      (uint64_t)(m0 / tm);
            auto it = entry.tile_bos.find(tile_key);
            GGML_ASSERT(it != entry.tile_bos.end() && "weight arena should be staged before dispatch");

            if (!dispatch_tile(ctx, it->second, nullptr, nullptr, slot_idx, m0 == 0)) {
                return false;
            }

            // Scatter result into output with per-element dequantisation.
            // dst->ne[0]=M is the fast dimension, so element(m,n) is at n*M+m.
            const auto scatter_t0 = xdna_clock::now();
            const int64_t valid_m = std::min(tm, M - m0);
            const int64_t valid_n_scatter = std::min(tn, N - n0);
            const int32_t * c = ctx->slots[slot_idx].mapped_c;
#pragma omp parallel for schedule(static) if(valid_m * valid_n_scatter >= (1 << 17))
            for (int64_t ni = 0; ni < valid_n_scatter; ni++) {
                const float sb = ctx->scales_b[n0 + ni];
                float * out_col = out + (n0 + ni) * M + m0;
                scatter_dequant_xdna(c + ni, tn, out_col, sa + m0, sb, valid_m);
            }
            const auto scatter_t1 = xdna_clock::now();
            if (ctx->profile_enabled) {
                ctx->profile.scatter_ms += std::chrono::duration<double, std::milli>(scatter_t1 - scatter_t0).count();
            }
        }
    }

    // One-shot log: report aggregate tile_bos cache size after first population pass.
    if (!bo_stats_logged && !entry.tile_bos.empty()) {
        size_t total_bos = 0;
        size_t total_bytes = 0;
        for (const auto & [ptr, we] : ctx->weight_cache) {
            total_bos += we.tile_bos.size();
            for (const auto & [key, bo] : we.tile_bos) {
                const int si = static_cast<int>(key >> 32);
                if (si >= 0 && si < ggml_backend_xdna_context::MAX_SLOTS && ctx->slots[si].ready) {
                    total_bytes += (size_t)ctx->slots[si].tile_m * ctx->slots[si].tile_k;
                }
            }
        }
        if (total_bos > 0) {
            GGML_LOG_INFO("ggml_xdna: tile_bos cache: %zu BOs, %.1f MB host memory\n",
                          total_bos, (double)total_bytes / (1024.0 * 1024.0));
            bo_stats_logged = true;
        }
    }

    if (ctx->profile_enabled) {
        const auto call_t1 = xdna_clock::now();
        ctx->profile.calls++;
        ctx->profile.total_ms += std::chrono::duration<double, std::milli>(call_t1 - call_t0).count();
        if ((ctx->profile.calls % (uint64_t)ctx->profile_every) == 0) {
            const auto & p = ctx->profile;
            const double accounted = p.weight_prepare_ms + p.activation_copy_ms + p.activation_quant_ms +
                p.b_pack_ms + p.activation_pack_ms + p.weight_stage_ms + p.b_memcpy_ms + p.b_sync_ms +
                p.kernel_submit_ms + p.kernel_wait_ms + p.c_sync_ms + p.c_memcpy_ms + p.scatter_ms;
            std::fprintf(stderr,
                "ggml_xdna profile: calls=%llu tiles=%llu misses=%llu total=%.3f ms accounted=%.1f%% "
                "weight=%.3f act_copy=%.3f act_quant=%.3f b_pack=%.3f act_pack=%.3f w_stage=%.3f "
                "[pack=%.3f alloc=%.3f copy=%.3f sync=%.3f] "
                "b_memcpy=%.3f b_sync=%.3f submit=%.3f wait=%.3f c_sync=%.3f c_memcpy=%.3f scatter=%.3f ms\n",
                (unsigned long long)p.calls, (unsigned long long)p.tiles,
                (unsigned long long)p.weight_cache_misses, p.total_ms,
                p.total_ms > 0.0 ? 100.0 * accounted / p.total_ms : 0.0,
                p.weight_prepare_ms, p.activation_copy_ms, p.activation_quant_ms, p.b_pack_ms,
                p.activation_pack_ms, p.weight_stage_ms, p.weight_tile_pack_ms, p.weight_bo_alloc_ms, p.weight_bo_memcpy_ms, p.weight_bo_sync_ms,
                p.b_memcpy_ms, p.b_sync_ms, p.kernel_submit_ms, p.kernel_wait_ms,
                p.c_sync_ms, p.c_memcpy_ms, p.scatter_ms);
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Backend interface
// ---------------------------------------------------------------------------

// Process-lifetime singleton — allocated once in ggml_backend_xdna_reg(), never freed.
// Shared by all backends returned by ggml_backend_xdna_init() to avoid opening
// a second xrt::hw_context on the same device.
static ggml_backend_xdna_context * g_probe_ctx = nullptr;

static const char * ggml_backend_xdna_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "XDNA";
}

static void ggml_backend_xdna_free(ggml_backend_t backend) {
    // Probe singleton is process-lifetime; only delete independently allocated contexts.
    auto * ctx = (ggml_backend_xdna_context *) backend->context;
    if (!ctx->is_probe_singleton) {
        delete ctx;
    }
    delete backend;
}

static enum ggml_status ggml_backend_xdna_graph_compute(ggml_backend_t     backend,
                                                         struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_xdna_context *) backend->context;
    const uint64_t graph_call = ctx->graph_calls++;
    const bool trace_graph = ctx->graph_trace &&
                             graph_call < (uint64_t) ctx->graph_trace_calls;
    if (trace_graph) {
        std::fprintf(stderr, "ggml_xdna graph[%llu]: nodes=%d\n",
                     (unsigned long long) graph_call, cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) { continue; }

        if (trace_graph) {
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];
            std::fprintf(stderr,
                         "ggml_xdna graph[%llu] node=%d op=%s name=%s "
                         "ne=[%lld,%lld,%lld,%lld] "
                         "src0=%s tensor=%p data=%p src1=%s tensor=%p data=%p",
                         (unsigned long long) graph_call, i, ggml_op_desc(node), node->name,
                         (long long) node->ne[0], (long long) node->ne[1],
                         (long long) node->ne[2], (long long) node->ne[3],
                         s0 ? s0->name : "-", (const void *) s0, s0 ? s0->data : nullptr,
                         s1 ? s1->name : "-", (const void *) s1, s1 ? s1->data : nullptr);
            if (node->op == GGML_OP_MUL_MAT && s0 && s1) {
                std::fprintf(stderr, " M=%lld K=%lld N=%lld",
                             (long long) s0->ne[1],
                             (long long) s1->ne[0],
                             (long long) s1->ne[1]);
            }
            std::fputc('\n', stderr);
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:
                if (!ggml_backend_xdna_mul_mat(ctx, node)) {
                    return GGML_STATUS_FAILED;
                }
                break;
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;
            default:
                GGML_ABORT("ggml_xdna: graph_compute received op %s — "
                           "supports_op should have prevented this\n",
                           ggml_op_desc(node));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i xdna_backend_i = {
    /* .get_name            = */ ggml_backend_xdna_get_name,
    /* .free                = */ ggml_backend_xdna_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ NULL,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ ggml_backend_xdna_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

static ggml_guid_t ggml_backend_xdna_guid(void) {
    static ggml_guid guid = {
        0xa3, 0x7d, 0x4e, 0x21, 0xb8, 0x55, 0x4c, 0x09,
        0x9e, 0x12, 0xf0, 0x3a, 0x77, 0xc6, 0x81, 0xd4
    };
    return &guid;
}

// ---------------------------------------------------------------------------
// Device interface
// ---------------------------------------------------------------------------

static const char * ggml_backend_xdna_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "XDNA";
}
static const char * ggml_backend_xdna_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "AMD XDNA2 NPU (RyzenAI)";
}
static void ggml_backend_xdna_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    *free = 0; *total = 0;
}
static enum ggml_backend_dev_type ggml_backend_xdna_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}
static void ggml_backend_xdna_device_get_props(ggml_backend_dev_t dev,
                                                struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_xdna_device_get_name(dev);
    props->description = ggml_backend_xdna_device_get_description(dev);
    props->type        = ggml_backend_xdna_device_get_type(dev);
    ggml_backend_xdna_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = { /*async_tensor=*/false, /*events=*/false,
                    /*host_buffer=*/true, /*buffer_from_host_ptr=*/false };
}
static ggml_backend_t ggml_backend_xdna_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev); GGML_UNUSED(params);
    return ggml_backend_xdna_init();
}
static ggml_backend_buffer_type_t ggml_backend_xdna_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cpu_buffer_type();
}
static ggml_backend_buffer_t ggml_backend_xdna_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev); GGML_UNUSED(max_tensor_size);
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool ggml_backend_xdna_device_supports_op(ggml_backend_dev_t       dev,
                                                   const struct ggml_tensor * op) {
    auto * ctx = (ggml_backend_xdna_context *) dev->context;

    switch (op->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW:
        case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            if (!ctx || !ctx->kernel_ready) { return false; }

            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];

            if (!ggml_is_contiguous(src0)) { return false; }
            if (!ggml_is_contiguous(src1)) { return false; }
            if (src1->type != GGML_TYPE_F32) { return false; } // BF16/F16 activations not yet supported
            if (src0->type != GGML_TYPE_F32 &&
                ggml_get_type_traits(src0->type)->to_float == NULL) { return false; }
            if (op->ne[2] != 1 || op->ne[3] != 1) { return false; }

            const int64_t M = src0->ne[1];
            const int64_t K = src1->ne[0];
            const int64_t N = src1->ne[1];
            // The xclbin is compiled for a fixed K dimension.
            // K-accumulation is handled internally by the AIE; we only dispatch
            // matrices whose K exactly matches one of the loaded xclbins.
            const int slot_idx = ctx->find_slot(K, N);
            if (slot_idx < 0) { return false; }
            if ((double)M * N * K < (double)ctx->min_batch) { return false; }

            // Fixed AIE kernels zero-pad M/N to whole tiles. Reject badly matched
            // shapes so the CPU can handle them instead of burning NPU cycles on
            // padding (e.g. M=256 on a tile_m=2048 kernel is only 12.5% useful).
            const auto & slot = ctx->slots[slot_idx];
            const int64_t tiled_m = ((M + slot.tile_m - 1) / slot.tile_m) * slot.tile_m;
            const int64_t tiled_n = ((N + slot.tile_n - 1) / slot.tile_n) * slot.tile_n;
            const double util_pct = 100.0 * (double) M * (double) N /
                                    ((double) tiled_m * (double) tiled_n);
            if (util_pct < (double) ctx->min_tile_util_pct) { return false; }
            if (N < ctx->min_n) { return false; }
            if (N > ctx->max_n) { return false; }

            return true;
        }
        default: return false;
    }
}

static bool ggml_backend_xdna_device_supports_buft(ggml_backend_dev_t dev,
                                                     ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const struct ggml_backend_device_i xdna_device_i = {
    /* .get_name             = */ ggml_backend_xdna_device_get_name,
    /* .get_description      = */ ggml_backend_xdna_device_get_description,
    /* .get_memory           = */ ggml_backend_xdna_device_get_memory,
    /* .get_type             = */ ggml_backend_xdna_device_get_type,
    /* .get_props            = */ ggml_backend_xdna_device_get_props,
    /* .init_backend         = */ ggml_backend_xdna_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_xdna_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_xdna_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_xdna_device_supports_op,
    /* .supports_buft        = */ ggml_backend_xdna_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ---------------------------------------------------------------------------
// Registry + init
// ---------------------------------------------------------------------------

// g_probe_ctx — see definition above (before backend interface section).

static bool try_init_context(ggml_backend_xdna_context * ctx) {
    const char * xclbin_path = std::getenv("GGML_XDNA_XCLBIN_PATH");
    const char * instr_path  = std::getenv("GGML_XDNA_INSTR_PATH");

    if (!xclbin_path || !instr_path) {
        GGML_LOG_INFO("ggml_xdna: GGML_XDNA_XCLBIN_PATH or GGML_XDNA_INSTR_PATH "
                      "not set — kernel dispatch disabled\n");
        return false;
    }

    // Canonicalise paths before passing to XRT/ifstream to catch traversal
    // attempts and produce a clear error before the XRT mmap error fires.
    auto resolve_path = [](const char * raw, const char * var) -> std::string {
        char resolved[4096];
        if (!realpath(raw, resolved)) {
            throw std::runtime_error(std::string(var) + ": cannot resolve path");
        }
        return std::string(resolved);
    };

    // Helper: load one slot from xclbin + instr files.
    auto init_slot = [&](ggml_backend_xdna_context::XclbinSlot & sl,
                         const std::string & xclbin_str,
                         const std::string & instr_str,
                         int slot_num) {
        xrt::xclbin bin(xclbin_str);
        ctx->device.register_xclbin(bin);
        sl.hw_ctx  = std::make_unique<xrt::hw_context>(ctx->device, bin.get_uuid());
        sl.kernel  = std::make_unique<xrt::kernel>(*sl.hw_ctx, "MLIR_AIE");

        sl.instr_data = load_instr_file(instr_str);
        sl.bo_instr   = xrt::bo(ctx->device,
                                 sl.instr_data.size() * sizeof(uint32_t),
                                 xrt::bo::flags::cacheable,
                                 sl.kernel->group_id(1));
        std::memcpy(sl.bo_instr.map<uint32_t *>(),
                    sl.instr_data.data(),
                    sl.instr_data.size() * sizeof(uint32_t));
        sl.bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto & kern = *sl.kernel;
        // bo_a is NOT pre-allocated here — weight tiles are pre-staged lazily
        // into WeightEntry::tile_bos on first use (Phase 10 BO cache).
        // group_id(3) is used at cache-miss time to allocate per-tile BOs.
        sl.bo_b   = xrt::bo(ctx->device, (size_t)sl.tile_k * sl.tile_n * sizeof(int8_t),
                             xrt::bo::flags::host_only, kern.group_id(4));
        sl.bo_c   = xrt::bo(ctx->device, (size_t)sl.tile_m * sl.tile_n * sizeof(int32_t),
                             xrt::bo::flags::host_only, kern.group_id(5));
        sl.mapped_b = sl.bo_b.map<int8_t *>();
        sl.mapped_c = sl.bo_c.map<int32_t *>();
        sl.bo_tmp = xrt::bo(ctx->device, 4, xrt::bo::flags::host_only, kern.group_id(6));

        // bo_trace: 4 bytes (placeholder) when trace disabled; enlarged when enabled.
        int64_t trace_sz = ctx->trace_enabled
            ? xdna_env_int("GGML_XDNA_TRACE_SIZE", XDNA_TRACE_BUF_SIZE_DEFAULT, XDNA_TRACE_BUF_SIZE_MAX)
            : 4;
        if (ctx->trace_enabled && trace_sz < XDNA_TRACE_BUF_SIZE_MIN) {
            GGML_LOG_WARN("ggml_xdna: GGML_XDNA_TRACE_SIZE=%lld below minimum %d, using %d\n",
                          (long long)trace_sz, XDNA_TRACE_BUF_SIZE_MIN, XDNA_TRACE_BUF_SIZE_DEFAULT);
            trace_sz = XDNA_TRACE_BUF_SIZE_DEFAULT;
        }
        sl.trace_buf_size = trace_sz;
        sl.bo_trace = xrt::bo(ctx->device, (size_t)trace_sz, xrt::bo::flags::host_only, kern.group_id(7));

        // Pre-register output/scratch BOs with the DMA engine.
        sl.bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        sl.bo_tmp.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        sl.bo_trace.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        if (ctx->trace_enabled) {
            GGML_LOG_INFO("ggml_xdna: slot %d trace enabled, buffer=%lld bytes, dir=%s\n",
                          slot_num, (long long)trace_sz, ctx->trace_dir.c_str());
        }

        sl.ready = true;
        GGML_LOG_INFO("ggml_xdna: slot %d ready — tile %lld×%lld×%lld, B=%s-major\n",
                      slot_num,
                      (long long)sl.tile_m, (long long)sl.tile_k, (long long)sl.tile_n,
                      sl.b_col_major ? "column" : "row");
    };

    ctx->device = xrt::device(0);

    // --- Global profiling / trace config (read once before any slot init) ---
    // Re-read here rather than relying only on constructor-time environment so
    // dynamically loaded backends consistently see process environment settings.
    ctx->profile_enabled = xdna_env_bool("GGML_XDNA_PROFILE", false);
    ctx->profile_every   = xdna_env_int("GGML_XDNA_PROFILE_EVERY", 32, INT64_MAX);
    if (ctx->profile_enabled) {
        GGML_LOG_INFO("ggml_xdna: host phase profiling enabled (every %lld matmuls)\n",
                      (long long)ctx->profile_every);
    }
    ctx->trace_enabled = xdna_env_bool("GGML_XDNA_TRACE", false);
    if (ctx->trace_enabled) {
        const char * td = std::getenv("GGML_XDNA_TRACE_DIR");
        ctx->trace_dir = td ? td : "./trace-output/";
        ctx->trace_max_files = xdna_env_int("GGML_XDNA_TRACE_MAX_FILES",
                                             XDNA_TRACE_MAX_FILES_DEFAULT, 10000);
        // Validate/create trace directory at init rather than per-write
        struct stat st;
        if (stat(ctx->trace_dir.c_str(), &st) != 0) {
            if (mkdir(ctx->trace_dir.c_str(), 0755) != 0) {
                GGML_LOG_ERROR("ggml_xdna: cannot create trace dir '%s': %s — disabling trace\n",
                               ctx->trace_dir.c_str(), strerror(errno));
                ctx->trace_enabled = false;
            }
        } else if (access(ctx->trace_dir.c_str(), W_OK) != 0) {
            GGML_LOG_ERROR("ggml_xdna: trace dir '%s' not writable — disabling trace\n",
                           ctx->trace_dir.c_str());
            ctx->trace_enabled = false;
        }
    }

    // --- Slot 0 (primary) ---
    ctx->slots[0].b_col_major = xdna_env_bool("GGML_XDNA_B_COL_MAJ", ctx->slots[0].b_col_major);
    init_slot(ctx->slots[0],
              resolve_path(xclbin_path, "GGML_XDNA_XCLBIN_PATH"),
              resolve_path(instr_path,  "GGML_XDNA_INSTR_PATH"),
              0);
    ctx->kernel_ready = true;

    // --- Optional slots 1–7 (env suffix _2 through _8) ---
    static const char * const xclbin_vars[] = {
        "GGML_XDNA_XCLBIN_PATH_2", "GGML_XDNA_XCLBIN_PATH_3", "GGML_XDNA_XCLBIN_PATH_4",
        "GGML_XDNA_XCLBIN_PATH_5", "GGML_XDNA_XCLBIN_PATH_6", "GGML_XDNA_XCLBIN_PATH_7",
        "GGML_XDNA_XCLBIN_PATH_8"
    };
    static const char * const instr_vars[] = {
        "GGML_XDNA_INSTR_PATH_2", "GGML_XDNA_INSTR_PATH_3", "GGML_XDNA_INSTR_PATH_4",
        "GGML_XDNA_INSTR_PATH_5", "GGML_XDNA_INSTR_PATH_6", "GGML_XDNA_INSTR_PATH_7",
        "GGML_XDNA_INSTR_PATH_8"
    };
    static const char * const tile_k_vars[] = {
        "GGML_XDNA_TILE_K2", "GGML_XDNA_TILE_K3", "GGML_XDNA_TILE_K4",
        "GGML_XDNA_TILE_K5", "GGML_XDNA_TILE_K6", "GGML_XDNA_TILE_K7",
        "GGML_XDNA_TILE_K8"
    };
    static const char * const tile_m_vars[] = {
        "GGML_XDNA_TILE_M2", "GGML_XDNA_TILE_M3", "GGML_XDNA_TILE_M4",
        "GGML_XDNA_TILE_M5", "GGML_XDNA_TILE_M6", "GGML_XDNA_TILE_M7",
        "GGML_XDNA_TILE_M8"
    };
    static const char * const tile_n_vars[] = {
        "GGML_XDNA_TILE_N2", "GGML_XDNA_TILE_N3", "GGML_XDNA_TILE_N4",
        "GGML_XDNA_TILE_N5", "GGML_XDNA_TILE_N6", "GGML_XDNA_TILE_N7",
        "GGML_XDNA_TILE_N8"
    };
    static const char * const b_col_major_vars[] = {
        "GGML_XDNA_B_COL_MAJ2", "GGML_XDNA_B_COL_MAJ3", "GGML_XDNA_B_COL_MAJ4",
        "GGML_XDNA_B_COL_MAJ5", "GGML_XDNA_B_COL_MAJ6", "GGML_XDNA_B_COL_MAJ7",
        "GGML_XDNA_B_COL_MAJ8"
    };

    for (int i = 0; i < ggml_backend_xdna_context::MAX_SLOTS - 1; i++) {
        const char * xp = std::getenv(xclbin_vars[i]);
        const char * ip = std::getenv(instr_vars[i]);
        const char * kv = std::getenv(tile_k_vars[i]);
        if (!xp || !ip || !kv) { continue; }

        char * kv_end = nullptr;
        errno = 0;
        const int64_t k = std::strtoll(kv, &kv_end, 10);
        if (errno != 0 || kv_end == kv || *kv_end != '\0' || k <= 0) {
            GGML_LOG_WARN("ggml_xdna: %s=%s invalid — skipping slot %d\n",
                          tile_k_vars[i], kv, i + 1);
            continue;
        }

        auto & sl    = ctx->slots[i + 1];
        sl.tile_k    = k;
        sl.tile_m    = 32; sl.tile_n = 32; // defaults
        const char * mv = std::getenv(tile_m_vars[i]);
        const char * nv = std::getenv(tile_n_vars[i]);
        if (mv) { sl.tile_m = xdna_env_int(tile_m_vars[i], 32, 131072); }
        if (nv) { sl.tile_n = xdna_env_int(tile_n_vars[i], 32, 131072); }
        sl.b_col_major = xdna_env_bool(b_col_major_vars[i], false);

        try {
            init_slot(sl,
                      resolve_path(xp, xclbin_vars[i]),
                      resolve_path(ip, instr_vars[i]),
                      i + 1);
        } catch (const std::exception & e) {
            GGML_LOG_WARN("ggml_xdna: slot %d init failed: %s\n", i + 1, e.what());
            sl.ready = false;
        }
    }

    return true;
}

static const char * ggml_backend_xdna_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "XDNA";
}
static size_t ggml_backend_xdna_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}
static ggml_backend_dev_t ggml_backend_xdna_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device dev = { xdna_device_i, reg, nullptr };
    static std::once_flag dev_ctx_once;
    std::call_once(dev_ctx_once, [&]() {
        GGML_ASSERT(g_probe_ctx && "dev_ctx_once: g_probe_ctx is null — "
                    "ggml_backend_xdna_reg() must be called before reg_get_device()");
        dev.context = g_probe_ctx;
    });
    return &dev;
}
static void * ggml_backend_xdna_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg); GGML_UNUSED(name);
    return NULL;
}
static const struct ggml_backend_reg_i xdna_reg_i = {
    ggml_backend_xdna_reg_get_name,
    ggml_backend_xdna_reg_get_device_count,
    ggml_backend_xdna_reg_get_device,
    ggml_backend_xdna_get_proc_address,
};

ggml_backend_reg_t ggml_backend_xdna_reg(void) {
    static struct ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, xdna_reg_i, NULL };

    static std::once_flag g_probe_once;
    std::call_once(g_probe_once, []() {
        auto * probe = new ggml_backend_xdna_context();
        probe->is_probe_singleton = true;
        try {
            // g_probe_ctx is reused by ggml_backend_xdna_init(); only one hw_context
            // is ever opened on this device — no XDNA2 firmware arbitration conflict.
            try_init_context(probe);
        } catch (const std::exception & e) {
            GGML_LOG_WARN("ggml_xdna: probe failed: %s\n", e.what());
        }
        g_probe_ctx = probe;
    });
    return &reg;
}

ggml_backend_t ggml_backend_xdna_init(void) {
    ggml_backend_xdna_reg(); // ensure probe ran; g_probe_ctx is valid after this

    // Reuse the probe context directly — avoids opening a second xrt::hw_context
    // on the same device, which can cause firmware arbitration failures on XDNA2.
    if (!g_probe_ctx) {
        GGML_LOG_WARN("ggml_xdna: init called but probe context is null\n");
        return NULL;
    }

    return new ggml_backend {
        ggml_backend_xdna_guid(),
        xdna_backend_i,
        ggml_backend_reg_dev_get(ggml_backend_xdna_reg(), 0),
        g_probe_ctx,
    };
}

bool ggml_backend_is_xdna(ggml_backend_t backend) {
    return backend != NULL &&
           ggml_guid_matches(backend->guid, ggml_backend_xdna_guid());
}

GGML_BACKEND_DL_IMPL(ggml_backend_xdna_reg)
