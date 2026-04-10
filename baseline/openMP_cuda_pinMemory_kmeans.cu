// openMP_cuda_pinMemory_kmeans.cu
// Hybrid OpenMP + CUDA k-means with pinned (page-locked) host memory
//
// Improvements over openMP_cuda_kmeans.cu
// ─────────────────────────────────────────────
//  Every host buffer that participates in an asynchronous CUDA transfer is
//  allocated with cudaMallocHost / cudaHostRegister (page-locked / pinned).
//
//  Why it matters
//  ──────────────
//  cudaMemcpyAsync from *pageable* memory is NOT truly asynchronous:
//    • The CUDA runtime must first copy the data into its own internal pinned
//      staging buffer (CPU-side), then DMA it to the GPU.
//    • That first copy is synchronous and blocks the host thread.
//
//  cudaMemcpyAsync from *pinned* memory IS truly asynchronous:
//    • The DMA engine transfers directly from host DRAM to GPU VRAM.
//    • The host thread returns immediately after issuing the transfer.
//    • Multiple streams can overlap computation and data movement.
//
//  Pinned buffers in this file
//  ────────────────────────────
//  1. ThreadCtx::h_sums    (D→H, per iteration) — cudaMallocHost
//  2. ThreadCtx::h_counts  (D→H, per iteration) — cudaMallocHost
//  3. ThreadCtx::h_inertia (D→H, per iteration) — cudaMallocHost
//  4. ThreadCtx::h_labels  (D→H, final gather)  — cudaMallocHost
//  5. h_centroids           (H→D, per iteration) — cudaMallocHost
//     (shared across all threads; master writes, all threads upload it)
//  6. Initial row-chunk upload (H→D, once) — cudaHostRegister on ds.values
//     slice, then cudaMemcpyAsync, then cudaHostUnregister.
//     This avoids duplicating the whole dataset in pinned memory while still
//     using a true DMA for the initial upload.
//
//  Costs / trade-offs
//  ───────────────────
//  • Pinned memory is a limited OS resource; allocating too much can starve
//    the system.  This code pins only the small per-thread partial-result
//    buffers (k·dims doubles + k ULL + 1 double + local_rows ints) plus the
//    tiny centroid array, so the footprint is negligible.
//  • cudaHostRegister on large slices of ds.values is only done once (initial
//    upload), so the registration cost is amortized.
//
// Thread / GPU layout (same as openMP_cuda_kmeans.cu)
// ─────────────────────────────────────────────
//  num_gpus  num_threads  behaviour
//     1           1       serial on GPU (reference)
//     1           4       4 streams, true async overlap of DMA + compute
//     2           2       one thread per GPU, independent DMA engines
//
// Compile (Linux, GCC):
//   nvcc -std=c++17 -arch=sm_89 -Xcompiler -fopenmp \
//        openMP_cuda_pinMemory_kmeans.cu -o openMP_cuda_pinMemory_kmeans
// See CMakeLists.txt for the cmake target.

#include <omp.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;


// ═══════════════════════════════════════════════════════════════════════════
//  CUDA error-checking macro
// ═══════════════════════════════════════════════════════════════════════════

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t _e = (call);                                          \
        if (_e != cudaSuccess) {                                                \
            std::ostringstream _os;                                             \
            _os << "CUDA error at " << __FILE__ << ':' << __LINE__             \
                << " — " << cudaGetErrorString(_e);                             \
            throw std::runtime_error(_os.str());                                \
        }                                                                       \
    } while (0)


// ═══════════════════════════════════════════════════════════════════════════
//  Data structures
// ═══════════════════════════════════════════════════════════════════════════

struct Config {
    fs::path     input_csv;
    std::size_t  k = 0;
    std::size_t  max_iter = 100;
    double       tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t  limit = 0;
    int          threads = 0;          // 0 → auto-detect (= num_gpus)
    std::optional<fs::path> labels_out;
    std::optional<fs::path> centroids_out;
    std::optional<fs::path> metrics_out;
    std::string  tag = "omp_cuda_pinmem";
};

struct Dataset {
    std::vector<std::string> feature_names;
    std::vector<float>       values;       // pageable; pinned per-chunk on demand
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct KMeansResult {
    std::vector<float>       centroids;
    std::vector<std::size_t> labels;
    double      inertia = 0.0;
    std::size_t iterations = 0;
    bool        converged = false;
};

struct RunMetrics {
    std::size_t  rows = 0;
    std::size_t  cols = 0;
    std::size_t  k = 0;
    std::size_t  max_iter = 0;
    double       tolerance = 0.0;
    unsigned int seed = 0;
    std::size_t  limit = 0;
    std::size_t  iterations = 0;
    bool         converged = false;
    double       inertia = 0.0;
    double       load_ms = 0.0;
    double       clustering_ms = 0.0;
    double       total_ms = 0.0;
    int          num_threads = 1;
    int          num_gpus = 0;
    std::string  tag;
};


// ═══════════════════════════════════════════════════════════════════════════
//  CUDA kernels  (identical to openMP_cuda_kmeans.cu)
// ═══════════════════════════════════════════════════════════════════════════

static constexpr std::size_t kMaxSharedBytes = 48 * 1024;

__global__ void assign_kernel_smem(
    const float* __restrict__ d_data,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    double* __restrict__ d_sums,
    unsigned long long* __restrict__ d_counts,
    double* __restrict__ d_inertia,
    int local_rows, int dims, int k
) {
    extern __shared__ float s_centroids[];
    const int tid = threadIdx.x;
    const int bsz = blockDim.x;
    const int total = k * dims;

    for (int i = tid; i < total; i += bsz)
        s_centroids[i] = d_centroids[i];
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= local_rows) return;

    const float* rp = d_data + row * dims;
    int    best_c = 0;
    double best_d = 1e300;

    for (int c = 0; c < k; ++c) {
        const float* cp = s_centroids + c * dims;
        double dist = 0.0;
        for (int d = 0; d < dims; ++d) {
            const double diff = static_cast<double>(rp[d]) -
                static_cast<double>(cp[d]);
            dist += diff * diff;
        }
        if (dist < best_d) { best_d = dist; best_c = c; }
    }

    d_labels[row] = best_c;
    double* sp = d_sums + best_c * dims;
    for (int d = 0; d < dims; ++d)
        atomicAdd(&sp[d], static_cast<double>(rp[d]));
    atomicAdd(&d_counts[best_c], 1ULL);
    atomicAdd(d_inertia, best_d);
}

__global__ void assign_kernel_global(
    const float* __restrict__ d_data,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    double* __restrict__ d_sums,
    unsigned long long* __restrict__ d_counts,
    double* __restrict__ d_inertia,
    int local_rows, int dims, int k
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= local_rows) return;

    const float* rp = d_data + row * dims;
    int    best_c = 0;
    double best_d = 1e300;

    for (int c = 0; c < k; ++c) {
        const float* cp = d_centroids + c * dims;
        double dist = 0.0;
        for (int d = 0; d < dims; ++d) {
            const double diff = static_cast<double>(rp[d]) -
                static_cast<double>(cp[d]);
            dist += diff * diff;
        }
        if (dist < best_d) { best_d = dist; best_c = c; }
    }

    d_labels[row] = best_c;
    double* sp = d_sums + best_c * dims;
    for (int d = 0; d < dims; ++d)
        atomicAdd(&sp[d], static_cast<double>(rp[d]));
    atomicAdd(&d_counts[best_c], 1ULL);
    atomicAdd(d_inertia, best_d);
}


// ═══════════════════════════════════════════════════════════════════════════
//  Host utility functions
// ═══════════════════════════════════════════════════════════════════════════

namespace {

    std::vector<std::string> parse_csv_line(const std::string& line) {
        std::vector<std::string> fields;
        std::string cur;
        bool in_q = false;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const char ch = line[i];
            if (ch == '"') {
                if (in_q && i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"'); ++i;
                }
                else { in_q = !in_q; }
            }
            else if (ch == ',' && !in_q) {
                fields.push_back(cur); cur.clear();
            }
            else { cur.push_back(ch); }
        }
        fields.push_back(cur);
        return fields;
    }

    [[noreturn]] void usage_error(const std::string& msg) {
        std::ostringstream oss;
        oss << "Error: " << msg << "\n\n"
            << "Usage:\n"
            << "  openMP_cuda_pinMemory_kmeans --input <csv> --k <clusters> [options]\n\n"
            << "Options:\n"
            << "  --max-iter <int>       Default: 100\n"
            << "  --tol <float>          Default: 1e-4\n"
            << "  --seed <int>           Default: 42\n"
            << "  --limit <rows>         Load only first N rows. 0 = full dataset.\n"
            << "  --threads <int>        OpenMP threads (default: num GPUs).\n"
            << "  --labels-out <csv>     Save cluster labels.\n"
            << "  --centroids-out <csv>  Save centroid matrix.\n"
            << "  --metrics-out <csv>    Append run metrics to a CSV file.\n"
            << "  --tag <name>           Label used in metrics output.\n";
        throw std::runtime_error(oss.str());
    }

    Config parse_args(int argc, char** argv) {
        Config cfg;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto req = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) usage_error("Missing value for " + flag);
                return argv[++i];
                };
            if (arg == "--input")         cfg.input_csv = req(arg);
            else if (arg == "--k")             cfg.k = static_cast<std::size_t>(std::stoull(req(arg)));
            else if (arg == "--max-iter")      cfg.max_iter = static_cast<std::size_t>(std::stoull(req(arg)));
            else if (arg == "--tol")           cfg.tolerance = std::stod(req(arg));
            else if (arg == "--seed")          cfg.seed = static_cast<unsigned int>(std::stoul(req(arg)));
            else if (arg == "--limit")         cfg.limit = static_cast<std::size_t>(std::stoull(req(arg)));
            else if (arg == "--threads")       cfg.threads = std::stoi(req(arg));
            else if (arg == "--labels-out")    cfg.labels_out = fs::path(req(arg));
            else if (arg == "--centroids-out") cfg.centroids_out = fs::path(req(arg));
            else if (arg == "--metrics-out")   cfg.metrics_out = fs::path(req(arg));
            else if (arg == "--tag")           cfg.tag = req(arg);
            else                               usage_error("Unknown argument: " + arg);
        }
        if (cfg.input_csv.empty()) usage_error("--input is required");
        if (cfg.k == 0)            usage_error("--k must be greater than zero");
        return cfg;
    }

    std::string csv_escape(const std::string& v) {
        if (v.find_first_of(",\"\n\r") == std::string::npos) return v;
        std::string e = "\"";
        for (char c : v) { if (c == '"') e += "\"\""; else e.push_back(c); }
        e.push_back('"');
        return e;
    }

    Dataset load_dataset(const fs::path& path, std::size_t limit) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Failed to open: " + path.string());
        std::string hdr;
        if (!std::getline(f, hdr))
            throw std::runtime_error("Input file is empty: " + path.string());
        if (!hdr.empty() && hdr.back() == '\r') hdr.pop_back();
        Dataset ds;
        ds.feature_names = parse_csv_line(hdr);
        ds.cols = ds.feature_names.size();
        if (ds.cols == 0) throw std::runtime_error("No columns: " + path.string());
        if (limit > 0) ds.values.reserve(limit * ds.cols);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const auto fields = parse_csv_line(line);
            if (fields.size() != ds.cols) {
                std::ostringstream oss;
                oss << "Malformed row " << (ds.rows + 2)
                    << ": expected " << ds.cols << " cols, got " << fields.size();
                throw std::runtime_error(oss.str());
            }
            for (const auto& fld : fields) ds.values.push_back(std::stof(fld));
            ++ds.rows;
            if (limit > 0 && ds.rows >= limit) break;
        }
        if (ds.rows == 0) throw std::runtime_error("No data rows loaded");
        return ds;
    }

    void write_labels_csv(const fs::path& path,
        const std::vector<std::size_t>& labels) {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to open: " + path.string());
        out << "row_index,cluster\n";
        for (std::size_t i = 0; i < labels.size(); ++i)
            out << i << ',' << labels[i] << '\n';
    }

    void write_centroids_csv(const fs::path& path,
        const std::vector<std::string>& feat,
        const float* ctr, std::size_t k, std::size_t dims) {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to open: " + path.string());
        out << "cluster";
        for (const auto& n : feat) out << ',' << csv_escape(n);
        out << '\n' << std::fixed << std::setprecision(6);
        for (std::size_t c = 0; c < k; ++c) {
            out << c;
            for (std::size_t d = 0; d < dims; ++d)
                out << ',' << ctr[c * dims + d];
            out << '\n';
        }
    }

    void append_metrics_csv(const fs::path& path, const RunMetrics& m) {
        const bool hdr = !fs::exists(path) || fs::file_size(path) == 0;
        std::ofstream out(path, std::ios::app);
        if (!out) throw std::runtime_error("Failed to open: " + path.string());
        if (hdr)
            out << "tag,rows,cols,k,max_iter,tolerance,seed,limit,"
            "iterations,converged,inertia,load_ms,clustering_ms,total_ms,"
            "num_threads,num_gpus\n";
        out << csv_escape(m.tag) << ','
            << m.rows << ',' << m.cols << ',' << m.k << ','
            << m.max_iter << ',' << m.tolerance << ',' << m.seed << ','
            << m.limit << ',' << m.iterations << ','
            << (m.converged ? 1 : 0) << ','
            << std::fixed << std::setprecision(6)
            << m.inertia << ',' << m.load_ms << ','
            << m.clustering_ms << ',' << m.total_ms << ','
            << m.num_threads << ',' << m.num_gpus << '\n';
    }

}  // namespace


// ═══════════════════════════════════════════════════════════════════════════
//  Per-thread GPU context
//  ★ PINNED MEMORY CHANGE: partial result buffers are cudaMallocHost
// ═══════════════════════════════════════════════════════════════════════════

struct ThreadCtx {
    int         gpu_id = 0;
    int         local_rows = 0;
    int         row_offset = 0;   // offset into full dataset (in rows)
    std::size_t cf = 0;   // k * dims  (stored for cleanup)
    int         k = 0;   // stored for cleanup

    // ── Device pointers (unchanged from non-pinned version) ─────────────
    float* d_data = nullptr;
    float* d_centroids = nullptr;
    int* d_labels = nullptr;
    double* d_sums = nullptr;
    unsigned long long* d_counts = nullptr;
    double* d_inertia = nullptr;

    // ── Async stream ─────────────────────────────────────────────────────
    cudaStream_t stream = nullptr;

    // ── ★ Pinned host buffers (cudaMallocHost) ───────────────────────────
    //   Replacing std::vector<T> with raw pointers allocated by cudaMallocHost
    //   makes every cudaMemcpyAsync a true DMA transfer — the host CPU is
    //   not involved in the copy after the call returns.
    double* h_sums = nullptr;   // [cf]          D→H per iter
    unsigned long long* h_counts = nullptr;   // [k]           D→H per iter
    double* h_inertia = nullptr;   // [1]           D→H per iter
    int* h_labels = nullptr;   // [local_rows]  D→H at end

    // ── Pinned allocation helper ─────────────────────────────────────────
    void alloc_pinned(std::size_t centroid_floats, int num_k, int rows) {
        cf = centroid_floats;
        k = num_k;

        CUDA_CHECK(cudaMallocHost(&h_sums, cf * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_counts, static_cast<std::size_t>(k) * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMallocHost(&h_inertia, sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_labels, static_cast<std::size_t>(rows) * sizeof(int)));
    }

    // ── Pinned free helper ───────────────────────────────────────────────
    void free_pinned() {
        if (h_sums) { cudaFreeHost(h_sums);    h_sums = nullptr; }
        if (h_counts) { cudaFreeHost(h_counts);  h_counts = nullptr; }
        if (h_inertia) { cudaFreeHost(h_inertia); h_inertia = nullptr; }
        if (h_labels) { cudaFreeHost(h_labels);  h_labels = nullptr; }
    }

    // ── Device free helper ───────────────────────────────────────────────
    void free_device() {
        cudaFree(d_data);      d_data = nullptr;
        cudaFree(d_centroids); d_centroids = nullptr;
        cudaFree(d_labels);    d_labels = nullptr;
        cudaFree(d_sums);      d_sums = nullptr;
        cudaFree(d_counts);    d_counts = nullptr;
        cudaFree(d_inertia);   d_inertia = nullptr;
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};


// ═══════════════════════════════════════════════════════════════════════════
//  OpenMP + CUDA k-means with pinned memory
// ═══════════════════════════════════════════════════════════════════════════

KMeansResult run_kmeans_omp_cuda_pinmem(const Dataset& ds,
    const Config& config,
    int            num_threads,
    int            num_gpus) {
    const int         total_rows = static_cast<int>(ds.rows);
    const int         dims = static_cast<int>(ds.cols);
    const int         k = static_cast<int>(config.k);
    const std::size_t cf = static_cast<std::size_t>(k * dims);

    if (static_cast<std::size_t>(total_rows) < config.k)
        throw std::runtime_error("k cannot be larger than the number of rows");

    // ── Row-chunk layout ──────────────────────────────────────────────────
    std::vector<int> chunk_rows(num_threads), row_offsets(num_threads);
    {
        const int base = total_rows / num_threads;
        const int extra = total_rows % num_threads;
        int off = 0;
        for (int t = 0; t < num_threads; ++t) {
            chunk_rows[t] = base + (t < extra ? 1 : 0);
            row_offsets[t] = off;
            off += chunk_rows[t];
        }
    }

    // ── Per-thread context ────────────────────────────────────────────────
    std::vector<ThreadCtx> ctx(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        ctx[t].gpu_id = t % num_gpus;
        ctx[t].local_rows = chunk_rows[t];
        ctx[t].row_offset = row_offsets[t];
    }

    // ══════════════════════════════════════════════════════════════════════
    //  Phase 1: Allocate device memory, pinned host buffers, initial upload
    // ══════════════════════════════════════════════════════════════════════
    // ★ PINNED: alloc_pinned() uses cudaMallocHost for all partial result
    //   buffers so the per-iteration D→H copies are true DMA transfers.
    //
    // ★ PINNED: we use cudaHostRegister to temporarily pin each thread's
    //   slice of ds.values for the initial H→D upload.  This avoids
    //   duplicating the whole dataset in pinned memory and is only done once.

#pragma omp parallel num_threads(num_threads)
    {
        const int t = omp_get_thread_num();
        ThreadCtx& c = ctx[t];

        CUDA_CHECK(cudaSetDevice(c.gpu_id));
        CUDA_CHECK(cudaStreamCreate(&c.stream));

        const std::size_t data_bytes = static_cast<std::size_t>(c.local_rows)
            * static_cast<std::size_t>(dims) * sizeof(float);
        const std::size_t sums_bytes = cf * sizeof(double);
        const std::size_t counts_bytes = static_cast<std::size_t>(k) * sizeof(unsigned long long);

        // Device allocations
        CUDA_CHECK(cudaMalloc(&c.d_data, data_bytes));
        CUDA_CHECK(cudaMalloc(&c.d_centroids, cf * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&c.d_labels, static_cast<std::size_t>(c.local_rows) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&c.d_sums, sums_bytes));
        CUDA_CHECK(cudaMalloc(&c.d_counts, counts_bytes));
        CUDA_CHECK(cudaMalloc(&c.d_inertia, sizeof(double)));

        // ★ PINNED: allocate host partial-result buffers with cudaMallocHost
        c.alloc_pinned(cf, k, c.local_rows);

        // ★ PINNED: pin this thread's slice of ds.values with cudaHostRegister
        //   so the async H→D copy is a true DMA (no staging buffer needed).
        float* src = const_cast<float*>(
            ds.values.data()
            + static_cast<std::size_t>(c.row_offset) * static_cast<std::size_t>(dims));

        CUDA_CHECK(cudaHostRegister(src, data_bytes, cudaHostRegisterDefault));

        // True async DMA: host thread returns immediately after issuing transfer
        CUDA_CHECK(cudaMemcpyAsync(c.d_data, src, data_bytes,
            cudaMemcpyHostToDevice, c.stream));

        // Synchronize so d_data is ready before we unregister the pinned slice
        CUDA_CHECK(cudaStreamSynchronize(c.stream));

        // ★ Unpin: we no longer need the pinned mapping for ds.values
        CUDA_CHECK(cudaHostUnregister(src));
    }

    // ══════════════════════════════════════════════════════════════════════
    //  ★ PINNED: centroid array — cudaMallocHost (written by master,
    //    uploaded to GPU every iteration via async DMA)
    // ══════════════════════════════════════════════════════════════════════
    float* h_centroids = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_centroids, cf * sizeof(float)));

    // Initialise centroids (master thread, single-threaded)
    {
        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<std::size_t> dist(
            0, static_cast<std::size_t>(total_rows) - 1);
        std::unordered_set<std::size_t> chosen;
        chosen.reserve(static_cast<std::size_t>(k));
        for (int c = 0; c < k; ++c) {
            std::size_t ri = dist(rng);
            while (!chosen.insert(ri).second) ri = dist(rng);
            std::copy_n(
                ds.values.begin()
                + static_cast<std::ptrdiff_t>(ri * static_cast<std::size_t>(dims)),
                static_cast<std::size_t>(dims),
                h_centroids
                + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(c)
                    * static_cast<std::size_t>(dims))
            );
        }
    }

    // ── Shared global reduction buffers (CPU-only, no CUDA transfers)  ──
    // These are written via omp critical; not pinned — no benefit here.
    std::vector<double>             g_sums(cf, 0.0);
    std::vector<unsigned long long> g_counts(static_cast<std::size_t>(k), 0ULL);
    double g_inertia = 0.0;

    constexpr int BLOCK = 256;
    const std::size_t smem_sz = cf * sizeof(float);
    const bool use_smem = (smem_sz <= kMaxSharedBytes);

    KMeansResult result;

    // ══════════════════════════════════════════════════════════════════════
    //  Main iteration loop
    // ══════════════════════════════════════════════════════════════════════
    for (std::size_t iter = 0; iter < config.max_iter; ++iter) {

        std::fill(g_sums.begin(), g_sums.end(), 0.0);
        std::fill(g_counts.begin(), g_counts.end(), 0ULL);
        g_inertia = 0.0;

        // ── Parallel section ──────────────────────────────────────────────
#pragma omp parallel num_threads(num_threads)
        {
            const int t = omp_get_thread_num();
            ThreadCtx& c = ctx[t];

            CUDA_CHECK(cudaSetDevice(c.gpu_id));

            const std::size_t sums_bytes = cf * sizeof(double);
            const std::size_t counts_bytes = static_cast<std::size_t>(k) * sizeof(unsigned long long);

            // 1. ★ PINNED: h_centroids is pinned → true async DMA H→D
            CUDA_CHECK(cudaMemcpyAsync(c.d_centroids, h_centroids,
                cf * sizeof(float),
                cudaMemcpyHostToDevice, c.stream));

            // 2. Zero device accumulators (ordered in same stream)
            CUDA_CHECK(cudaMemsetAsync(c.d_sums, 0, sums_bytes, c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.d_counts, 0, counts_bytes, c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.d_inertia, 0, sizeof(double), c.stream));

            // 3. Launch assignment kernel
            const int GRID = (c.local_rows + BLOCK - 1) / BLOCK;
            if (use_smem) {
                assign_kernel_smem << <GRID, BLOCK, smem_sz, c.stream >> > (
                    c.d_data, c.d_centroids, c.d_labels,
                    c.d_sums, c.d_counts, c.d_inertia,
                    c.local_rows, dims, k
                    );
            }
            else {
                assign_kernel_global << <GRID, BLOCK, 0, c.stream >> > (
                    c.d_data, c.d_centroids, c.d_labels,
                    c.d_sums, c.d_counts, c.d_inertia,
                    c.local_rows, dims, k
                    );
            }
            CUDA_CHECK(cudaGetLastError());

            // 4. ★ PINNED: D→H copies into cudaMallocHost buffers → true DMA
            //    The host thread issues all four transfers and continues; the
            //    DMA engine runs them concurrently with no CPU involvement.
            CUDA_CHECK(cudaMemcpyAsync(c.h_sums, c.d_sums,
                sums_bytes, cudaMemcpyDeviceToHost, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(c.h_counts, c.d_counts,
                counts_bytes, cudaMemcpyDeviceToHost, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(c.h_inertia, c.d_inertia,
                sizeof(double), cudaMemcpyDeviceToHost, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(c.h_labels, c.d_labels,
                static_cast<std::size_t>(c.local_rows) * sizeof(int),
                cudaMemcpyDeviceToHost, c.stream));

            // 5. Wait for stream — h_* are now valid
            CUDA_CHECK(cudaStreamSynchronize(c.stream));

            // 6. OMP reduction into shared globals
#pragma omp critical
            {
                for (std::size_t i = 0; i < cf; ++i)
                    g_sums[i] += c.h_sums[i];
                for (int ci = 0; ci < k; ++ci)
                    g_counts[static_cast<std::size_t>(ci)] +=
                    c.h_counts[static_cast<std::size_t>(ci)];
                g_inertia += *c.h_inertia;
            }
        }
        // Implicit OMP barrier — g_* are complete

        // ── Centroid update (master, single-threaded) ─────────────────────
        // ★ PINNED: writing directly into pinned h_centroids so the next
        //   iteration's H→D upload is an immediate true DMA.
        double max_shift_sq = 0.0;
        for (int c = 0; c < k; ++c) {
            const unsigned long long cnt = g_counts[static_cast<std::size_t>(c)];
            const std::size_t coff = static_cast<std::size_t>(c)
                * static_cast<std::size_t>(dims);
            if (cnt == 0) continue;
            const double inv = 1.0 / static_cast<double>(cnt);
            double shift_sq = 0.0;
            for (int d = 0; d < dims; ++d) {
                const double nv = g_sums[coff + static_cast<std::size_t>(d)] * inv;
                const double df = nv - static_cast<double>(
                    h_centroids[coff + static_cast<std::size_t>(d)]);
                shift_sq += df * df;
                h_centroids[coff + static_cast<std::size_t>(d)] = static_cast<float>(nv);
            }
            if (shift_sq > max_shift_sq) max_shift_sq = shift_sq;
        }

        result.iterations = iter + 1;
        result.inertia = g_inertia;

        if (std::sqrt(max_shift_sq) <= config.tolerance) {
            result.converged = true;
            break;
        }
    }

    // ── Gather labels ─────────────────────────────────────────────────────
    // ★ PINNED: h_labels buffers are already pinned; just copy out to the
    //   result std::vector (pageable, owned by caller).
    result.labels.resize(static_cast<std::size_t>(total_rows));
    for (int t = 0; t < num_threads; ++t) {
        const int off = ctx[t].row_offset;
        for (int r = 0; r < ctx[t].local_rows; ++r)
            result.labels[static_cast<std::size_t>(off + r)] =
            static_cast<std::size_t>(ctx[t].h_labels[r]);
    }

    // Copy pinned centroid data into the result (which uses std::vector)
    result.centroids.assign(h_centroids, h_centroids + cf);

    // ── Cleanup: free device memory, pinned host buffers, streams ─────────
    for (int t = 0; t < num_threads; ++t) {
        CUDA_CHECK(cudaSetDevice(ctx[t].gpu_id));
        ctx[t].free_device();   // device buffers + stream
        ctx[t].free_pinned();   // cudaMallocHost buffers
    }
    CUDA_CHECK(cudaFreeHost(h_centroids));   // ★ PINNED: use cudaFreeHost

    return result;
}


// ═══════════════════════════════════════════════════════════════════════════
//  main
// ═══════════════════════════════════════════════════════════════════════════

int main(int argc, char** argv) {
    try {
        const auto total_start = Clock::now();

        Config config = parse_args(argc, argv);

        int num_gpus = 0;
        CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
        if (num_gpus == 0)
            throw std::runtime_error("No CUDA-capable GPUs found");

        const int num_threads = (config.threads > 0) ? config.threads : num_gpus;
        omp_set_num_threads(num_threads);

        const auto load_start = Clock::now();
        const Dataset dataset = load_dataset(config.input_csv, config.limit);
        const auto load_end = Clock::now();

        const auto cluster_start = Clock::now();
        const KMeansResult result =
            run_kmeans_omp_cuda_pinmem(dataset, config, num_threads, num_gpus);
        const auto cluster_end = Clock::now();
        const auto total_end = Clock::now();

        const RunMetrics metrics{
            dataset.rows,
            dataset.cols,
            config.k,
            config.max_iter,
            config.tolerance,
            config.seed,
            config.limit,
            result.iterations,
            result.converged,
            result.inertia,
            std::chrono::duration<double, std::milli>(load_end - load_start).count(),
            std::chrono::duration<double, std::milli>(cluster_end - cluster_start).count(),
            std::chrono::duration<double, std::milli>(total_end - total_start).count(),
            num_threads,
            num_gpus,
            config.tag,
        };

        if (config.labels_out)
            write_labels_csv(*config.labels_out, result.labels);
        if (config.centroids_out)
            write_centroids_csv(*config.centroids_out,
                dataset.feature_names,
                result.centroids.data(), config.k,
                dataset.cols);
        if (config.metrics_out)
            append_metrics_csv(*config.metrics_out, metrics);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "OpenMP+CUDA (pinned memory) k-means completed\n";
        std::cout << "OpenMP threads:  " << num_threads << '\n';
        std::cout << "GPUs visible:    " << num_gpus << '\n';
        std::cout << "Input:           " << config.input_csv.string() << '\n';
        std::cout << "Rows:            " << dataset.rows << '\n';
        std::cout << "Features:        " << dataset.cols << '\n';
        std::cout << "k:               " << config.k << '\n';
        std::cout << "Iterations:      " << result.iterations
            << (result.converged ? " (converged)" : " (hit max_iter)") << '\n';
        std::cout << "Inertia:         " << result.inertia << '\n';
        std::cout << "Load time:       " << metrics.load_ms << " ms\n";
        std::cout << "Cluster time:    " << metrics.clustering_ms << " ms\n";
        std::cout << "Total time:      " << metrics.total_ms << " ms\n";

        return 0;
    }
    catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}

/*
 * ── CMakeLists.txt addition ──────────────────────────────────────────────────
 *
 * add_executable(openMP_cuda_pinMemory_kmeans
 *     baseline/openMP_cuda_pinMemory_kmeans.cu
 * )
 * set_target_properties(openMP_cuda_pinMemory_kmeans PROPERTIES
 *     CUDA_ARCHITECTURES "89"
 *     LINKER_LANGUAGE    CUDA
 * )
 * target_compile_options(openMP_cuda_pinMemory_kmeans PRIVATE
 *     $<$<COMPILE_LANGUAGE:CUDA>:
 *         --expt-relaxed-constexpr
 *         $<IF:$<CXX_COMPILER_ID:MSVC>,
 *             -Xcompiler=/openmp,
 *             -Xcompiler=-fopenmp>
 *     >
 * )
 * target_link_libraries(openMP_cuda_pinMemory_kmeans PRIVATE
 *     CUDA::cudart
 *     OpenMP::OpenMP_CXX
 * )
 *
 * ── Manual compile (Linux, GCC) ──────────────────────────────────────────────
 *
 * nvcc -std=c++17 -arch=sm_89 \
 *      -Xcompiler -fopenmp    \
 *      baseline/openMP_cuda_pinMemory_kmeans.cu \
 *      -o openMP_cuda_pinMemory_kmeans
 *
 * ── Run ──────────────────────────────────────────────────────────────────────
 *
 * ./openMP_cuda_pinMemory_kmeans \
 *     --input ./processed/cleaned_kmeans_input.csv \
 *     --k 4 --threads 4 --seed 42 \
 *     --metrics-out ./experiments/omp_cuda_pinmem_metrics.csv \
 *     --tag omp_cuda_pinmem_t4_k4
 */
