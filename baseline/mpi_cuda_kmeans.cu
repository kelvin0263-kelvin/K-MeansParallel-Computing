// mpi_cuda_kmeans.cu
// Hybrid MPI + CUDA parallel k-means clustering
//
// Parallelization strategy
// ─────────────────────────────────────────────
//  MPI layer (inter-process / inter-node)
//    • Rank 0 reads the full dataset and scatters row-chunks to every rank.
//    • After each GPU kernel, MPI_Allreduce merges the partial centroid sums
//      and counts from all ranks, so every rank recomputes identical centroids.
//    • Convergence is decided by a global MPI_Allreduce(MAX) on max_shift.
//    • After convergence, rank 0 gathers all label chunks and writes outputs.
//
//  CUDA layer (intra-process / per-rank GPU)
//    • Each MPI rank selects GPU = rank % num_gpus  (safe on single-GPU nodes
//      or multi-GPU nodes).
//    • The rank's local row-chunk and the current centroid matrix are kept in
//      device memory throughout the clustering loop.
//    • assign_kernel: one thread per data row.
//        – Loads the centroid matrix into shared memory (fast broadcast).
//        – Finds the nearest centroid for its row.
//        – Writes the label and atomically accumulates the row into the
//          partial-sum and count buffers in device memory.
//    • After the kernel the partial sums/counts are copied to host for
//      MPI_Allreduce, then the updated centroids are pushed back to the GPU.
//
// Limits & notes
// ─────────────────────────────────────────────
//  • k * dims floats must fit in shared memory per block
//    (48 KB default on CC 8.9 → ~12 000 floats → k=100, dims=120 is fine).
//    If exceeded, the fallback path uses global memory only.
//  • Tested against: CUDA 12.1, RTX 4070 Ti (CC 8.9), MSMPI / OpenMPI.
//  • Compile:  mpicxx -std=c++17 ... + nvcc --generate-code arch=compute_89
//    See CMakeLists.txt for the integrated build.

#include <mpi.h>

// CUDA headers
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Standard library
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
//  Error-checking macros
// ═══════════════════════════════════════════════════════════════════════════

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t _err = (call);                                        \
        if (_err != cudaSuccess) {                                              \
            std::ostringstream _oss;                                            \
            _oss << "CUDA error at " << __FILE__ << ':' << __LINE__            \
                 << " — " << cudaGetErrorString(_err);                          \
            throw std::runtime_error(_oss.str());                               \
        }                                                                       \
    } while (0)


// ═══════════════════════════════════════════════════════════════════════════
//  Data structures (identical to baseline / mpi_kmeans)
// ═══════════════════════════════════════════════════════════════════════════

struct Config {
    fs::path     input_csv;
    std::size_t  k = 0;
    std::size_t  max_iter = 100;
    double       tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t  limit = 0;
    std::optional<fs::path> labels_out;
    std::optional<fs::path> centroids_out;
    std::optional<fs::path> metrics_out;
    std::string  tag = "mpi_cuda";
};

struct Dataset {
    std::vector<std::string> feature_names;
    std::vector<float>       values;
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
    int          num_procs = 1;
    int          num_gpus = 0;
    std::string  tag;
};


// ═══════════════════════════════════════════════════════════════════════════
//  CUDA kernel
// ═══════════════════════════════════════════════════════════════════════════

// Maximum shared memory we'll allocate for the centroid tile (bytes).
// 48 KB is the default per-block limit on CC 8.x.
static constexpr std::size_t kMaxSharedBytes = 48 * 1024;

// assign_kernel_smem
//   Each thread processes exactly one data row.
//   The centroid matrix is pre-loaded into shared memory for the block.
//
//   d_data        – local row-chunk, row-major [local_rows × dims]
//   d_centroids   – current centroids          [k × dims]
//   d_labels      – output cluster assignment  [local_rows]
//   d_sums        – partial sums (double)           [k × dims]  (atomic)
//   d_counts      – partial counts (unsigned long long) [k]      (atomic)
//   d_inertia     – partial inertia (double)          [1]        (atomic)
//   local_rows, dims, k
//
__global__ void assign_kernel_smem(
    const float* __restrict__ d_data,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    double* __restrict__ d_sums,
    unsigned long long* __restrict__ d_counts,
    double* __restrict__ d_inertia,
    int  local_rows,
    int  dims,
    int  k
) {
    // ── Load centroids into shared memory ────────────────────────────────────
    extern __shared__ float s_centroids[];   // k * dims floats

    const int tid_block = threadIdx.x;
    const int block_sz = blockDim.x;
    const int total_centroid_elems = k * dims;

    for (int i = tid_block; i < total_centroid_elems; i += block_sz)
        s_centroids[i] = d_centroids[i];
    __syncthreads();

    // ── Each thread handles one row ──────────────────────────────────────────
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= local_rows) return;

    const float* row_ptr = d_data + row * dims;

    int    best_cluster = 0;
    double best_dist = 1e300;

    for (int c = 0; c < k; ++c) {
        const float* cen_ptr = s_centroids + c * dims;
        double dist = 0.0;
        for (int d = 0; d < dims; ++d) {
            const double diff = static_cast<double>(row_ptr[d]) -
                static_cast<double>(cen_ptr[d]);
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_cluster = c;
        }
    }

    d_labels[row] = best_cluster;

    // ── Accumulate into global partial buffers (atomic) ──────────────────────
    double* sum_ptr = d_sums + best_cluster * dims;
    for (int d = 0; d < dims; ++d)
        atomicAdd(&sum_ptr[d], static_cast<double>(row_ptr[d]));

    atomicAdd(&d_counts[best_cluster], 1ULL);
    atomicAdd(d_inertia, best_dist);
}

// Fallback kernel: centroids in global memory (when k*dims > shared limit).
__global__ void assign_kernel_global(
    const float* __restrict__ d_data,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    double* __restrict__ d_sums,
    unsigned long long* __restrict__ d_counts,
    double* __restrict__ d_inertia,
    int  local_rows,
    int  dims,
    int  k
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= local_rows) return;

    const float* row_ptr = d_data + row * dims;

    int    best_cluster = 0;
    double best_dist = 1e300;

    for (int c = 0; c < k; ++c) {
        const float* cen_ptr = d_centroids + c * dims;
        double dist = 0.0;
        for (int d = 0; d < dims; ++d) {
            const double diff = static_cast<double>(row_ptr[d]) -
                static_cast<double>(cen_ptr[d]);
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_cluster = c;
        }
    }

    d_labels[row] = best_cluster;

    double* sum_ptr = d_sums + best_cluster * dims;
    for (int d = 0; d < dims; ++d)
        atomicAdd(&sum_ptr[d], static_cast<double>(row_ptr[d]));

    atomicAdd(&d_counts[best_cluster], 1ULL);
    atomicAdd(d_inertia, best_dist);
}


// ═══════════════════════════════════════════════════════════════════════════
//  Host utility functions
// ═══════════════════════════════════════════════════════════════════════════

namespace {

    std::vector<std::string> parse_csv_line(const std::string& line) {
        std::vector<std::string> fields;
        std::string current;
        bool in_quotes = false;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const char ch = line[i];
            if (ch == '"') {
                if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                    current.push_back('"'); ++i;
                }
                else {
                    in_quotes = !in_quotes;
                }
            }
            else if (ch == ',' && !in_quotes) {
                fields.push_back(current); current.clear();
            }
            else {
                current.push_back(ch);
            }
        }
        fields.push_back(current);
        return fields;
    }

    [[noreturn]] void usage_error(const std::string& message) {
        std::ostringstream oss;
        oss << "Error: " << message << "\n\n"
            << "Usage:\n"
            << "  mpiexec -n <procs> mpi_cuda_kmeans --input <csv> --k <clusters> [options]\n\n"
            << "Options:\n"
            << "  --max-iter <int>       Default: 100\n"
            << "  --tol <float>          Default: 1e-4\n"
            << "  --seed <int>           Default: 42\n"
            << "  --limit <rows>         Load only the first N rows. 0 = full dataset.\n"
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
            auto require_value = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) usage_error("Missing value for " + flag);
                return argv[++i];
                };
            if (arg == "--input")         cfg.input_csv = require_value(arg);
            else if (arg == "--k")             cfg.k = static_cast<std::size_t>(std::stoull(require_value(arg)));
            else if (arg == "--max-iter")      cfg.max_iter = static_cast<std::size_t>(std::stoull(require_value(arg)));
            else if (arg == "--tol")           cfg.tolerance = std::stod(require_value(arg));
            else if (arg == "--seed")          cfg.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
            else if (arg == "--limit")         cfg.limit = static_cast<std::size_t>(std::stoull(require_value(arg)));
            else if (arg == "--labels-out")    cfg.labels_out = fs::path(require_value(arg));
            else if (arg == "--centroids-out") cfg.centroids_out = fs::path(require_value(arg));
            else if (arg == "--metrics-out")   cfg.metrics_out = fs::path(require_value(arg));
            else if (arg == "--tag")           cfg.tag = require_value(arg);
            else                               usage_error("Unknown argument: " + arg);
        }
        if (cfg.input_csv.empty()) usage_error("--input is required");
        if (cfg.k == 0)            usage_error("--k must be greater than zero");
        return cfg;
    }

    std::string csv_escape(const std::string& value) {
        if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
        std::string esc = "\"";
        for (char ch : value) { if (ch == '"') esc += "\"\""; else esc.push_back(ch); }
        esc.push_back('"');
        return esc;
    }

    // Rank-0 only.
    Dataset load_dataset(const fs::path& path, std::size_t limit) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("Failed to open: " + path.string());

        std::string header_line;
        if (!std::getline(file, header_line))
            throw std::runtime_error("Input file is empty: " + path.string());
        if (!header_line.empty() && header_line.back() == '\r') header_line.pop_back();

        Dataset ds;
        ds.feature_names = parse_csv_line(header_line);
        ds.cols = ds.feature_names.size();
        if (ds.cols == 0) throw std::runtime_error("No columns: " + path.string());
        if (limit > 0) ds.values.reserve(limit * ds.cols);

        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const auto fields = parse_csv_line(line);
            if (fields.size() != ds.cols) {
                std::ostringstream oss;
                oss << "Malformed row " << (ds.rows + 2)
                    << ": expected " << ds.cols << " cols, got " << fields.size();
                throw std::runtime_error(oss.str());
            }
            for (const auto& f : fields) ds.values.push_back(std::stof(f));
            ++ds.rows;
            if (limit > 0 && ds.rows >= limit) break;
        }
        if (ds.rows == 0) throw std::runtime_error("No data rows loaded");
        return ds;
    }

    void write_labels_csv(const fs::path& path, const std::vector<std::size_t>& labels) {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to open labels file: " + path.string());
        out << "row_index,cluster\n";
        for (std::size_t i = 0; i < labels.size(); ++i)
            out << i << ',' << labels[i] << '\n';
    }

    void write_centroids_csv(
        const fs::path& path,
        const std::vector<std::string>& feature_names,
        const std::vector<float>& centroids,
        std::size_t k
    ) {
        const std::size_t dims = feature_names.size();
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to open centroids file: " + path.string());
        out << "cluster";
        for (const auto& n : feature_names) out << ',' << csv_escape(n);
        out << '\n' << std::fixed << std::setprecision(6);
        for (std::size_t c = 0; c < k; ++c) {
            out << c;
            for (std::size_t d = 0; d < dims; ++d)
                out << ',' << centroids[c * dims + d];
            out << '\n';
        }
    }

    void append_metrics_csv(const fs::path& path, const RunMetrics& m) {
        const bool hdr = !fs::exists(path) || fs::file_size(path) == 0;
        std::ofstream out(path, std::ios::app);
        if (!out) throw std::runtime_error("Failed to open metrics file: " + path.string());
        if (hdr)
            out << "tag,rows,cols,k,max_iter,tolerance,seed,limit,"
            "iterations,converged,inertia,load_ms,clustering_ms,total_ms,"
            "num_procs,num_gpus\n";
        out << csv_escape(m.tag) << ','
            << m.rows << ',' << m.cols << ',' << m.k << ','
            << m.max_iter << ',' << m.tolerance << ',' << m.seed << ','
            << m.limit << ',' << m.iterations << ','
            << (m.converged ? 1 : 0) << ','
            << std::fixed << std::setprecision(6)
            << m.inertia << ','
            << m.load_ms << ','
            << m.clustering_ms << ','
            << m.total_ms << ','
            << m.num_procs << ','
            << m.num_gpus << '\n';
    }

}  // namespace


// ═══════════════════════════════════════════════════════════════════════════
//  MPI + CUDA k-means
// ═══════════════════════════════════════════════════════════════════════════

KMeansResult run_kmeans_mpi_cuda(
    const Dataset& full_dataset,   // populated on rank 0, empty on others
    const Config& config,
    int            rank,
    int            num_procs
) {
    // ── 1. Broadcast global dimensions ────────────────────────────────────────
    long long dims_buf[2] = {
        static_cast<long long>(full_dataset.rows),
        static_cast<long long>(full_dataset.cols)
    };
    MPI_Bcast(dims_buf, 2, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    const int total_rows = static_cast<int>(dims_buf[0]);
    const int dims = static_cast<int>(dims_buf[1]);
    const int k = static_cast<int>(config.k);

    if (static_cast<std::size_t>(total_rows) < config.k)
        throw std::runtime_error("k cannot be larger than the number of rows");

    // ── 2. Scatterv layout ────────────────────────────────────────────────────
    std::vector<int> sendcounts(num_procs), displs(num_procs);
    {
        const int base = total_rows / num_procs;
        const int extra = total_rows % num_procs;
        int offset = 0;
        for (int r = 0; r < num_procs; ++r) {
            const int rows_r = base + (r < extra ? 1 : 0);
            sendcounts[r] = rows_r * dims;
            displs[r] = offset;
            offset += sendcounts[r];
        }
    }

    const int local_floats = sendcounts[rank];
    const int local_rows = local_floats / dims;

    std::vector<float> local_data(static_cast<std::size_t>(local_floats));
    MPI_Scatterv(
        rank == 0 ? full_dataset.values.data() : nullptr,
        sendcounts.data(), displs.data(), MPI_FLOAT,
        local_data.data(), local_floats, MPI_FLOAT,
        0, MPI_COMM_WORLD
    );

    // ── 3. Select GPU (rank % num_gpus) ──────────────────────────────────────
    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    if (num_gpus == 0)
        throw std::runtime_error("No CUDA-capable GPUs found on this host");
    const int gpu_id = rank % num_gpus;
    CUDA_CHECK(cudaSetDevice(gpu_id));

    // ── 4. Allocate device memory ─────────────────────────────────────────────
    float* d_data = nullptr;
    float* d_centroids = nullptr;
    int* d_labels = nullptr;
    double* d_sums = nullptr;
    unsigned long long* d_counts = nullptr;
    double* d_inertia = nullptr;

    const std::size_t data_bytes = static_cast<std::size_t>(local_rows) * static_cast<std::size_t>(dims) * sizeof(float);
    const std::size_t centroid_floats = static_cast<std::size_t>(k) * static_cast<std::size_t>(dims);
    const std::size_t sums_bytes = centroid_floats * sizeof(double);
    const std::size_t counts_bytes = static_cast<std::size_t>(k) * sizeof(unsigned long long);

    CUDA_CHECK(cudaMalloc(&d_data, data_bytes));
    CUDA_CHECK(cudaMalloc(&d_centroids, centroid_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, static_cast<std::size_t>(local_rows) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sums, sums_bytes));
    CUDA_CHECK(cudaMalloc(&d_counts, counts_bytes));
    CUDA_CHECK(cudaMalloc(&d_inertia, sizeof(double)));

    // Upload local data (stays on GPU for the full clustering loop).
    CUDA_CHECK(cudaMemcpy(d_data, local_data.data(), data_bytes, cudaMemcpyHostToDevice));

    // ── 5. Centroid initialisation (rank 0 picks seeds, then broadcasts) ─────
    std::vector<float> h_centroids(centroid_floats, 0.0f);
    if (rank == 0) {
        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<std::size_t> dist(
            0, static_cast<std::size_t>(total_rows) - 1);
        std::unordered_set<std::size_t> chosen;
        chosen.reserve(static_cast<std::size_t>(k));
        for (int c = 0; c < k; ++c) {
            std::size_t row_idx = dist(rng);
            while (!chosen.insert(row_idx).second) row_idx = dist(rng);
            std::copy_n(
                full_dataset.values.begin() +
                static_cast<std::ptrdiff_t>(row_idx * static_cast<std::size_t>(dims)),
                static_cast<std::size_t>(dims),
                h_centroids.begin() +
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(c) * static_cast<std::size_t>(dims))
            );
        }
    }
    MPI_Bcast(h_centroids.data(), static_cast<int>(centroid_floats), MPI_FLOAT,
        0, MPI_COMM_WORLD);

    // Upload centroids to GPU.
    CUDA_CHECK(cudaMemcpy(d_centroids, h_centroids.data(),
        centroid_floats * sizeof(float), cudaMemcpyHostToDevice));

    // ── 6. Kernel launch parameters ───────────────────────────────────────────
    const int BLOCK = 256;
    const int GRID = (local_rows + BLOCK - 1) / BLOCK;

    // Decide whether the centroid tile fits in shared memory.
    const std::size_t smem_needed = centroid_floats * sizeof(float);
    const bool use_smem = (smem_needed <= kMaxSharedBytes);

    // ── 7. Host-side reduction buffers ────────────────────────────────────────
    std::vector<double>             h_local_sums(centroid_floats, 0.0);
    std::vector<double>             h_global_sums(centroid_floats, 0.0);
    std::vector<unsigned long long> h_local_counts(static_cast<std::size_t>(k), 0ULL);
    std::vector<unsigned long long> h_global_counts(static_cast<std::size_t>(k), 0ULL);

    KMeansResult result;

    // ── 8. Main iteration loop ────────────────────────────────────────────────
    for (std::size_t iter = 0; iter < config.max_iter; ++iter) {

        // Zero GPU accumulation buffers.
        CUDA_CHECK(cudaMemset(d_sums, 0, sums_bytes));
        CUDA_CHECK(cudaMemset(d_counts, 0, counts_bytes));
        CUDA_CHECK(cudaMemset(d_inertia, 0, sizeof(double)));

        // ── 8a. GPU assignment + partial accumulation ─────────────────────────
        if (use_smem) {
            assign_kernel_smem << <GRID, BLOCK, smem_needed >> > (
                d_data, d_centroids, d_labels,
                d_sums, d_counts, d_inertia,
                local_rows, dims, k
                );
        }
        else {
            assign_kernel_global << <GRID, BLOCK >> > (
                d_data, d_centroids, d_labels,
                d_sums, d_counts, d_inertia,
                local_rows, dims, k
                );
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // ── 8b. Copy partial results to host ──────────────────────────────────
        CUDA_CHECK(cudaMemcpy(h_local_sums.data(), d_sums,
            sums_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_local_counts.data(), d_counts,
            counts_bytes, cudaMemcpyDeviceToHost));
        double h_local_inertia = 0.0;
        CUDA_CHECK(cudaMemcpy(&h_local_inertia, d_inertia,
            sizeof(double), cudaMemcpyDeviceToHost));

        // ── 8c. MPI reduce across all ranks ───────────────────────────────────
        MPI_Allreduce(h_local_sums.data(), h_global_sums.data(),
            static_cast<int>(centroid_floats), MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(h_local_counts.data(), h_global_counts.data(),
            k, MPI_UNSIGNED_LONG_LONG,
            MPI_SUM, MPI_COMM_WORLD);
        double h_global_inertia = 0.0;
        MPI_Allreduce(&h_local_inertia, &h_global_inertia, 1, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD);

        // ── 8d. Compute new centroids (on host; then push to GPU) ─────────────
        double max_shift_sq = 0.0;
        for (int c = 0; c < k; ++c) {
            const unsigned long long cnt = h_global_counts[static_cast<std::size_t>(c)];
            const std::size_t c_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(dims);
            if (cnt == 0) {
                // Keep old centroid (already in h_centroids).
            }
            else {
                const double inv = 1.0 / static_cast<double>(cnt);
                double shift_sq = 0.0;
                for (int d = 0; d < dims; ++d) {
                    const double new_val =
                        h_global_sums[c_off + static_cast<std::size_t>(d)] * inv;
                    const double diff =
                        new_val - static_cast<double>(h_centroids[c_off + static_cast<std::size_t>(d)]);
                    shift_sq += diff * diff;
                    h_centroids[c_off + static_cast<std::size_t>(d)] = static_cast<float>(new_val);
                }
                if (shift_sq > max_shift_sq) max_shift_sq = shift_sq;
            }
        }

        // Convergence: all ranks already agree on h_global_sums / h_global_counts,
        // so max_shift_sq is identical on every rank. Still use Allreduce(MAX)
        // to guard against any floating-point deviation across hosts.
        double global_max_shift_sq = 0.0;
        MPI_Allreduce(&max_shift_sq, &global_max_shift_sq, 1, MPI_DOUBLE,
            MPI_MAX, MPI_COMM_WORLD);

        // Push updated centroids back to GPU.
        CUDA_CHECK(cudaMemcpy(d_centroids, h_centroids.data(),
            centroid_floats * sizeof(float), cudaMemcpyHostToDevice));

        result.iterations = iter + 1;
        result.inertia = h_global_inertia;

        if (std::sqrt(global_max_shift_sq) <= config.tolerance) {
            result.converged = true;
            break;
        }
    }

    // ── 9. Gather labels on rank 0 ─────────────────────────────────────────────
    // Copy GPU labels → host.
    std::vector<int> h_local_labels_int(static_cast<std::size_t>(local_rows));
    CUDA_CHECK(cudaMemcpy(h_local_labels_int.data(), d_labels,
        static_cast<std::size_t>(local_rows) * sizeof(int),
        cudaMemcpyDeviceToHost));

    // Gatherv counts/displs are in units of rows (not floats).
    std::vector<int> label_counts(num_procs), label_displs(num_procs);
    {
        const int base = total_rows / num_procs;
        const int extra = total_rows % num_procs;
        int offset = 0;
        for (int r = 0; r < num_procs; ++r) {
            label_counts[r] = base + (r < extra ? 1 : 0);
            label_displs[r] = offset;
            offset += label_counts[r];
        }
    }

    std::vector<int> all_labels_int;
    if (rank == 0) all_labels_int.resize(static_cast<std::size_t>(total_rows));

    MPI_Gatherv(
        h_local_labels_int.data(), local_rows, MPI_INT,
        rank == 0 ? all_labels_int.data() : nullptr,
        label_counts.data(), label_displs.data(), MPI_INT,
        0, MPI_COMM_WORLD
    );

    // ── 10. Copy-out results to host (rank 0 only) ─────────────────────────────
    if (rank == 0) {
        result.labels.resize(static_cast<std::size_t>(total_rows));
        for (int i = 0; i < total_rows; ++i)
            result.labels[static_cast<std::size_t>(i)] =
            static_cast<std::size_t>(all_labels_int[static_cast<std::size_t>(i)]);
        result.centroids = h_centroids;
    }

    // ── 11. Free device memory ────────────────────────────────────────────────
    cudaFree(d_data);
    cudaFree(d_centroids);
    cudaFree(d_labels);
    cudaFree(d_sums);
    cudaFree(d_counts);
    cudaFree(d_inertia);

    return result;
}


// ═══════════════════════════════════════════════════════════════════════════
//  main
// ═══════════════════════════════════════════════════════════════════════════

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, num_procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int exit_code = 0;
    try {
        const auto total_start = Clock::now();

        const Config config = parse_args(argc, argv);

        // ── Load (rank 0 only) ────────────────────────────────────────────────
        const auto load_start = Clock::now();
        Dataset dataset;
        if (rank == 0) dataset = load_dataset(config.input_csv, config.limit);
        MPI_Barrier(MPI_COMM_WORLD);
        const auto load_end = Clock::now();

        // ── Run ───────────────────────────────────────────────────────────────
        MPI_Barrier(MPI_COMM_WORLD);
        const auto cluster_start = Clock::now();

        const KMeansResult result =
            run_kmeans_mpi_cuda(dataset, config, rank, num_procs);

        MPI_Barrier(MPI_COMM_WORLD);
        const auto cluster_end = Clock::now();
        const auto total_end = Clock::now();

        // ── Output (rank 0 only) ──────────────────────────────────────────────
        if (rank == 0) {
            int num_gpus = 0;
            cudaGetDeviceCount(&num_gpus);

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
                num_procs,
                num_gpus,
                config.tag,
            };

            if (config.labels_out)
                write_labels_csv(*config.labels_out, result.labels);
            if (config.centroids_out)
                write_centroids_csv(*config.centroids_out,
                    dataset.feature_names,
                    result.centroids, config.k);
            if (config.metrics_out)
                append_metrics_csv(*config.metrics_out, metrics);

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "MPI+CUDA k-means completed\n";
            std::cout << "MPI processes:  " << num_procs << '\n';
            std::cout << "GPUs visible:   " << num_gpus << '\n';
            std::cout << "Input:          " << config.input_csv.string() << '\n';
            std::cout << "Rows:           " << dataset.rows << '\n';
            std::cout << "Features:       " << dataset.cols << '\n';
            std::cout << "k:              " << config.k << '\n';
            std::cout << "Iterations:     " << result.iterations
                << (result.converged ? " (converged)" : " (hit max_iter)") << '\n';
            std::cout << "Inertia:        " << result.inertia << '\n';
            std::cout << "Load time:      " << metrics.load_ms << " ms\n";
            std::cout << "Cluster time:   " << metrics.clustering_ms << " ms\n";
            std::cout << "Total time:     " << metrics.total_ms << " ms\n";
        }

    }
    catch (const std::exception& ex) {
        if (rank == 0) std::cerr << ex.what() << '\n';
        exit_code = 1;
    }

    MPI_Finalize();
    return exit_code;
}
