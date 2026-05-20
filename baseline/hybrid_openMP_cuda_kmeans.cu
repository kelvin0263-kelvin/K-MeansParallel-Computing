
#include <omp.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;


// ///////////////////////////////////////////////////////////////////////////
//  CUDA error-checking macro
// ///////////////////////////////////////////////////////////////////////////

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t _e = (call);                                          \
        if (_e != cudaSuccess) {                                                \
            std::ostringstream _os;                                             \
            _os << "CUDA error at " << __FILE__ << ':' << __LINE__             \
                << " - " << cudaGetErrorString(_e);                             \
            throw std::runtime_error(_os.str());                                \
        }                                                                       \
    } while (0)


// ///////////////////////////////////////////////////////////////////////////
//  Data structures
// ///////////////////////////////////////////////////////////////////////////

struct Config {
    fs::path     input_csv;
    std::size_t  k = 0;
    std::size_t  max_iter = 100;
    double       tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t  limit = 0;
    int          threads = 0;          // 0 ? auto-detect (= num_gpus)
    int          read_threads = 0;     // 0 ? auto-detect (= CPU concurrency)
    int          write_threads = 0;    // 0 ? default to --threads / num_gpus
    int          block_size = 256;
    bool         no_cache = false;
    std::string  kernel = "auto";
    std::optional<fs::path> clustered_out;
    std::string  cluster_column;
};

struct Dataset {
    std::vector<std::string> feature_names;
    std::vector<float>       values;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct LoadedDataset {
    Dataset      dataset;
    bool         used_binary_cache = false;
    bool         cache_disabled = false;
    fs::path     cache_path;
    int          read_threads_used = 1;
};

struct KMeansResult {
    std::vector<float>       centroids;
    std::vector<std::size_t> labels;
    double      inertia = 0.0;
    std::size_t iterations = 0;
    bool        converged = false;
    double      clustering_ms = 0.0;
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
    double       write_ms = 0.0;
    double       total_ms = 0.0;
    int          num_threads = 1;
    int          num_gpus = 0;
};


// ///////////////////////////////////////////////////////////////////////////
//  CUDA kernels
// ///////////////////////////////////////////////////////////////////////////

using AccumType = float;

__device__ inline void atomicMaxNonNegativeFloat(AccumType* address, AccumType value) {
    auto* address_as_ui = reinterpret_cast<unsigned int*>(address);
    unsigned int old = *address_as_ui;
    const unsigned int value_ui = __float_as_uint(value);

    while (old < value_ui) {
        const unsigned int assumed = old;
        old = atomicCAS(address_as_ui, assumed, value_ui);
        if (old == assumed) {
            break;
        }
    }
}

__global__ void assign_kernel_global(
    const float* __restrict__ d_data,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    AccumType* __restrict__ d_sums,
    unsigned long long* __restrict__ d_counts,
    AccumType* __restrict__ d_inertia,
    int local_rows, int dims, int k
) {
    for (int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        row < local_rows;
        row += static_cast<int>(blockDim.x * gridDim.x)) {
        const float* rp = d_data + row * dims;
        int best_c = 0;
        float best_d = FLT_MAX;

        for (int c = 0; c < k; ++c) {
            const float* cp = d_centroids + c * dims;
            float dist = 0.0f;
            for (int d = 0; d < dims; ++d) {
                const float diff = rp[d] - cp[d];
                dist += diff * diff;
            }
            if (dist < best_d) {
                best_d = dist;
                best_c = c;
            }
        }

        d_labels[row] = best_c;
        AccumType* sp = d_sums + best_c * dims;
        for (int d = 0; d < dims; ++d)
            atomicAdd(&sp[d], static_cast<AccumType>(rp[d]));
        atomicAdd(&d_counts[best_c], 1ULL);
        atomicAdd(d_inertia, static_cast<AccumType>(best_d));
    }
}

__global__ void assign_kernel_smem(
    const float* __restrict__ d_data,
    const float* __restrict__ d_centroids,
    int* __restrict__ d_labels,
    AccumType* __restrict__ d_sums,
    unsigned long long* __restrict__ d_counts,
    AccumType* __restrict__ d_inertia,
    int local_rows, int dims, int k
) {
    extern __shared__ unsigned char shared[];
    float* s_centroids = reinterpret_cast<float*>(shared);
    AccumType* s_sums = reinterpret_cast<AccumType*>(
        s_centroids + static_cast<std::size_t>(k) * static_cast<std::size_t>(dims));
    unsigned int* s_counts = reinterpret_cast<unsigned int*>(
        s_sums + static_cast<std::size_t>(k) * static_cast<std::size_t>(dims));
    AccumType* s_inertia = reinterpret_cast<AccumType*>(s_counts + k);

    const int tid = static_cast<int>(threadIdx.x);
    const int bsz = static_cast<int>(blockDim.x);
    const int total = k * dims;

    for (int i = tid; i < total; i += bsz) {
        s_centroids[i] = d_centroids[i];
        s_sums[i] = 0.0f;
    }
    for (int i = tid; i < k; i += bsz)
        s_counts[i] = 0U;
    if (tid == 0)
        *s_inertia = 0.0f;
    __syncthreads();

    for (int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        row < local_rows;
        row += static_cast<int>(blockDim.x * gridDim.x)) {
        const float* rp = d_data + row * dims;
        int best_c = 0;
        float best_d = FLT_MAX;

        for (int c = 0; c < k; ++c) {
            const float* cp = s_centroids + c * dims;
            float dist = 0.0f;
            for (int d = 0; d < dims; ++d) {
                const float diff = rp[d] - cp[d];
                dist += diff * diff;
            }
            if (dist < best_d) {
                best_d = dist;
                best_c = c;
            }
        }

        d_labels[row] = best_c;
        AccumType* sp = s_sums + best_c * dims;
        for (int d = 0; d < dims; ++d)
            atomicAdd(&sp[d], static_cast<AccumType>(rp[d]));
        atomicAdd(&s_counts[best_c], 1U);
        atomicAdd(s_inertia, static_cast<AccumType>(best_d));
    }
    __syncthreads();

    for (int i = tid; i < total; i += bsz) {
        if (s_sums[i] != 0.0f)
            atomicAdd(&d_sums[i], s_sums[i]);
    }
    for (int i = tid; i < k; i += bsz) {
        if (s_counts[i] != 0U)
            atomicAdd(&d_counts[i], static_cast<unsigned long long>(s_counts[i]));
    }
    if (tid == 0 && *s_inertia != 0.0f)
        atomicAdd(d_inertia, *s_inertia);
}

__global__ void update_centroids_and_shift_kernel(
    const AccumType* __restrict__ d_sums,
    const unsigned long long* __restrict__ d_counts,
    float* __restrict__ d_centroids,
    AccumType* __restrict__ d_max_shift_sq,
    int dims,
    int k
) {
    for (int cluster = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        cluster < k;
        cluster += static_cast<int>(blockDim.x * gridDim.x)) {
        const auto count = d_counts[cluster];
        if (count == 0ULL) {
            continue;
        }

        const std::size_t offset =
            static_cast<std::size_t>(cluster) * static_cast<std::size_t>(dims);
        const AccumType inv = 1.0f / static_cast<AccumType>(count);
        AccumType shift_sq = 0.0f;

        for (int d = 0; d < dims; ++d) {
            const std::size_t idx = offset + static_cast<std::size_t>(d);
            const AccumType next = d_sums[idx] * inv;
            const AccumType diff = next - d_centroids[idx];
            shift_sq += diff * diff;
            d_centroids[idx] = next;
        }

        atomicMaxNonNegativeFloat(d_max_shift_sq, shift_sq);
    }
}


enum class KernelVariant {
    global_mem,
    smem,
};

struct KernelSelection {
    KernelVariant variant = KernelVariant::global_mem;
    std::size_t dynamic_smem_bytes = 0;
    std::size_t shared_mem_limit = 0;
    std::size_t shared_mem_optin_limit = 0;
};

const char* kernel_variant_name(KernelVariant variant) {
    switch (variant) {
    case KernelVariant::smem:
        return "smem";
    case KernelVariant::global_mem:
    default:
        return "global";
    }
}

std::optional<KernelVariant> parse_requested_kernel(std::string_view kernel_name) {
    if (kernel_name == "auto") return std::nullopt;
    if (kernel_name == "smem") return KernelVariant::smem;
    if (kernel_name == "global") return KernelVariant::global_mem;

    std::ostringstream oss;
    oss << "Invalid --kernel value: " << kernel_name
        << " (expected auto, smem, or global)";
    throw std::runtime_error(oss.str());
}

bool try_set_dynamic_shared_memory_for_smem(std::size_t bytes) {
    return cudaFuncSetAttribute(
        assign_kernel_smem,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(bytes)
    ) == cudaSuccess;
}

KernelSelection select_kernel_variant_for_device(
    int gpu_id,
    std::optional<KernelVariant> requested_variant,
    std::size_t smem_bytes
) {
    int shared_mem_limit = 0;
    int shared_mem_optin_limit = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(
        &shared_mem_limit,
        cudaDevAttrMaxSharedMemoryPerBlock,
        gpu_id));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &shared_mem_optin_limit,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        gpu_id));

    KernelSelection selection;
    selection.shared_mem_limit = static_cast<std::size_t>(std::max(0, shared_mem_limit));
    selection.shared_mem_optin_limit = static_cast<std::size_t>(
        std::max(shared_mem_limit, shared_mem_optin_limit));

    const auto try_variant = [&](KernelVariant variant) -> bool {
        switch (variant) {
        case KernelVariant::smem:
            if (smem_bytes <= selection.shared_mem_limit) {
                selection.variant = KernelVariant::smem;
                selection.dynamic_smem_bytes = smem_bytes;
                return true;
            }
            if (smem_bytes <= selection.shared_mem_optin_limit
                && try_set_dynamic_shared_memory_for_smem(smem_bytes)) {
                selection.variant = KernelVariant::smem;
                selection.dynamic_smem_bytes = smem_bytes;
                return true;
            }
            return false;

        case KernelVariant::global_mem:
            selection.variant = KernelVariant::global_mem;
            selection.dynamic_smem_bytes = 0;
            return true;
        }

        return false;
        };

    if (requested_variant.has_value()) {
        if (try_variant(*requested_variant))
            return selection;

        std::ostringstream oss;
        oss << "Requested --kernel " << kernel_variant_name(*requested_variant)
            << " is not supported on GPU " << gpu_id
            << " for this problem shape";
        throw std::runtime_error(oss.str());
    }

    if (try_variant(KernelVariant::smem)) return selection;
    try_variant(KernelVariant::global_mem);
    return selection;
}


// ???????????????????????????????????????????????????????????????????????????
//  Host utility functions
// ???????????????????????????????????????????????????????????????????????????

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
            << "  hybrid_openMP_cuda_kmeans --input <csv> --k <clusters> [options]\n\n"
            << "Options:\n"
            << "  --max-iter <int>       Default: 100\n"
            << "  --tol <float>          Default: 1e-4\n"
            << "  --seed <int>           Default: 42\n"
            << "  --limit <rows>         Load only first N rows. 0 = full dataset.\n"
            << "  --threads <int>        OpenMP threads (default: num GPUs).\n"
            << "  --read-threads <int>   CSV parse threads (default: CPU concurrency).\n"
            << "  --write-threads <int>  Output format threads (default: --threads).\n"
            << "  --block-size <int>     CUDA block size (default: 256).\n"
            << "  --no-cache             Force CSV parsing; do not read or write binary cache.\n"
            << "  --kernel <name>        auto | smem | global\n"
            << "  --clustered-out <csv>  Shared output CSV that stores cluster columns.\n"
            << "  --cluster-column <n>   Column name written into the shared output CSV.\n";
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
            else if (arg == "--read-threads")  cfg.read_threads = std::stoi(req(arg));
            else if (arg == "--write-threads") cfg.write_threads = std::stoi(req(arg));
            else if (arg == "--block-size")    cfg.block_size = std::stoi(req(arg));
            else if (arg == "--no-cache")      cfg.no_cache = true;
            else if (arg == "--kernel")        cfg.kernel = req(arg);
            else if (arg == "--clustered-out") cfg.clustered_out = fs::path(req(arg));
            else if (arg == "--cluster-column") cfg.cluster_column = req(arg);
            else                               usage_error("Unknown argument: " + arg);
        }
        if (cfg.input_csv.empty()) usage_error("--input is required");
        if (cfg.k == 0)            usage_error("--k must be greater than zero");
        if (cfg.read_threads < 0)  usage_error("--read-threads must be zero or greater");
        if (cfg.write_threads < 0) usage_error("--write-threads must be zero or greater");
        if (cfg.block_size <= 0)   usage_error("--block-size must be greater than zero");
        (void)parse_requested_kernel(cfg.kernel);
        return cfg;
    }

    struct DatasetCacheHeader {
        char         magic[8];
        std::uint32_t version = 1;
        std::uint64_t rows = 0;
        std::uint64_t cols = 0;
        std::uint64_t source_size = 0;
        std::int64_t  source_mtime = 0;
    };

    constexpr char kDatasetCacheMagic[8] = { 'K', 'M', 'D', 'A', 'T', 'A', '1', '\0' };

    template <typename T>
    void write_binary(std::ofstream& out, const T& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
        if (!out) throw std::runtime_error("Failed writing binary cache");
    }

    template <typename T>
    T read_binary(std::ifstream& in) {
        T value{};
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        if (!in) throw std::runtime_error("Failed reading binary cache");
        return value;
    }

    std::int64_t file_mtime_token(const fs::path& path) {
        return static_cast<std::int64_t>(fs::last_write_time(path).time_since_epoch().count());
    }

    int resolve_read_threads(int configured) {
        if (configured > 0) return configured;
        const unsigned int hc = std::thread::hardware_concurrency();
        return (hc > 0) ? static_cast<int>(hc) : 1;
    }

    fs::path dataset_cache_path(const fs::path& csv_path, std::size_t limit) {
        std::ostringstream name;
        name << csv_path.filename().string();
        if (limit > 0) name << ".limit_" << limit;
        name << ".kmeans_cache.bin";
        return csv_path.parent_path() / name.str();
    }

    std::string_view trim_ascii(std::string_view sv) {
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())))
            sv.remove_prefix(1);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())))
            sv.remove_suffix(1);
        return sv;
    }

    void parse_numeric_row(std::string_view line,
        float* dst,
        std::size_t cols,
        std::size_t row_number) {
        if (line.find('"') != std::string_view::npos) {
            const auto fields = parse_csv_line(std::string(line));
            if (fields.size() != cols) {
                std::ostringstream oss;
                oss << "Malformed row " << row_number
                    << ": expected " << cols << " cols, got " << fields.size();
                throw std::runtime_error(oss.str());
            }
            for (std::size_t c = 0; c < cols; ++c)
                dst[c] = std::stof(fields[c]);
            return;
        }

        std::size_t col = 0;
        std::size_t start = 0;
        while (start <= line.size()) {
            const std::size_t end = line.find(',', start);
            const bool last = (end == std::string_view::npos);
            const std::size_t field_end = last ? line.size() : end;
            if (col >= cols) {
                std::ostringstream oss;
                oss << "Malformed row " << row_number << ": too many columns";
                throw std::runtime_error(oss.str());
            }

            const std::string_view field = trim_ascii(line.substr(start, field_end - start));
            if (field.empty()) {
                std::ostringstream oss;
                oss << "Malformed row " << row_number << ": empty numeric field";
                throw std::runtime_error(oss.str());
            }

            float value = 0.0f;
            const char* begin = field.data();
            const char* finish = field.data() + field.size();
            const auto [ptr, ec] = std::from_chars(begin, finish, value);
            if (ec != std::errc{} || ptr != finish) {
                std::ostringstream oss;
                oss << "Malformed row " << row_number
                    << ", column " << (col + 1)
                    << ": invalid float '" << std::string(field) << "'";
                throw std::runtime_error(oss.str());
            }

            dst[col++] = value;
            if (last) break;
            start = end + 1;
        }

        if (col != cols) {
            std::ostringstream oss;
            oss << "Malformed row " << row_number
                << ": expected " << cols << " cols, got " << col;
            throw std::runtime_error(oss.str());
        }
    }

    void save_dataset_cache(const fs::path& cache_path,
        const fs::path& source_csv,
        const Dataset& ds) {
        std::ofstream out(cache_path, std::ios::binary | std::ios::trunc);
        if (!out) return;

        DatasetCacheHeader hdr{};
        std::memcpy(hdr.magic, kDatasetCacheMagic, sizeof(hdr.magic));
        hdr.version = 1;
        hdr.rows = static_cast<std::uint64_t>(ds.rows);
        hdr.cols = static_cast<std::uint64_t>(ds.cols);
        hdr.source_size = static_cast<std::uint64_t>(fs::file_size(source_csv));
        hdr.source_mtime = file_mtime_token(source_csv);
        write_binary(out, hdr);

        const std::uint64_t feature_count =
            static_cast<std::uint64_t>(ds.feature_names.size());
        write_binary(out, feature_count);
        for (const auto& name : ds.feature_names) {
            const std::uint64_t len = static_cast<std::uint64_t>(name.size());
            write_binary(out, len);
            out.write(name.data(), static_cast<std::streamsize>(len));
            if (!out) throw std::runtime_error("Failed writing binary cache");
        }

        out.write(reinterpret_cast<const char*>(ds.values.data()),
            static_cast<std::streamsize>(ds.values.size() * sizeof(float)));
        if (!out) throw std::runtime_error("Failed writing binary cache");
    }

    bool try_load_dataset_cache(const fs::path& cache_path,
        const fs::path& source_csv,
        Dataset& ds) {
        if (!fs::exists(cache_path)) return false;

        try {
            std::ifstream in(cache_path, std::ios::binary);
            if (!in) return false;

            const DatasetCacheHeader hdr = read_binary<DatasetCacheHeader>(in);
            if (std::memcmp(hdr.magic, kDatasetCacheMagic, sizeof(hdr.magic)) != 0)
                return false;
            if (hdr.version != 1)
                return false;
            if (hdr.source_size != static_cast<std::uint64_t>(fs::file_size(source_csv)))
                return false;
            if (hdr.source_mtime != file_mtime_token(source_csv))
                return false;

            const std::uint64_t feature_count = read_binary<std::uint64_t>(in);
            ds.rows = static_cast<std::size_t>(hdr.rows);
            ds.cols = static_cast<std::size_t>(hdr.cols);
            ds.feature_names.resize(static_cast<std::size_t>(feature_count));
            for (auto& name : ds.feature_names) {
                const std::uint64_t len = read_binary<std::uint64_t>(in);
                name.resize(static_cast<std::size_t>(len));
                in.read(name.data(), static_cast<std::streamsize>(len));
                if (!in) throw std::runtime_error("Failed reading binary cache");
            }

            ds.values.resize(ds.rows * ds.cols);
            in.read(reinterpret_cast<char*>(ds.values.data()),
                static_cast<std::streamsize>(ds.values.size() * sizeof(float)));
            if (!in) throw std::runtime_error("Failed reading binary cache");
            return ds.rows > 0 && ds.cols > 0;
        }
        catch (...) {
            return false;
        }
    }

    Dataset load_dataset_csv_parallel(const fs::path& path,
        std::size_t limit,
        int read_threads_used) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open: " + path.string());

        const std::size_t file_size = static_cast<std::size_t>(fs::file_size(path));
        std::string file_data(file_size, '\0');
        f.read(file_data.data(), static_cast<std::streamsize>(file_size));
        if (!f && file_size > 0)
            throw std::runtime_error("Failed to read: " + path.string());
        if (file_data.empty())
            throw std::runtime_error("Input file is empty: " + path.string());

        const std::size_t header_end = file_data.find('\n');
        const std::size_t header_len = (header_end == std::string::npos)
            ? file_data.size()
            : header_end;
        std::string_view header_view(file_data.data(), header_len);
        if (!header_view.empty() && header_view.back() == '\r')
            header_view.remove_suffix(1);

        Dataset ds;
        ds.feature_names = parse_csv_line(std::string(header_view));
        ds.cols = ds.feature_names.size();
        if (ds.cols == 0) throw std::runtime_error("No columns: " + path.string());

        std::vector<std::pair<std::size_t, std::size_t>> row_ranges;
        const std::size_t reserve_rows = (limit > 0)
            ? limit
            : static_cast<std::size_t>(file_size / std::max<std::size_t>(1, header_view.size()));
        row_ranges.reserve(reserve_rows);

        std::size_t line_start = (header_end == std::string::npos) ? file_data.size() : header_end + 1;
        while (line_start < file_data.size()) {
            std::size_t line_end = file_data.find('\n', line_start);
            if (line_end == std::string::npos) line_end = file_data.size();
            std::size_t trimmed_end = line_end;
            if (trimmed_end > line_start && file_data[trimmed_end - 1] == '\r')
                --trimmed_end;
            if (trimmed_end > line_start)
                row_ranges.emplace_back(line_start, trimmed_end);
            if (limit > 0 && row_ranges.size() >= limit) break;
            line_start = line_end + 1;
        }

        ds.rows = row_ranges.size();
        if (ds.rows == 0) throw std::runtime_error("No data rows loaded");
        ds.values.resize(ds.rows * ds.cols);

        const int workers = std::max(1, std::min(read_threads_used, static_cast<int>(ds.rows)));
        std::atomic<bool> failed{ false };
        std::string error_message;
        // #pragma omp parallel for num_threads(workers) schedule(dynamic, 100)
        // Parse the CSV rows in parallel using OpenMP
#pragma omp parallel for num_threads(workers) schedule(static)
        for (int i = 0; i < static_cast<int>(ds.rows); ++i) {

            // Skip this row if another thread has already failed
            if (failed.load(std::memory_order_relaxed)) continue;
            try {
                // Get the start and end positions of the current row in the file buffer
                const auto [start, end] = row_ranges[static_cast<std::size_t>(i)];
                // Create a view of the current row without copying the string
                const std::string_view line(file_data.data() + start, end - start);
                // Parse the current CSV row into numeric values
                // Store the parsed values into the correct position in ds.values
                parse_numeric_row(
                    line,
                    ds.values.data() + static_cast<std::size_t>(i) * ds.cols,
                    ds.cols,
                    static_cast<std::size_t>(i) + 2
                );
            }
            catch (const std::exception& ex) {
                // Only one thread at a time can enter this block
                // This prevents race conditions when saving the error
#pragma omp critical
                {
                    if (!failed.load(std::memory_order_relaxed)) {
                        failed.store(true, std::memory_order_relaxed);
                        error_message = ex.what();
                    }
                }
            }
        }

        if (failed.load(std::memory_order_relaxed))
            throw std::runtime_error(error_message);

        return ds;
    }

    LoadedDataset load_dataset(const fs::path& path,
        std::size_t limit,
        int configured_read_threads,
        bool disable_cache) {
        LoadedDataset loaded;
        loaded.cache_path = dataset_cache_path(path, limit);
        loaded.cache_disabled = disable_cache;

        // if caching is enabled, first attempt to load from cache; if it fails, parse the CSV and then save the cache for next time
        if (!disable_cache
            && try_load_dataset_cache(loaded.cache_path, path, loaded.dataset)) {
            loaded.used_binary_cache = true;
            loaded.read_threads_used = 0;
            return loaded;
        }

        // if we reach here, either caching is disabled or cache loading failed; in both cases we need to parse the CSV
        // decide how many threads to use for CSV parsing 
        loaded.read_threads_used = resolve_read_threads(configured_read_threads);
        loaded.dataset = load_dataset_csv_parallel(path, limit, loaded.read_threads_used);

        // if caching is enabled, attempt to save the cache for next time
        if (!disable_cache) {
            try {
                save_dataset_cache(loaded.cache_path, path, loaded.dataset);
            }
            catch (...) {
                // Cache creation is a best-effort optimization; parsing already succeeded.
            }
        }
        return loaded;
    }

    fs::path default_clustered_output_path(const Config& config) {
        std::ostringstream name;
        name << "traffic_accidents_clustered_k" << config.k << ".csv";
        return config.input_csv.parent_path() / name.str();
    }

    std::string resolve_cluster_column(const Config& config) {
        if (!config.cluster_column.empty())
            return config.cluster_column;
        return "cluster_omp_cuda";
    }

    void ensure_clustered_csv_exists(const fs::path& input_csv,
        const fs::path& clustered_csv) {
        if (fs::exists(clustered_csv))
            return;
        if (input_csv == clustered_csv)
            return;

        const fs::path parent = clustered_csv.parent_path();
        if (!parent.empty())
            fs::create_directories(parent);

        if (!fs::copy_file(input_csv, clustered_csv, fs::copy_options::overwrite_existing)) {
            throw std::runtime_error(
                "Failed to create clustered CSV from input: " + clustered_csv.string());
        }
    }

    // Write cluster labels into the clustered CSV file as a named column.
    // If the column already exists, it is overridden; otherwise a new column is appended.
    //
    // Fast path: when the column already exists, locate its byte range by
    // counting commas and splice the replacement label directly into the line.
    void write_clustered_csv(
        const fs::path& clustered_path,
        const std::string& column_name,
        const std::vector<std::size_t>& labels,
        int write_threads
    ) {
        std::ifstream fin(clustered_path);
        if (!fin) throw std::runtime_error("Failed to open clustered CSV: " + clustered_path.string());

        std::string header_line;
        if (!std::getline(fin, header_line))
            throw std::runtime_error("Clustered CSV is empty: " + clustered_path.string());
        if (!header_line.empty() && header_line.back() == '\r') header_line.pop_back();

        std::vector<std::string> headers = parse_csv_line(header_line);
        int col_index = -1;
        const int num_cols = static_cast<int>(headers.size());
        for (std::size_t i = 0; i < headers.size(); ++i) {
            if (headers[i] == column_name) { col_index = static_cast<int>(i); break; }
        }

        std::vector<std::string> lines;
        lines.reserve(labels.size());
        std::string line;
        while (std::getline(fin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            lines.push_back(std::move(line));
        }
        fin.close();

        // Use a large output buffer to minimise I/O syscalls
        constexpr std::size_t BUF_SZ = 1 << 20;  // 1 MB write buffer
        std::vector<char> obuf(BUF_SZ);

        std::ofstream fout(clustered_path);
        if (!fout) throw std::runtime_error("Failed to write clustered CSV: " + clustered_path.string());
        fout.rdbuf()->pubsetbuf(obuf.data(), BUF_SZ);

        if (col_index < 0) {
            fout << header_line << ',' << column_name << '\n';
        }
        else {
            fout << header_line << '\n';
        }

        const bool is_last_col = (col_index == num_cols - 1);

        std::vector<std::string> formatted(lines.size());
        const std::ptrdiff_t line_count = static_cast<std::ptrdiff_t>(lines.size());

#pragma omp parallel for num_threads(write_threads) schedule(static)
        for (std::ptrdiff_t row = 0; row < line_count; ++row) {
            const std::string& raw = lines[static_cast<std::size_t>(row)];
            const std::size_t row_index = static_cast<std::size_t>(row);
            const std::size_t label = (row_index < labels.size()) ? labels[row_index] : 0;
            std::string& out = formatted[row_index];

            if (col_index < 0) {
                out.reserve(raw.size() + 24);
                out.append(raw);
                out.push_back(',');
                out += std::to_string(label);
                out.push_back('\n');
            }
            else {
                std::size_t col_start = 0;
                int commas_seen = 0;
                for (std::size_t i = 0; i < raw.size() && commas_seen < col_index; ++i) {
                    if (raw[i] == ',') ++commas_seen;
                    if (commas_seen == col_index) { col_start = i + 1; break; }
                }
                if (col_index == 0) col_start = 0;

                std::size_t col_end = raw.size();
                if (!is_last_col) {
                    col_end = raw.find(',', col_start);
                    if (col_end == std::string::npos) col_end = raw.size();
                }

                out.reserve(raw.size() + 24);
                out.append(raw.data(), col_start);
                out += std::to_string(label);
                if (col_end < raw.size()) {
                    out.append(raw.data() + col_end, raw.size() - col_end);
                }
                out.push_back('\n');
            }
        }

        for (const std::string& row_text : formatted) {
            fout.write(row_text.data(), static_cast<std::streamsize>(row_text.size()));
        }
    }

}  // namespace


// ???????????????????????????????????????????????????????????????????????????
//  Per-thread GPU context
// ???????????????????????????????????????????????????????????????????????????

struct ThreadCtx {
    int         gpu_id = 0;
    int         local_rows = 0;
    int         row_offset = 0;   // offset into full dataset (in rows)
    std::size_t cf = 0;   // k * dims  (stored for cleanup)
    int         k = 0;   // stored for cleanup
    std::size_t shared_mem_limit = 0;
    std::size_t shared_mem_optin_limit = 0;
    std::size_t selected_kernel_smem_bytes = 0;
    KernelVariant selected_kernel_variant = KernelVariant::global_mem;

    // ?? Device pointers (unchanged from non-pinned version) ?????????????
    float* d_data = nullptr;
    float* d_centroids = nullptr;
    int* d_labels = nullptr;
    AccumType* d_sums = nullptr;
    unsigned long long* d_counts = nullptr;
    AccumType* d_inertia = nullptr;

    // ?? Async stream ?????????????????????????????????????????????????????
    cudaStream_t stream = nullptr;

    //   makes every cudaMemcpyAsync a true DMA transfer Ã¢â‚¬â€ the host CPU is
    //   not involved in the copy after the call returns.
    AccumType* h_sums = nullptr;   // [cf]          D?H per iter
    unsigned long long* h_counts = nullptr;   // [k]           D?H per iter
    AccumType* h_inertia = nullptr;   // [1]           D?H per iter
    int* h_labels = nullptr;   // [local_rows]  D?H at end

    void alloc_host_buffers(std::size_t centroid_floats, int num_k, int rows) {
        cf = centroid_floats;
        k = num_k;

        h_sums = new AccumType[cf];
        h_counts = new unsigned long long[static_cast<std::size_t>(k)];
        h_inertia = new AccumType[1];
        h_labels = new int[static_cast<std::size_t>(rows)];
    }

    void free_host_buffers() {
        delete[] h_sums; h_sums = nullptr;
        delete[] h_counts; h_counts = nullptr;
        delete[] h_inertia; h_inertia = nullptr;
        delete[] h_labels; h_labels = nullptr;
    }

    // ?? Device free helper ???????????????????????????????????????????????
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


// ???????????????????????????????????????????????????????????????????????????
//  OpenMP + CUDA k-means
// ???????????????????????????????????????????????????????????????????????????

KMeansResult run_kmeans_omp_cuda(const Dataset& ds,
    const Config& config,
    int            num_threads,
    int            num_gpus) {

    const int         total_rows = static_cast<int>(ds.rows); // total dataset rows
    const int         dims = static_cast<int>(ds.cols);       // total dataset columns (features)
    const int         k = static_cast<int>(config.k);         // number of clusters
    const std::size_t cf = static_cast<std::size_t>(k * dims);// number of floats in the centroids

    const int BLOCK = config.block_size;
    const std::size_t centroid_smem_bytes = cf * sizeof(float);
    // shared memory needed by the shared-memory kernel:
    // centroids + partial sums + partial counts + inertia
    const std::size_t smem_bytes =
        centroid_smem_bytes
        + (cf * sizeof(AccumType))
        + (static_cast<std::size_t>(k) * sizeof(unsigned int))
        + sizeof(AccumType);

    if (static_cast<std::size_t>(total_rows) < config.k)
        throw std::runtime_error("k cannot be larger than the number of rows");

    ////        Distribute rows among threads        //////
    // chunk_rows[t] = number of rows handled by thread t
    // row_offsets[t] = starting row index of thread t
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

    //////     Each Thread Information    //////
    std::vector<ThreadCtx> ctx(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        ctx[t].gpu_id = t % num_gpus;   // assign threads to GPUs
        ctx[t].local_rows = chunk_rows[t]; // number of rows handled by this thread
        ctx[t].row_offset = row_offsets[t];// starting row index in the dataset
    }

    ////   Warning Messages    //////
    if (num_threads > num_gpus) {
        std::clog << "Warning: " << num_threads
            << " OpenMP threads are sharing " << num_gpus
            << " GPU(s); this can reduce throughput for this pipeline.\n";
    }

    // parse user-requested kernel variant, if provided
    const std::optional<KernelVariant> requested_kernel =
        parse_requested_kernel(config.kernel);

    // store kernel selection for each GPU
    std::vector<KernelSelection> gpu_kernel_plans(static_cast<std::size_t>(num_gpus));
    for (int gpu_id = 0; gpu_id < num_gpus; ++gpu_id) {
        CUDA_CHECK(cudaSetDevice(gpu_id)); // switch to this GPU

        // choose the best kernel variant for this GPU
        gpu_kernel_plans[static_cast<std::size_t>(gpu_id)] =
            select_kernel_variant_for_device(
                gpu_id,
                requested_kernel,
                smem_bytes);

        // print selected kernel variant
        std::clog << "GPU " << gpu_id
            << " kernel: "
            << kernel_variant_name(
                gpu_kernel_plans[static_cast<std::size_t>(gpu_id)].variant)
            << '\n';
    }

    for (int t = 0; t < num_threads; ++t) {

        const KernelSelection& selection = gpu_kernel_plans[static_cast<std::size_t>(ctx[t].gpu_id)]; // get the kernel plan for the GPU used by this thread
        ctx[t].shared_mem_limit = selection.shared_mem_limit;
        ctx[t].shared_mem_optin_limit = selection.shared_mem_optin_limit;
        ctx[t].selected_kernel_smem_bytes = selection.dynamic_smem_bytes;
        ctx[t].selected_kernel_variant = selection.variant;
        // store selected kernel settings in the thread context
    }

    const bool single_device_fast_path = (num_threads == 1 && num_gpus == 1);

    // ??????????????????????????????????????????????????????????????????????
    //  Phase 1: Parallel init thread
    //  Allocate device memory, host buffers, initial upload
    // ??????????????????????????????????????????????????????????????????????

#pragma omp parallel num_threads(num_threads)
    {
        const int t = omp_get_thread_num();
        ThreadCtx& c = ctx[t];

        CUDA_CHECK(cudaSetDevice(c.gpu_id)); // bind this thread to its GPU
        CUDA_CHECK(cudaStreamCreate(&c.stream)); // create a CUDA stream for this thread

        // calculate byte sizes for device allocations
        const std::size_t data_bytes = static_cast<std::size_t>(c.local_rows)
            * static_cast<std::size_t>(dims) * sizeof(float);
        const std::size_t sums_bytes = cf * sizeof(AccumType);
        const std::size_t counts_bytes = static_cast<std::size_t>(k) * sizeof(unsigned long long);

        // device(GPU) memory allocations for each thread
        CUDA_CHECK(cudaMalloc(&c.d_data, data_bytes));
        CUDA_CHECK(cudaMalloc(&c.d_centroids, cf * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&c.d_labels, static_cast<std::size_t>(c.local_rows) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&c.d_sums, sums_bytes));
        CUDA_CHECK(cudaMalloc(&c.d_counts, counts_bytes));
        CUDA_CHECK(cudaMalloc(&c.d_inertia, sizeof(AccumType)));

        c.alloc_host_buffers(cf, k, c.local_rows);

        float* src = const_cast<float*>(
            ds.values.data()
            + static_cast<std::size_t>(c.row_offset) * static_cast<std::size_t>(dims));

        CUDA_CHECK(cudaMemcpyAsync(c.d_data, src, data_bytes,
            cudaMemcpyHostToDevice, c.stream));
    }

    float* h_centroids = new float[cf];

    // Initialise centroids 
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

    // reduction buffer which used to store partial results from each thread (CPU-only, no CUDA transfers) 
    std::vector<AccumType>          g_sums(cf, 0.0f);
    std::vector<unsigned long long> g_counts(static_cast<std::size_t>(k), 0ULL);
    AccumType g_inertia = 0.0f;
    AccumType* d_max_shift_sq = nullptr;

    if (single_device_fast_path) {
        ThreadCtx& c = ctx[0];
        CUDA_CHECK(cudaSetDevice(c.gpu_id));
        CUDA_CHECK(cudaMalloc(&d_max_shift_sq, sizeof(AccumType)));
        CUDA_CHECK(cudaMemcpyAsync(
            c.d_centroids,
            h_centroids,
            cf * sizeof(float),
            cudaMemcpyHostToDevice,
            c.stream
        ));
    }

    KMeansResult result;
    const auto clustering_start = Clock::now();

    // ??????????????????????????????????????????????????????????????????????
    //  Main iteration loop for K-means (less than max_iter iterations, or until convergence)
    // ??????????????????????????????????????????????????????????????????????
    for (std::size_t iter = 0; iter < config.max_iter; ++iter) {
        if (single_device_fast_path) {
            ThreadCtx& c = ctx[0];
            CUDA_CHECK(cudaSetDevice(c.gpu_id));

            const std::size_t sums_bytes = cf * sizeof(AccumType);
            const std::size_t counts_bytes =
                static_cast<std::size_t>(k) * sizeof(unsigned long long);

            CUDA_CHECK(cudaMemsetAsync(c.d_sums, 0, sums_bytes, c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.d_counts, 0, counts_bytes, c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.d_inertia, 0, sizeof(AccumType), c.stream));
            CUDA_CHECK(cudaMemsetAsync(d_max_shift_sq, 0, sizeof(AccumType), c.stream));

            const int GRID = (c.local_rows + BLOCK - 1) / BLOCK;
            if (c.selected_kernel_variant == KernelVariant::smem) {
                assign_kernel_smem << <GRID, BLOCK, c.selected_kernel_smem_bytes, c.stream >> > (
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

            const int UPDATE_GRID = std::max(1, (k + BLOCK - 1) / BLOCK);
            update_centroids_and_shift_kernel << <UPDATE_GRID, BLOCK, 0, c.stream >> > (
                c.d_sums,
                c.d_counts,
                c.d_centroids,
                d_max_shift_sq,
                dims,
                k
                );
            CUDA_CHECK(cudaGetLastError());

            AccumType max_shift_sq = 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(
                &max_shift_sq,
                d_max_shift_sq,
                sizeof(AccumType),
                cudaMemcpyDeviceToHost,
                c.stream
            ));
            CUDA_CHECK(cudaStreamSynchronize(c.stream));

            result.iterations = iter + 1;
            if (std::sqrt(static_cast<double>(max_shift_sq)) <= config.tolerance) {
                result.converged = true;
                break;
            }

            continue;
        }

        // reset global reduction buffers on host for this iteration's accumulation
        std::fill(g_sums.begin(), g_sums.end(), 0.0f);
        std::fill(g_counts.begin(), g_counts.end(), 0ULL);
        g_inertia = 0.0f;

        // Every thread run its own iteration of assignment in parallel on its own GPU/stream
        // Hybrid multiple thread multiple GPU parallelism with OpenMP + CUDA streams
#pragma omp parallel num_threads(num_threads)
        {
            const int t = omp_get_thread_num(); // current thread id
            ThreadCtx& c = ctx[t];              // this thread's context

            CUDA_CHECK(cudaSetDevice(c.gpu_id));// switch to this thread's GPU

            const std::size_t sums_bytes = cf * sizeof(AccumType); // bytes for device partial sums
            const std::size_t counts_bytes = static_cast<std::size_t>(k) * sizeof(unsigned long long);  // bytes for device partial counts

            // 1. update the centroids before each iteration so each GPU can use the latest centroids
            CUDA_CHECK(cudaMemcpyAsync(c.d_centroids, h_centroids,
                cf * sizeof(float),
                cudaMemcpyHostToDevice, c.stream));

            // 2. Zero device(GPU) accumulators (ordered in same stream)
            CUDA_CHECK(cudaMemsetAsync(c.d_sums, 0, sums_bytes, c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.d_counts, 0, counts_bytes, c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.d_inertia, 0, sizeof(AccumType), c.stream));

            // 3. Launch the selected kernel variant for this device.
            const int GRID = (c.local_rows + BLOCK - 1) / BLOCK; // number of blocks needed to cover all local rows
            if (c.selected_kernel_variant == KernelVariant::smem) { // centroids and per-block reductions in shared memory
                assign_kernel_smem << <GRID, BLOCK, c.selected_kernel_smem_bytes, c.stream >> > (
                    c.d_data, c.d_centroids, c.d_labels,
                    c.d_sums, c.d_counts, c.d_inertia,
                    c.local_rows, dims, k
                    );
            }
            else {
                assign_kernel_global << <GRID, BLOCK, 0, c.stream >> > ( // slower, no dynamic shared memory, all global mem variant 
                    c.d_data, c.d_centroids, c.d_labels,
                    c.d_sums, c.d_counts, c.d_inertia,
                    c.local_rows, dims, k
                    );
            }

            //// check whether the kernel launch failed immediately
            CUDA_CHECK(cudaGetLastError());

            // 4. Fetch only the per-iteration partial reductions. (fetch partial result of each thread's GPU to host, then aggregate on CPU)
            CUDA_CHECK(cudaMemcpyAsync(c.h_sums, c.d_sums,
                sums_bytes, cudaMemcpyDeviceToHost, c.stream)); //// copy partial sums back to host
            CUDA_CHECK(cudaMemcpyAsync(c.h_counts, c.d_counts,
                counts_bytes, cudaMemcpyDeviceToHost, c.stream)); // copy partial counts back to host
            CUDA_CHECK(cudaMemcpyAsync(c.h_inertia, c.d_inertia,
                sizeof(AccumType), cudaMemcpyDeviceToHost, c.stream)); // copy partial inertia back to host
            CUDA_CHECK(cudaStreamSynchronize(c.stream)); // wait until all copies in this stream are finished
        }

        // 5. Aggregate partial results from all threads on the CPU (sums, counts, inertia)
        for (int t = 0; t < num_threads; ++t) {
            const ThreadCtx& c = ctx[t];
            for (std::size_t i = 0; i < cf; ++i)
                g_sums[i] += c.h_sums[i];
            for (int ci = 0; ci < k; ++ci)
                g_counts[static_cast<std::size_t>(ci)] +=
                c.h_counts[static_cast<std::size_t>(ci)];
            g_inertia += *c.h_inertia;
        }


        // Centroid update 
        // calculate new centroids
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

        // record iteration number and sum of inertia 
        result.iterations = iter + 1;
        result.inertia = static_cast<double>(g_inertia);

        // check for convergence: if the maximum centroid shift is within the tolerance, we can stop iterating
        if (std::sqrt(max_shift_sq) <= config.tolerance) {
            result.converged = true;
            break;
        }
    }

    result.clustering_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - clustering_start
    ).count();

    if (single_device_fast_path) {
        ThreadCtx& c = ctx[0];
        CUDA_CHECK(cudaSetDevice(c.gpu_id));
        AccumType final_inertia = 0.0f;

        if (result.iterations > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                &final_inertia,
                c.d_inertia,
                sizeof(AccumType),
                cudaMemcpyDeviceToHost,
                c.stream
            ));
        }

        CUDA_CHECK(cudaMemcpyAsync(
            h_centroids,
            c.d_centroids,
            cf * sizeof(float),
            cudaMemcpyDeviceToHost,
            c.stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(c.stream));

        if (result.iterations > 0) {
            result.inertia = static_cast<double>(final_inertia);
        }
        else {
            result.inertia = 0.0;
        }
    }


    // After iteration: fetch labels from each thread's GPU to host, then gather into final result.labels
#pragma omp parallel num_threads(num_threads)
    {
        const int t = omp_get_thread_num();
        ThreadCtx& c = ctx[t];

        CUDA_CHECK(cudaSetDevice(c.gpu_id));
        CUDA_CHECK(cudaMemcpyAsync(c.h_labels, c.d_labels,
            static_cast<std::size_t>(c.local_rows) * sizeof(int),
            cudaMemcpyDeviceToHost, c.stream)); // copy final labels back to host

        CUDA_CHECK(cudaStreamSynchronize(c.stream)); // wait until label copy is complete
    }

    // Gather labels 
    result.labels.resize(static_cast<std::size_t>(total_rows));
    for (int t = 0; t < num_threads; ++t) {
        const int off = ctx[t].row_offset;
        for (int r = 0; r < ctx[t].local_rows; ++r)
            result.labels[static_cast<std::size_t>(off + r)] =
            static_cast<std::size_t>(ctx[t].h_labels[r]);
    }

    result.centroids.assign(h_centroids, h_centroids + cf);

    ////// Cleanup: free device memory, host buffers, streams //////
    for (int t = 0; t < num_threads; ++t) {
        CUDA_CHECK(cudaSetDevice(ctx[t].gpu_id));
        CUDA_CHECK(cudaStreamSynchronize(ctx[t].stream));
        if (t == 0 && d_max_shift_sq) {
            CUDA_CHECK(cudaFree(d_max_shift_sq));
            d_max_shift_sq = nullptr;
        }
        ctx[t].free_device();   // device buffers + stream
        ctx[t].free_host_buffers();
    }
    delete[] h_centroids;

    return result;
}


// ???????????????????????????????????????????????????????????????????????????
//  main
// ???????????????????????????????????????????????????????????????????????????

int main(int argc, char** argv) {
    try {
        const auto total_start = Clock::now();

        Config config = parse_args(argc, argv);

        // Get number of CUDA GPUs available
        // If no GPU is found, stop the program
        int num_gpus = 0;
        CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
        if (num_gpus == 0)
            throw std::runtime_error("No CUDA-capable GPUs found");

        // Set number of CPU threads
        // Use user-defined thread count, or use GPU count as default
        const int num_threads = (config.threads > 0) ? config.threads : num_gpus;
        const int write_threads = (config.write_threads > 0) ? config.write_threads : num_threads;
        omp_set_num_threads(num_threads);

        // Load dataset from CSV file
        const auto load_start = Clock::now();
        const LoadedDataset loaded =
            load_dataset(config.input_csv, config.limit, config.read_threads, config.no_cache);
        const Dataset& dataset = loaded.dataset;
        const auto load_end = Clock::now();

        const KMeansResult result =
            run_kmeans_omp_cuda(dataset, config, num_threads, num_gpus);

        const fs::path clustered_csv = config.clustered_out
            ? *config.clustered_out
            : default_clustered_output_path(config);
        const std::string cluster_column = resolve_cluster_column(config);

        // Ensure the shared comparison CSV exists, then update only this algorithm's column.
        const auto write_start = Clock::now();
        ensure_clustered_csv_exists(config.input_csv, clustered_csv);
        write_clustered_csv(clustered_csv, cluster_column, result.labels, write_threads);
        const auto write_end = Clock::now();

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
            result.clustering_ms,
            std::chrono::duration<double, std::milli>(write_end - write_start).count(),
            std::chrono::duration<double, std::milli>(load_end - load_start).count()
            + result.clustering_ms
            + std::chrono::duration<double, std::milli>(write_end - write_start).count(),
            num_threads,
            num_gpus,
        };

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "OpenMP+CUDA k-means completed\n";
        std::cout << "OpenMP threads:  " << num_threads << '\n';
        std::cout << "Write threads:   " << write_threads << '\n';
        std::cout << "Block size:      " << config.block_size << '\n';
        std::cout << "GPUs visible:    " << num_gpus << '\n';
        std::cout << "Input:           " << config.input_csv.string() << '\n';
        std::cout << "Clustered CSV:   " << clustered_csv.string() << '\n';
        std::cout << "Cluster column:  " << cluster_column << '\n';
        std::cout << "Load source:     "
            << (loaded.used_binary_cache
                ? "binary cache"
                : (loaded.cache_disabled ? "csv parse (cache disabled)" : "csv parse")) << '\n';
        if (loaded.used_binary_cache) {
            std::cout << "Cache file:      " << loaded.cache_path.string() << '\n';
        }
        else {
            std::cout << "Read threads:    " << loaded.read_threads_used << '\n';
            if (!loaded.cache_disabled)
                std::cout << "Cache file:      " << loaded.cache_path.string() << '\n';
        }
        std::cout << "Rows:            " << dataset.rows << '\n';
        std::cout << "Features:        " << dataset.cols << '\n';
        std::cout << "k:               " << config.k << '\n';
        std::cout << "Iterations:      " << result.iterations
            << (result.converged ? " (converged)" : " (hit max_iter)") << '\n';
        std::cout << "Inertia:         " << result.inertia << '\n';
        std::cout << "Load time:       " << metrics.load_ms << " ms\n";
        std::cout << "Cluster time:    " << metrics.clustering_ms << " ms\n";
        std::cout << "Write time:      " << metrics.write_ms << " ms\n";
        std::cout << "Total time:      " << metrics.total_ms << " ms\n";

        return 0;
    }
    catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
