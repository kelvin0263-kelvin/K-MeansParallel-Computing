#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        const cudaError_t cuda_check_status = (x);                             \
        if (cuda_check_status != cudaSuccess) {                                \
            std::ostringstream cuda_check_oss;                                 \
            cuda_check_oss << "CUDA Error: "                                   \
                           << cudaGetErrorString(cuda_check_status);           \
            throw std::runtime_error(cuda_check_oss.str());                    \
        }                                                                      \
    } while (false)

using Clock = std::chrono::steady_clock;

struct Config {
    std::string input_csv;
    int k = 4;
    int max_iter = 50;
    float tolerance = 1e-4f;
    unsigned int seed = 42;
    std::string clustered_out = "clustered_output.csv";
    std::string cluster_column = "cluster";
};

struct Dataset {
    std::vector<float> values;
    int rows = 0;
    int cols = 0;
};

namespace {

    [[noreturn]] void usage_error(const std::string& message) {
        std::ostringstream oss;
        oss
            << "Error: " << message << "\n\n"
            << "Usage:\n"
            << "  cuda_kmeans --input <csv> [options]\n\n"
            << "Options:\n"
            << "  --k <int>                 Default: 4\n"
            << "  --max-iter <int>          Default: 50\n"
            << "  --tol <float>             Default: 1e-4\n"
            << "  --seed <int>              Default: 42\n"
            << "  --clustered-out <csv>     Default: clustered_output.csv\n"
            << "  --cluster-column <name>   Default: cluster\n";
        throw std::runtime_error(oss.str());
    }

    Config parse_args(int argc, char** argv) {
        Config config;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_value = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    usage_error("Missing value for " + flag);
                }
                return argv[++i];
                };

            if (arg == "--input") {
                config.input_csv = require_value(arg);
            }
            else if (arg == "--k") {
                config.k = std::stoi(require_value(arg));
            }
            else if (arg == "--max-iter") {
                config.max_iter = std::stoi(require_value(arg));
            }
            else if (arg == "--tol") {
                config.tolerance = std::stof(require_value(arg));
            }
            else if (arg == "--seed") {
                config.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
            }
            else if (arg == "--clustered-out") {
                config.clustered_out = require_value(arg);
            }
            else if (arg == "--cluster-column") {
                config.cluster_column = require_value(arg);
            }
            else if (arg == "--help" || arg == "-h") {
                usage_error("Help requested");
            }
            else {
                usage_error("Unknown argument: " + arg);
            }
        }

        if (config.input_csv.empty()) {
            usage_error("--input is required");
        }
        if (config.k <= 0) {
            usage_error("--k must be greater than zero");
        }
        if (config.max_iter <= 0) {
            usage_error("--max-iter must be greater than zero");
        }
        if (config.tolerance <= 0.0f) {
            usage_error("--tol must be greater than zero");
        }
        if (config.cluster_column.empty()) {
            usage_error("--cluster-column must not be empty");
        }

        return config;
    }

    Dataset load_dataset(const std::string& path, double& load_ms) {
        const auto start = Clock::now();

        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("Failed to open input file: " + path);
        }

        std::string header_line;
        if (!std::getline(file, header_line)) {
            throw std::runtime_error("Input file is empty: " + path);
        }

        std::vector<float> values;
        int rows = 0;
        int cols = 0;
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }

            std::stringstream ss(line);
            std::string val;
            int current_cols = 0;
            while (std::getline(ss, val, ',')) {
                values.push_back(std::stof(val));
                ++current_cols;
            }

            if (current_cols == 0) {
                continue;
            }
            if (cols == 0) {
                cols = current_cols;
            }
            else if (current_cols != cols) {
                std::ostringstream oss;
                oss << "Malformed row " << (rows + 2)
                    << ": expected " << cols
                    << " columns but found " << current_cols;
                throw std::runtime_error(oss.str());
            }

            ++rows;
        }

        if (rows == 0 || cols == 0) {
            throw std::runtime_error("No data rows loaded from input file: " + path);
        }

        load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return { std::move(values), rows, cols };
    }

    void write_labels_csv(
        const std::string& path,
        const std::string& cluster_column,
        const std::vector<int>& labels
    ) {
        std::ofstream out(path);
        if (!out) {
            throw std::runtime_error("Failed to write output file: " + path);
        }

        out << "row_index," << cluster_column << '\n';
        for (std::size_t i = 0; i < labels.size(); ++i) {
            out << i << ',' << labels[i] << '\n';
        }
    }

}  // namespace

__global__ void assign_labels_shared(
    const float* data,
    const float* centroids,
    int* labels,
    int rows,
    int dims,
    int k
) {
    extern __shared__ float s_centroids[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    for (int i = tid; i < k * dims; i += blockDim.x) {
        s_centroids[i] = centroids[i];
    }

    __syncthreads();

    if (idx >= rows) {
        return;
    }

    float best = 1e30f;
    int best_k = 0;

    for (int c = 0; c < k; ++c) {
        float dist = 0.0f;
        for (int d = 0; d < dims; ++d) {
            const float diff = data[idx * dims + d] - s_centroids[c * dims + d];
            dist += diff * diff;
        }
        if (dist < best) {
            best = dist;
            best_k = c;
        }
    }

    labels[idx] = best_k;
}

__global__ void update_centroids_shared(
    const float* data,
    float* centroids,
    const int* labels,
    int* counts,
    int rows,
    int dims,
    int k
) {
    extern __shared__ float shared[];
    float* local_centroids = shared;
    int* local_counts = reinterpret_cast<int*>(&shared[k * dims]);

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    for (int i = tid; i < k * dims; i += blockDim.x) {
        local_centroids[i] = 0.0f;
    }
    for (int i = tid; i < k; i += blockDim.x) {
        local_counts[i] = 0;
    }

    __syncthreads();

    if (idx < rows) {
        const int c = labels[idx];
        atomicAdd(&local_counts[c], 1);
        for (int d = 0; d < dims; ++d) {
            atomicAdd(&local_centroids[c * dims + d], data[idx * dims + d]);
        }
    }

    __syncthreads();

    for (int i = tid; i < k * dims; i += blockDim.x) {
        atomicAdd(&centroids[i], local_centroids[i]);
    }
    for (int i = tid; i < k; i += blockDim.x) {
        atomicAdd(&counts[i], local_counts[i]);
    }
}

__global__ void normalize(float* centroids, const int* counts, int k, int dims) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k * dims) {
        const int c = i / dims;
        if (counts[c] > 0) {
            centroids[i] /= counts[c];
        }
    }
}

__device__ float atomicMaxFloat(float* addr, float value) {
    int* address_as_i = reinterpret_cast<int*>(addr);
    int old = *address_as_i, assumed;
    while (true) {
        assumed = old;
        float old_f = __int_as_float(old);
        if (old_f >= value) return old_f;
        old = atomicCAS(address_as_i,
            assumed,
            __float_as_int(value));
        if (old == assumed) return value;
    }
}

__global__ void compute_max_shift(
    const float* new_centroids,
    const float* old_centroids,
    float* out_shift,
    int n
) {
    __shared__ float sdata[256];

    const int tid = threadIdx.x;
    const int i0 = blockIdx.x * blockDim.x + tid;

    float local_max = 0.0f;
    for (int i = i0; i < n; i += blockDim.x * gridDim.x) {
        const float diff = fabsf(new_centroids[i] - old_centroids[i]);
        local_max = fmaxf(local_max, diff);
    }

    sdata[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMaxFloat(out_shift, sdata[0]);
    }
}

__global__ void compute_inertia(
    const float* data,
    const float* centroids,
    const int* labels,
    float* inertia,
    int rows,
    int dims
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) {
        return;
    }

    const int c = labels[i];
    float sum = 0.0f;
    for (int d = 0; d < dims; ++d) {
        const float diff = data[i * dims + d] - centroids[c * dims + d];
        sum += diff * diff;
    }

    atomicAdd(inertia, sum);
}

int main(int argc, char** argv) {
    try {
        const Config config = parse_args(argc, argv);

        double load_ms = 0.0;
        double cluster_ms = 0.0;
        double write_ms = 0.0;

        const Dataset dataset = load_dataset(config.input_csv, load_ms);
        const int rows = dataset.rows;
        const int dims = dataset.cols;
        if (config.k > rows) {
            throw std::runtime_error("k cannot be larger than the number of rows");
        }

        std::vector<float> h_centroids(static_cast<std::size_t>(config.k) * dims);
        std::vector<int> h_labels(rows);

        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<int> dist(0, rows - 1);
        for (int i = 0; i < config.k; ++i) {
            const int r = dist(rng);
            for (int d = 0; d < dims; ++d) {
                h_centroids[static_cast<std::size_t>(i) * dims + d] =
                    dataset.values[static_cast<std::size_t>(r) * dims + d];
            }
        }

        float* d_data = nullptr;
        float* d_centroids_old = nullptr;
        float* d_centroids_new = nullptr;
        float* d_inertia = nullptr;
        float* d_shift = nullptr;
        int* d_labels = nullptr;
        int* d_counts = nullptr;

        CUDA_CHECK(cudaMalloc(&d_data, static_cast<std::size_t>(rows) * dims * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_centroids_old, static_cast<std::size_t>(config.k) * dims * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_centroids_new, static_cast<std::size_t>(config.k) * dims * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_labels, static_cast<std::size_t>(rows) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counts, static_cast<std::size_t>(config.k) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_inertia, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_shift, sizeof(float)));

        CUDA_CHECK(cudaMemcpy(
            d_data,
            dataset.values.data(),
            static_cast<std::size_t>(rows) * dims * sizeof(float),
            cudaMemcpyHostToDevice
        ));

        const int threads = 256;
        const int blocks = (rows + threads - 1) / threads;

        // Use a CUDA stream so we can enqueue copies + kernels without blocking
        // the whole device after every kernel launch.
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));

        bool converged = false;
        int iterations = 0;

        const int centroids_elems = static_cast<int>(config.k) * dims;
        const int shift_threads = threads;  // must match compute_max_shift's shared memory size (256)
        const int shift_blocks = (centroids_elems + shift_threads - 1) / shift_threads;

        // Copy initial centroids to device once; convergence check stays on GPU.
        CUDA_CHECK(cudaMemcpy(
            d_centroids_old,
            h_centroids.data(),
            static_cast<std::size_t>(config.k) * dims * sizeof(float),
            cudaMemcpyHostToDevice
        ));

        const auto cluster_start = Clock::now();
        for (int iter = 0; iter < config.max_iter; ++iter) {
            CUDA_CHECK(cudaMemsetAsync(d_counts, 0, static_cast<std::size_t>(config.k) * sizeof(int), stream));

            assign_labels_shared << <blocks,
                threads,
                static_cast<std::size_t>(config.k)* dims * sizeof(float),
                stream >> > (
                    d_data,
                    d_centroids_old,
                    d_labels,
                    rows,
                    dims,
                    config.k
                    );
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemsetAsync(
                d_centroids_new,
                0,
                static_cast<std::size_t>(config.k) * dims * sizeof(float),
                stream
            ));

            update_centroids_shared << <blocks,
                threads,
                static_cast<std::size_t>(config.k)* (dims * sizeof(float) + sizeof(int)),
                stream >> > (
                    d_data,
                    d_centroids_new,
                    d_labels,
                    d_counts,
                    rows,
                    dims,
                    config.k
                    );
            CUDA_CHECK(cudaGetLastError());

            normalize << <(config.k * dims + 255) / 256, 256, 0, stream >> > (
                d_centroids_new,
                d_counts,
                config.k,
                dims
                );
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemsetAsync(d_shift, 0, sizeof(float), stream));
            compute_max_shift << <shift_blocks, shift_threads, 0, stream >> > (
                d_centroids_new,
                d_centroids_old,
                d_shift,
                centroids_elems
                );
            CUDA_CHECK(cudaGetLastError());

            float shift = 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(&shift, d_shift, sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            iterations = iter + 1;
            if (shift < config.tolerance && iter > 0) {
                converged = true;
                break;
            }

            std::swap(d_centroids_old, d_centroids_new);
        }
        cluster_ms = std::chrono::duration<double, std::milli>(Clock::now() - cluster_start).count();

        const float* d_centroids_final = converged ? d_centroids_new : d_centroids_old;
        CUDA_CHECK(cudaMemsetAsync(d_inertia, 0, sizeof(float), stream));
        compute_inertia << <blocks, threads, 0, stream >> > (
            d_data,
            d_centroids_final,
            d_labels,
            d_inertia,
            rows,
            dims
            );
        CUDA_CHECK(cudaGetLastError());

        float inertia = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&inertia, d_inertia, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            h_labels.data(),
            d_labels,
            static_cast<std::size_t>(rows) * sizeof(int),
            cudaMemcpyDeviceToHost,
            stream
        ));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto write_start = Clock::now();
        write_labels_csv(config.clustered_out, config.cluster_column, h_labels);
        write_ms = std::chrono::duration<double, std::milli>(Clock::now() - write_start).count();

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\n==============================\n";
        std::cout << "CUDA K-Means Completed\n";
        std::cout << "Input:        " << config.input_csv << '\n';
        std::cout << "Output:       " << config.clustered_out << '\n';
        std::cout << "Rows:         " << rows << '\n';
        std::cout << "Features:     " << dims << '\n';
        std::cout << "k:            " << config.k << '\n';
        std::cout << "Iterations:   " << iterations
            << (converged ? " (converged)" : " (max_iter)") << '\n';
        std::cout << "Inertia:      " << inertia << '\n';
        std::cout << "Load time:    " << load_ms << " ms\n";
        std::cout << "Cluster time: " << cluster_ms << " ms\n";
        std::cout << "Write time:   " << write_ms << " ms\n";
        std::cout << "Total time:   " << (load_ms + cluster_ms + write_ms) << " ms\n";
        std::cout << "==============================\n";

        cudaFree(d_data);
        cudaFree(d_centroids_old);
        cudaFree(d_centroids_new);
        cudaFree(d_shift);
        cudaFree(d_labels);
        cudaFree(d_counts);
        cudaFree(d_inertia);

        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    catch (const std::exception& ex) {
        // If we fail after creating the stream, best-effort cleanup.
        // (cudaStreamDestroy on a null stream is not safe, so guard this path.)
        std::cerr << ex.what() << '\n';
        return 1;
    }
}