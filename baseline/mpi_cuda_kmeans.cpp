// mpi_kmeans.cpp
// MPI parallel k-means — derived from baseline_kmeans.cpp
//
// Parallelization strategy
// ------------------------
//  * Rank 0 reads the full dataset, broadcasts the number of rows / cols, and
//    scatters the data matrix in contiguous row-chunks to every rank.
//  * ALL ranks receive the complete centroid matrix via MPI_Bcast each iteration.
//  * Each rank runs the assignment step on its LOCAL rows and accumulates
//    local partial sums (new_centroids) and counts.
//  * MPI_Allreduce (SUM) merges partial sums and counts across all ranks so
//    every rank independently computes the updated centroids.
//  * Convergence is decided by MPI_Allreduce (MAX) on max_shift.
//  * After the loop, rank 0 gathers all local label chunks with MPI_Gatherv
//    and writes the output files.

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;


// ?? Data structures (identical to baseline) ?????????????????????????????????

struct Config {
    fs::path    input_csv;
    std::size_t k = 0;
    std::size_t max_iter = 100;
    double      tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t limit = 0;
    std::optional<fs::path> labels_out;
    std::optional<fs::path> centroids_out;
    std::optional<fs::path> metrics_out;
    std::string tag = "mpi";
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
    std::string  tag;
};


// ?? Helper utilities ?????????????????????????????????????????????????????????

namespace {

    std::vector<std::string> parse_csv_line(const std::string& line) {
        std::vector<std::string> fields;
        std::string current;
        bool in_quotes = false;

        for (std::size_t i = 0; i < line.size(); ++i) {
            const char ch = line[i];
            if (ch == '"') {
                if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                    current.push_back('"');
                    ++i;
                }
                else {
                    in_quotes = !in_quotes;
                }
            }
            else if (ch == ',' && !in_quotes) {
                fields.push_back(current);
                current.clear();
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
            << "  mpiexec -n <procs> mpi_kmeans --input <csv> --k <clusters> [options]\n\n"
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
        Config config;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_value = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) usage_error("Missing value for " + flag);
                return argv[++i];
                };

            if (arg == "--input")        config.input_csv = require_value(arg);
            else if (arg == "--k")            config.k = static_cast<std::size_t>(std::stoull(require_value(arg)));
            else if (arg == "--max-iter")     config.max_iter = static_cast<std::size_t>(std::stoull(require_value(arg)));
            else if (arg == "--tol")          config.tolerance = std::stod(require_value(arg));
            else if (arg == "--seed")         config.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
            else if (arg == "--limit")        config.limit = static_cast<std::size_t>(std::stoull(require_value(arg)));
            else if (arg == "--labels-out")   config.labels_out = fs::path(require_value(arg));
            else if (arg == "--centroids-out")config.centroids_out = fs::path(require_value(arg));
            else if (arg == "--metrics-out")  config.metrics_out = fs::path(require_value(arg));
            else if (arg == "--tag")          config.tag = require_value(arg);
            else                              usage_error("Unknown argument: " + arg);
        }
        if (config.input_csv.empty()) usage_error("--input is required");
        if (config.k == 0)            usage_error("--k must be greater than zero");
        return config;
    }

    std::string csv_escape(const std::string& value) {
        if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
        std::string escaped = "\"";
        for (char ch : value) {
            if (ch == '"') escaped += "\"\"";
            else           escaped.push_back(ch);
        }
        escaped.push_back('"');
        return escaped;
    }

    // Rank 0 only: read the CSV and return a fully-populated Dataset.
    Dataset load_dataset(const fs::path& path, std::size_t limit) {
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("Failed to open input file: " + path.string());

        std::string header_line;
        if (!std::getline(file, header_line))
            throw std::runtime_error("Input file is empty: " + path.string());
        if (!header_line.empty() && header_line.back() == '\r')
            header_line.pop_back();

        Dataset dataset;
        dataset.feature_names = parse_csv_line(header_line);
        dataset.cols = dataset.feature_names.size();
        if (dataset.cols == 0)
            throw std::runtime_error("No columns found in input file: " + path.string());
        if (limit > 0) dataset.values.reserve(limit * dataset.cols);

        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            const auto fields = parse_csv_line(line);
            if (fields.size() != dataset.cols) {
                std::ostringstream oss;
                oss << "Malformed row " << (dataset.rows + 2)
                    << ": expected " << dataset.cols
                    << " columns but found " << fields.size();
                throw std::runtime_error(oss.str());
            }
            for (const auto& f : fields)
                dataset.values.push_back(std::stof(f));

            ++dataset.rows;
            if (limit > 0 && dataset.rows >= limit) break;
        }
        if (dataset.rows == 0)
            throw std::runtime_error("No data rows loaded from input file");
        return dataset;
    }

    double squared_distance(
        const float* data_ptr,
        const float* centroid_ptr,
        std::size_t  dims
    ) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dims; ++d) {
            const double diff = static_cast<double>(data_ptr[d]) -
                static_cast<double>(centroid_ptr[d]);
            sum += diff * diff;
        }
        return sum;
    }

    // ?? Output helpers (rank 0 only) ?????????????????????????????????????????????

    void write_labels_csv(const fs::path& path,
        const std::vector<std::size_t>& labels) {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to write labels file: " + path.string());
        out << "row_index,cluster\n";
        for (std::size_t row = 0; row < labels.size(); ++row)
            out << row << ',' << labels[row] << '\n';
    }

    void write_centroids_csv(
        const fs::path& path,
        const std::vector<std::string>& feature_names,
        const std::vector<float>& centroids,
        std::size_t                      k
    ) {
        const std::size_t dims = feature_names.size();
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to write centroids file: " + path.string());

        out << "cluster";
        for (const auto& name : feature_names) out << ',' << csv_escape(name);
        out << '\n';

        out << std::fixed << std::setprecision(6);
        for (std::size_t c = 0; c < k; ++c) {
            out << c;
            for (std::size_t d = 0; d < dims; ++d)
                out << ',' << centroids[c * dims + d];
            out << '\n';
        }
    }

    void append_metrics_csv(const fs::path& path, const RunMetrics& m) {
        const bool write_header = !fs::exists(path) || fs::file_size(path) == 0;
        std::ofstream out(path, std::ios::app);
        if (!out) throw std::runtime_error("Failed to write metrics file: " + path.string());

        if (write_header)
            out << "tag,rows,cols,k,max_iter,tolerance,seed,limit,"
            "iterations,converged,inertia,load_ms,clustering_ms,total_ms,num_procs\n";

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
            << m.num_procs << '\n';
    }

}  // namespace


// ?? MPI K-Means ??????????????????????????????????????????????????????????????

KMeansResult run_kmeans_mpi(
    const Dataset& full_dataset,   // populated on rank 0, empty on others
    const Config& config,
    int            rank,
    int            num_procs
) {
    // ?? 1. Broadcast global dimensions ???????????????????????????????????????
    // Pack rows & cols into a 2-element array so we need only one Bcast.
    long long dims_buf[2] = {
        static_cast<long long>(full_dataset.rows),
        static_cast<long long>(full_dataset.cols)
    };
    MPI_Bcast(dims_buf, 2, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    const std::size_t total_rows = static_cast<std::size_t>(dims_buf[0]);
    const std::size_t dims = static_cast<std::size_t>(dims_buf[1]);

    if (config.k > total_rows)
        throw std::runtime_error("k cannot be larger than the number of rows");

    // ?? 2. Compute per-rank row chunk (Scatterv layout) ???????????????????????
    // Distribute rows as evenly as possible; first (total_rows % num_procs)
    // ranks get one extra row.
    std::vector<int> sendcounts(num_procs), displs(num_procs);
    {
        const int base = static_cast<int>(total_rows / static_cast<std::size_t>(num_procs));
        const int extra = static_cast<int>(total_rows % static_cast<std::size_t>(num_procs));
        int offset = 0;
        for (int r = 0; r < num_procs; ++r) {
            const int rows_r = base + (r < extra ? 1 : 0);
            sendcounts[r] = rows_r * static_cast<int>(dims);
            displs[r] = offset;
            offset += sendcounts[r];
        }
    }

    const int local_floats = sendcounts[rank];
    const int local_rows = local_floats / static_cast<int>(dims);

    std::vector<float> local_data(static_cast<std::size_t>(local_floats));
    MPI_Scatterv(
        rank == 0 ? full_dataset.values.data() : nullptr,
        sendcounts.data(), displs.data(), MPI_FLOAT,
        local_data.data(), local_floats, MPI_FLOAT,
        0, MPI_COMM_WORLD
    );

    // ?? 3. Centroid initialisation (rank 0 picks seeds, then broadcasts) ?????
    std::vector<float> centroids(config.k * dims, 0.0f);

    if (rank == 0) {
        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<std::size_t> dist(0, total_rows - 1);
        std::unordered_set<std::size_t> chosen;
        chosen.reserve(config.k);
        for (std::size_t c = 0; c < config.k; ++c) {
            std::size_t row_idx = dist(rng);
            while (!chosen.insert(row_idx).second)
                row_idx = dist(rng);
            std::copy_n(
                full_dataset.values.begin() + static_cast<std::ptrdiff_t>(row_idx * dims),
                dims,
                centroids.begin() + static_cast<std::ptrdiff_t>(c * dims)
            );
        }
    }

    MPI_Bcast(centroids.data(),
        static_cast<int>(config.k * dims),
        MPI_FLOAT, 0, MPI_COMM_WORLD);

    // ?? 4. Working buffers ????????????????????????????????????????????????????
    std::vector<std::size_t> local_labels(static_cast<std::size_t>(local_rows), 0);

    // Use double-precision accumulators for centroid sums to avoid precision loss.
    std::vector<double> local_sums(config.k * dims, 0.0);
    std::vector<double> global_sums(config.k * dims, 0.0);
    std::vector<long long> local_counts(config.k, 0LL);
    std::vector<long long> global_counts(config.k, 0LL);

    // Flat float buffer for the new centroid values (reused each iteration).
    std::vector<float> new_centroids(config.k * dims, 0.0f);

    KMeansResult result;

    // ?? 5. Main iteration loop ????????????????????????????????????????????????
    for (std::size_t iter = 0; iter < config.max_iter; ++iter) {

        std::fill(local_sums.begin(), local_sums.end(), 0.0);
        std::fill(local_counts.begin(), local_counts.end(), 0LL);

        double local_inertia = 0.0;

        // ?? 5a. Assignment step (each rank works on its own rows) ?????????????
        for (int row = 0; row < local_rows; ++row) {
            const float* row_ptr = local_data.data() + static_cast<std::size_t>(row) * dims;

            std::size_t best_cluster = 0;
            double      best_dist = std::numeric_limits<double>::max();

            for (std::size_t c = 0; c < config.k; ++c) {
                const double d = squared_distance(row_ptr, centroids.data() + c * dims, dims);
                if (d < best_dist) {
                    best_dist = d;
                    best_cluster = c;
                }
            }

            local_labels[static_cast<std::size_t>(row)] = best_cluster;
            local_inertia += best_dist;
            ++local_counts[best_cluster];

            double* sum_ptr = local_sums.data() + best_cluster * dims;
            for (std::size_t d = 0; d < dims; ++d)
                sum_ptr[d] += static_cast<double>(row_ptr[d]);
        }

        // ?? 5b. Reduce partial sums and counts across all ranks ???????????????
        MPI_Allreduce(local_sums.data(), global_sums.data(),
            static_cast<int>(config.k * dims), MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD);

        MPI_Allreduce(local_counts.data(), global_counts.data(),
            static_cast<int>(config.k), MPI_LONG_LONG,
            MPI_SUM, MPI_COMM_WORLD);

        double global_inertia = 0.0;
        MPI_Allreduce(&local_inertia, &global_inertia, 1, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD);

        // ?? 5c. Compute new centroids (all ranks do this identically) ?????????
        // Handle empty clusters by reinitializing to row 0 of the global data
        // (a simple but deterministic fallback; rank 0 has the full dataset).
        for (std::size_t c = 0; c < config.k; ++c) {
            const long long cnt = global_counts[c];
            if (cnt == 0) {
                // Fallback: keep old centroid (convergence will catch it).
                for (std::size_t d = 0; d < dims; ++d)
                    new_centroids[c * dims + d] = centroids[c * dims + d];
            }
            else {
                const double inv = 1.0 / static_cast<double>(cnt);
                for (std::size_t d = 0; d < dims; ++d)
                    new_centroids[c * dims + d] =
                    static_cast<float>(global_sums[c * dims + d] * inv);
            }
        }

        // ?? 5d. Convergence check (max centroid shift) ????????????????????????
        double local_max_shift = 0.0;
        for (std::size_t c = 0; c < config.k; ++c) {
            const float* old_c = centroids.data() + c * dims;
            const float* new_c = new_centroids.data() + c * dims;
            double sq = 0.0;
            for (std::size_t d = 0; d < dims; ++d) {
                const double diff = static_cast<double>(new_c[d]) -
                    static_cast<double>(old_c[d]);
                sq += diff * diff;
            }
            if (sq > local_max_shift) local_max_shift = sq;
        }
        // Already computed identically on all ranks (same global_sums/counts),
        // so no Allreduce needed. But use one anyway to be safe with
        // floating-point non-determinism across platforms.
        double global_max_shift = 0.0;
        MPI_Allreduce(&local_max_shift, &global_max_shift, 1, MPI_DOUBLE,
            MPI_MAX, MPI_COMM_WORLD);
        const double max_shift = std::sqrt(global_max_shift);

        centroids.swap(new_centroids);
        result.iterations = iter + 1;
        result.inertia = global_inertia;

        if (max_shift <= config.tolerance) {
            result.converged = true;
            break;
        }
    }

    // ?? 6. Gather labels on rank 0 ????????????????????????????????????????????
    // sendcounts is in floats (cols per row), but for labels we need ints in
    // units of 1.  Rebuild a separate set of counts/displs for size_t labels.
    std::vector<int> label_counts(num_procs), label_displs(num_procs);
    {
        const int base = static_cast<int>(total_rows / static_cast<std::size_t>(num_procs));
        const int extra = static_cast<int>(total_rows % static_cast<std::size_t>(num_procs));
        int offset = 0;
        for (int r = 0; r < num_procs; ++r) {
            label_counts[r] = base + (r < extra ? 1 : 0);
            label_displs[r] = offset;
            offset += label_counts[r];
        }
    }

    // MPI doesn't have a native size_t type; transmit as unsigned long.
    std::vector<unsigned long> local_labels_ul(local_labels.size());
    for (std::size_t i = 0; i < local_labels.size(); ++i)
        local_labels_ul[i] = static_cast<unsigned long>(local_labels[i]);

    std::vector<unsigned long> all_labels_ul;
    if (rank == 0) all_labels_ul.resize(total_rows);

    MPI_Gatherv(
        local_labels_ul.data(), label_counts[rank], MPI_UNSIGNED_LONG,
        rank == 0 ? all_labels_ul.data() : nullptr,
        label_counts.data(), label_displs.data(), MPI_UNSIGNED_LONG,
        0, MPI_COMM_WORLD
    );

    if (rank == 0) {
        result.labels.resize(total_rows);
        for (std::size_t i = 0; i < total_rows; ++i)
            result.labels[i] = static_cast<std::size_t>(all_labels_ul[i]);
        result.centroids = std::move(centroids);
    }

    return result;
}


// ?? main ?????????????????????????????????????????????????????????????????????

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, num_procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int exit_code = 0;
    try {
        // Total-time wall clock starts on rank 0.
        const auto total_start = Clock::now();

        // ?? Parse args (all ranks parse; I/O errors are caught below) ????????
        const Config config = parse_args(argc, argv);

        // ?? Load dataset (rank 0 only) ????????????????????????????????????????
        const auto load_start = Clock::now();
        Dataset dataset;  // only rank 0 populates this
        if (rank == 0) {
            dataset = load_dataset(config.input_csv, config.limit);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        const auto load_end = Clock::now();

        // ?? Run MPI k-means ???????????????????????????????????????????????????
        MPI_Barrier(MPI_COMM_WORLD);
        const auto clustering_start = Clock::now();

        const KMeansResult result =
            run_kmeans_mpi(dataset, config, rank, num_procs);

        MPI_Barrier(MPI_COMM_WORLD);
        const auto clustering_end = Clock::now();
        const auto total_end = Clock::now();

        // ?? Output (rank 0 only) ??????????????????????????????????????????????
        if (rank == 0) {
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
                std::chrono::duration<double, std::milli>(clustering_end - clustering_start).count(),
                std::chrono::duration<double, std::milli>(total_end - total_start).count(),
                num_procs,
                config.tag,
            };

            if (config.labels_out)
                write_labels_csv(*config.labels_out, result.labels);
            if (config.centroids_out)
                write_centroids_csv(*config.centroids_out,
                    dataset.feature_names,
                    result.centroids,
                    config.k);
            if (config.metrics_out)
                append_metrics_csv(*config.metrics_out, metrics);

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "MPI k-means completed\n";
            std::cout << "Processes:   " << num_procs << '\n';
            std::cout << "Input:       " << config.input_csv.string() << '\n';
            std::cout << "Rows:        " << dataset.rows << '\n';
            std::cout << "Features:    " << dataset.cols << '\n';
            std::cout << "k:           " << config.k << '\n';
            std::cout << "Iterations:  " << result.iterations
                << (result.converged ? " (converged)" : " (hit max_iter)") << '\n';
            std::cout << "Inertia:     " << result.inertia << '\n';
            std::cout << "Load time:   " << metrics.load_ms << " ms\n";
            std::cout << "Cluster time:" << metrics.clustering_ms << " ms\n";
            std::cout << "Total time:  " << metrics.total_ms << " ms\n";
        }

    }
    catch (const std::exception& ex) {
        if (rank == 0) std::cerr << ex.what() << '\n';
        exit_code = 1;
    }

    MPI_Finalize();
    return exit_code;
}
