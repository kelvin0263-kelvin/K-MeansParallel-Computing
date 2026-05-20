#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

struct Config {
    fs::path input_csv;
    std::size_t k = 0;
    std::size_t max_iter = 100;
    double tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t limit = 0;
    std::optional<fs::path> labels_out;
    std::optional<fs::path> clustered_out;
    std::optional<fs::path> centroids_out;
    std::string cluster_column;
    std::string tag = "mpi";
};

struct Dataset {
    std::vector<std::string> feature_names;
    std::vector<float> values;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct KMeansResult {
    std::vector<float> centroids;
    std::vector<std::uint64_t> local_labels;
    double inertia = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
    double communication_ms = 0.0;
    double compute_ms = 0.0;
};

struct RunMetrics {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t k = 0;
    std::size_t max_iter = 0;
    double tolerance = 0.0;
    unsigned int seed = 0;
    std::size_t limit = 0;
    std::size_t iterations = 0;
    bool converged = false;
    double inertia = 0.0;
    double load_ms = 0.0;
    double scatter_ms = 0.0;
    double compute_ms = 0.0;
    double clustering_ms = 0.0;
    double communication_ms = 0.0;
    double gather_ms = 0.0;
    double write_ms = 0.0;
    double total_ms = 0.0;
    int world_size = 1;
    std::string tag;
};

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
        oss
            << "Error: " << message << "\n\n"
            << "Usage:\n"
            << "  mpi_kmeans --input <csv> --k <clusters> [options]\n\n"
            << "Options:\n"
            << "  --max-iter <int>       Default: 100\n"
            << "  --tol <float>          Default: 1e-4\n"
            << "  --seed <int>           Default: 42\n"
            << "  --limit <rows>         Load only the first N rows. 0 means full dataset.\n"
            << "  --labels-out <csv>     Save cluster labels (root process only).\n"
            << "  --clustered-out <csv>  Shared output CSV that stores cluster columns.\n"
            << "  --cluster-column <str> Column name written into the shared output CSV.\n"
            << "  --centroids-out <csv>  Save centroid matrix (root process only).\n"
            << "  --tag <name>           Label used in metrics output.\n";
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
                config.k = static_cast<std::size_t>(std::stoull(require_value(arg)));
            }
            else if (arg == "--max-iter") {
                config.max_iter = static_cast<std::size_t>(std::stoull(require_value(arg)));
            }
            else if (arg == "--tol") {
                config.tolerance = std::stod(require_value(arg));
            }
            else if (arg == "--seed") {
                config.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
            }
            else if (arg == "--limit") {
                config.limit = static_cast<std::size_t>(std::stoull(require_value(arg)));
            }
            else if (arg == "--labels-out") {
                config.labels_out = fs::path(require_value(arg));
            }
            else if (arg == "--clustered-out") {
                config.clustered_out = fs::path(require_value(arg));
            }
            else if (arg == "--cluster-column" || arg == "-cluster-column") {
                config.cluster_column = require_value(arg);
            }
            else if (arg == "--centroids-out") {
                config.centroids_out = fs::path(require_value(arg));
            }
            else if (arg == "--tag") {
                config.tag = require_value(arg);
            }
            else {
                usage_error("Unknown argument: " + arg);
            }
        }

        if (config.input_csv.empty()) {
            usage_error("--input is required");
        }
        if (config.k == 0) {
            usage_error("--k must be greater than zero");
        }
        return config;
    }

    std::string csv_escape(const std::string& value) {
        if (value.find_first_of(",\"\n\r") == std::string::npos) {
            return value;
        }
        std::string escaped = "\"";
        for (char ch : value) {
            if (ch == '"') {
                escaped += "\"\"";
            }
            else {
                escaped.push_back(ch);
            }
        }
        escaped.push_back('"');
        return escaped;
    }

    Dataset load_dataset(const fs::path& path, std::size_t limit) {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("Failed to open input file: " + path.string());
        }

        std::string header_line;
        if (!std::getline(file, header_line)) {
            throw std::runtime_error("Input file is empty: " + path.string());
        }
        if (!header_line.empty() && header_line.back() == '\r') {
            header_line.pop_back();
        }

        Dataset dataset;
        dataset.feature_names = parse_csv_line(header_line);
        dataset.cols = dataset.feature_names.size();
        if (dataset.cols == 0) {
            throw std::runtime_error("No columns found in input file: " + path.string());
        }
        if (limit > 0) {
            dataset.values.reserve(limit * dataset.cols);
        }

        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }

            const std::vector<std::string> fields = parse_csv_line(line);
            if (fields.size() != dataset.cols) {
                std::ostringstream oss;
                oss << "Malformed row " << (dataset.rows + 2)
                    << ": expected " << dataset.cols
                    << " columns but found " << fields.size();
                throw std::runtime_error(oss.str());
            }

            for (const std::string& field : fields) {
                dataset.values.push_back(std::stof(field));
            }

            ++dataset.rows;
            if (limit > 0 && dataset.rows >= limit) {
                break;
            }
        }

        if (dataset.rows == 0) {
            throw std::runtime_error("No data rows loaded from input file");
        }
        return dataset;
    }

    double squared_distance(
        const std::vector<float>& data,
        std::size_t data_offset,
        const std::vector<float>& centroids,
        std::size_t centroid_offset,
        std::size_t dims
    ) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dims; ++d) {
            const double diff =
                static_cast<double>(data[data_offset + d]) -
                static_cast<double>(centroids[centroid_offset + d]);
            sum += diff * diff;
        }
        return sum;
    }

    std::size_t rows_for_rank(std::size_t rows, int world_size, int rank) {
        const std::size_t base = rows / static_cast<std::size_t>(world_size);
        const std::size_t rem = rows % static_cast<std::size_t>(world_size);
        return base + ((static_cast<std::size_t>(rank) < rem) ? 1u : 0u);
    }

    KMeansResult run_kmeans_distributed(
        const std::vector<float>& local_values,
        std::size_t local_rows,
        std::size_t dims,
        std::size_t global_rows,
        std::vector<float> centroids,
        const Config& config,
        int /*rank*/
    ) {
        if (config.k > global_rows) {
            throw std::runtime_error("k cannot be larger than the number of rows");
        }

        std::vector<std::uint64_t> local_labels(local_rows, 0);
        std::vector<float> local_sums(config.k * dims, 0.0f);
        std::vector<float> global_sums(config.k * dims, 0.0f);
        std::vector<std::uint64_t> local_counts(config.k, 0);
        std::vector<std::uint64_t> global_counts(config.k, 0);
        std::vector<float> new_centroids(config.k * dims, 0.0f);

        KMeansResult result;
        double comm_ms = 0.0;
        double compute_ms = 0.0;
        const double tol_sq = config.tolerance * config.tolerance;

        for (std::size_t iter = 0; iter < config.max_iter; ++iter) {
            std::fill(local_sums.begin(), local_sums.end(), 0.0f);
            std::fill(local_counts.begin(), local_counts.end(), 0);
            const auto compute_start = Clock::now();
            for (std::size_t row = 0; row < local_rows; ++row) {
                const std::size_t row_offset = row * dims;
                std::size_t best_cluster = 0;
                double best_distance = std::numeric_limits<double>::max();

                for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                    const double distance = squared_distance(
                        local_values, row_offset, centroids, cluster * dims, dims
                    );
                    if (distance < best_distance) {
                        best_distance = distance;
                        best_cluster = cluster;
                    }
                }

                local_labels[row] = static_cast<std::uint64_t>(best_cluster);
                ++local_counts[best_cluster];

                const std::size_t centroid_offset = best_cluster * dims;
                for (std::size_t d = 0; d < dims; ++d) {
                    local_sums[centroid_offset + d] += local_values[row_offset + d];
                }
            }
            const auto compute_end = Clock::now();
            compute_ms += std::chrono::duration<double, std::milli>(
                compute_end - compute_start
            ).count();

            const auto comm_start = Clock::now();
            MPI_Allreduce(
                local_sums.data(),
                global_sums.data(),
                static_cast<int>(global_sums.size()),
                MPI_FLOAT,
                MPI_SUM,
                MPI_COMM_WORLD
            );

            MPI_Allreduce(
                local_counts.data(),
                global_counts.data(),
                static_cast<int>(global_counts.size()),
                MPI_UINT64_T,
                MPI_SUM,
                MPI_COMM_WORLD
            );
            const auto comm_end = Clock::now();
            comm_ms += std::chrono::duration<double, std::milli>(comm_end - comm_start).count();

            for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                const std::size_t offset = cluster * dims;
                if (global_counts[cluster] == 0) {
                    for (std::size_t d = 0; d < dims; ++d) {
                        new_centroids[offset + d] = centroids[offset + d];
                    }
                    continue;
                }

                const float inv = 1.0f / static_cast<float>(global_counts[cluster]);
                for (std::size_t d = 0; d < dims; ++d) {
                    new_centroids[offset + d] = global_sums[offset + d] * inv;
                }
            }

            double max_shift_sq = 0.0;
            for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                const double shift_sq = squared_distance(
                    centroids, cluster * dims, new_centroids, cluster * dims, dims
                );
                if (shift_sq > max_shift_sq) {
                    max_shift_sq = shift_sq;
                }
            }

            centroids.swap(new_centroids);
            result.iterations = iter + 1;

            if (max_shift_sq <= tol_sq) {
                result.converged = true;
                break;
            }
        }

        double local_inertia = 0.0;
        for (std::size_t row = 0; row < local_rows; ++row) {
            const std::size_t row_offset = row * dims;
            std::size_t best_cluster = 0;
            double best_distance = std::numeric_limits<double>::max();

            for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                const double distance = squared_distance(
                    local_values, row_offset, centroids, cluster * dims, dims
                );
                if (distance < best_distance) {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }

            local_labels[row] = static_cast<std::uint64_t>(best_cluster);
            local_inertia += best_distance;
        }

        double global_inertia = 0.0;
        const auto inertia_comm_start = Clock::now();
        MPI_Allreduce(&local_inertia, &global_inertia, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        const auto inertia_comm_end = Clock::now();
        comm_ms += std::chrono::duration<double, std::milli>(
            inertia_comm_end - inertia_comm_start
        ).count();

        result.communication_ms = comm_ms;
        result.compute_ms = compute_ms;
        result.centroids = std::move(centroids);
        result.local_labels = std::move(local_labels);
        result.inertia = global_inertia;
        return result;
    }

    void write_labels_csv(const fs::path& path, const std::vector<std::uint64_t>& labels) {
        std::ofstream out(path);
        if (!out) {
            throw std::runtime_error("Failed to write labels file: " + path.string());
        }
        out << "row_index,cluster\n";
        for (std::size_t row = 0; row < labels.size(); ++row) {
            out << row << ',' << labels[row] << '\n';
        }
    }

    void write_clustered_csv(
        const fs::path& clustered_path,
        const std::string& column_name,
        const std::vector<std::uint64_t>& labels
    ) {
        std::ifstream fin(clustered_path);
        if (!fin) {
            throw std::runtime_error("Failed to open clustered CSV for reading: " + clustered_path.string());
        }

        std::string header_line;
        if (!std::getline(fin, header_line)) {
            throw std::runtime_error("Clustered CSV is empty: " + clustered_path.string());
        }
        if (!header_line.empty() && header_line.back() == '\r') {
            header_line.pop_back();
        }

        std::vector<std::string> headers = parse_csv_line(header_line);
        int col_index = -1;
        const int num_cols = static_cast<int>(headers.size());
        for (std::size_t i = 0; i < headers.size(); ++i) {
            if (headers[i] == column_name) {
                col_index = static_cast<int>(i);
                break;
            }
        }

        std::vector<std::string> lines;
        lines.reserve(labels.size());
        std::string line;
        while (std::getline(fin, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            lines.push_back(std::move(line));
        }
        fin.close();

        constexpr std::size_t BUF_SZ = 1 << 20;
        std::vector<char> obuf(BUF_SZ);

        std::ofstream fout(clustered_path);
        if (!fout) {
            throw std::runtime_error("Failed to open clustered CSV for writing: " + clustered_path.string());
        }
        fout.rdbuf()->pubsetbuf(obuf.data(), BUF_SZ);

        if (col_index < 0) {
            fout << header_line << ',' << column_name << '\n';
        }
        else {
            fout << header_line << '\n';
        }

        const bool is_last_col = (col_index == num_cols - 1);
        for (std::size_t row = 0; row < lines.size(); ++row) {
            const std::string& raw = lines[row];
            const std::uint64_t label = (row < labels.size()) ? labels[row] : 0;

            if (col_index < 0) {
                fout << raw << ',' << label << '\n';
            }
            else {
                std::size_t col_start = 0;
                int commas_seen = 0;
                for (std::size_t i = 0; i < raw.size() && commas_seen < col_index; ++i) {
                    if (raw[i] == ',') {
                        ++commas_seen;
                    }
                    if (commas_seen == col_index) {
                        col_start = i + 1;
                        break;
                    }
                }
                if (col_index == 0) {
                    col_start = 0;
                }

                std::size_t col_end = raw.size();
                if (!is_last_col) {
                    col_end = raw.find(',', col_start);
                    if (col_end == std::string::npos) {
                        col_end = raw.size();
                    }
                }

                fout.write(raw.data(), static_cast<std::streamsize>(col_start));
                fout << label;
                if (col_end < raw.size()) {
                    fout.write(raw.data() + col_end, static_cast<std::streamsize>(raw.size() - col_end));
                }
                fout << '\n';
            }
        }
    }

    fs::path default_clustered_output_path(const Config& config) {
        std::ostringstream name;
        name << "traffic_accidents_clustered_k" << config.k << ".csv";
        return config.input_csv.parent_path() / name.str();
    }

    std::string resolve_cluster_column(const Config& config) {
        if (!config.cluster_column.empty()) {
            return config.cluster_column;
        }
        return "cluster_mpi";
    }

    void ensure_clustered_csv_exists(const fs::path& input_csv, const fs::path& clustered_csv) {
        if (fs::exists(clustered_csv)) {
            return;
        }
        if (input_csv == clustered_csv) {
            return;
        }

        const fs::path parent = clustered_csv.parent_path();
        if (!parent.empty()) {
            fs::create_directories(parent);
        }

        if (!fs::copy_file(input_csv, clustered_csv, fs::copy_options::overwrite_existing)) {
            throw std::runtime_error("Failed to create clustered CSV from input: " + clustered_csv.string());
        }
    }

    void write_centroids_csv(
        const fs::path& path,
        const std::vector<std::string>& feature_names,
        const std::vector<float>& centroids,
        std::size_t k
    ) {
        const std::size_t dims = feature_names.size();
        std::ofstream out(path);
        if (!out) {
            throw std::runtime_error("Failed to write centroids file: " + path.string());
        }

        out << "cluster";
        for (const std::string& name : feature_names) {
            out << ',' << csv_escape(name);
        }
        out << '\n';

        out << std::fixed << std::setprecision(6);
        for (std::size_t cluster = 0; cluster < k; ++cluster) {
            out << cluster;
            const std::size_t offset = cluster * dims;
            for (std::size_t d = 0; d < dims; ++d) {
                out << ',' << centroids[offset + d];
            }
            out << '\n';
        }
    }

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Hostname for this MPI process/node (used for debug prints).
    char hostname[MPI_MAX_PROCESSOR_NAME];
    int hostname_len = 0;
    MPI_Get_processor_name(hostname, &hostname_len);
    if (hostname_len < MPI_MAX_PROCESSOR_NAME) {
        hostname[hostname_len] = '\0';
    }
    else {
        hostname[MPI_MAX_PROCESSOR_NAME - 1] = '\0';
    }

    try {
        const auto total_start = Clock::now();
        const Config config = parse_args(argc, argv);

        Dataset global_dataset;
        double load_ms = 0.0;
        if (rank == 0) {
            const auto load_start = Clock::now();
            global_dataset = load_dataset(config.input_csv, config.limit);
            const auto load_end = Clock::now();
            load_ms = std::chrono::duration<double, std::milli>(load_end - load_start).count();
        }

        std::uint64_t rows_u64 = static_cast<std::uint64_t>(global_dataset.rows);
        std::uint64_t cols_u64 = static_cast<std::uint64_t>(global_dataset.cols);
        MPI_Bcast(&rows_u64, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Bcast(&cols_u64, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Bcast(&load_ms, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        const std::size_t global_rows = static_cast<std::size_t>(rows_u64);
        const std::size_t dims = static_cast<std::size_t>(cols_u64);

        if (global_rows == 0 || dims == 0) {
            throw std::runtime_error("Dataset broadcast failed: zero rows or columns");
        }
        if (config.k > global_rows) {
            throw std::runtime_error("k cannot be larger than the number of rows");
        }

        std::vector<float> initial_centroids(config.k * dims, 0.0f);
        if (rank == 0) {
            std::mt19937 rng(config.seed);
            std::uniform_int_distribution<std::size_t> dist(0, global_rows - 1);
            std::unordered_set<std::size_t> chosen_rows;
            chosen_rows.reserve(config.k);

            for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                std::size_t row_index = dist(rng);
                while (!chosen_rows.insert(row_index).second) {
                    row_index = dist(rng);
                }

                const std::size_t src = row_index * dims;
                const std::size_t dst = cluster * dims;
                std::copy_n(
                    global_dataset.values.begin() + static_cast<std::ptrdiff_t>(src),
                    dims,
                    initial_centroids.begin() + static_cast<std::ptrdiff_t>(dst)
                );
            }
        }

        MPI_Bcast(
            initial_centroids.data(),
            static_cast<int>(initial_centroids.size()),
            MPI_FLOAT,
            0,
            MPI_COMM_WORLD
        );

        const std::size_t local_rows = rows_for_rank(global_rows, world_size, rank);
        std::vector<float> local_values(local_rows * dims, 0.0f);

        std::vector<int> sendcounts(world_size);
        std::vector<int> displs(world_size);

        std::size_t offset = 0;
        for (int r = 0; r < world_size; r++) {
            std::size_t rr = rows_for_rank(global_rows, world_size, r) * dims;
            sendcounts[r] = static_cast<int>(rr);
            displs[r] = static_cast<int>(offset);
            offset += rr;
        }


        const auto scatter_start = Clock::now();

        MPI_Scatterv(
            rank == 0 ? global_dataset.values.data() : nullptr,
            rank == 0 ? sendcounts.data() : nullptr,
            rank == 0 ? displs.data() : nullptr,
            MPI_FLOAT,
            local_values.data(),
            static_cast<int>(local_values.size()),
            MPI_FLOAT,
            0,
            MPI_COMM_WORLD
        );

        const auto scatter_end = Clock::now();

        double scatter_ms =
            std::chrono::duration<double, std::milli>(scatter_end - scatter_start).count();

        // Debug mapping: gather each rank's (hostname, [start-end]) to root.
        // This tells you which process ran on which PC when running across multiple nodes.
        {
            size_t start = 0;
            for (int r = 0; r < rank; r++) {
                start += rows_for_rank(global_rows, world_size, r);
            }
            const size_t end = (local_rows > 0) ? (start + local_rows - 1) : start;

            const unsigned long long start_u64 = static_cast<unsigned long long>(start);
            const unsigned long long end_u64 = static_cast<unsigned long long>(end);
            const int local_rows_i = static_cast<int>(local_rows);

            std::vector<unsigned long long> starts;
            std::vector<unsigned long long> ends;
            std::vector<int> rows_per_rank;
            std::vector<char> hostbuf;
            if (rank == 0) {
                starts.resize(static_cast<std::size_t>(world_size));
                ends.resize(static_cast<std::size_t>(world_size));
                rows_per_rank.resize(static_cast<std::size_t>(world_size));
                hostbuf.resize(static_cast<std::size_t>(world_size) * MPI_MAX_PROCESSOR_NAME);
            }

            MPI_Gather(
                &start_u64,
                1,
                MPI_UINT64_T,
                rank == 0 ? starts.data() : nullptr,
                1,
                MPI_UINT64_T,
                0,
                MPI_COMM_WORLD
            );
            MPI_Gather(
                &end_u64,
                1,
                MPI_UINT64_T,
                rank == 0 ? ends.data() : nullptr,
                1,
                MPI_UINT64_T,
                0,
                MPI_COMM_WORLD
            );
            MPI_Gather(
                &local_rows_i,
                1,
                MPI_INT,
                rank == 0 ? rows_per_rank.data() : nullptr,
                1,
                MPI_INT,
                0,
                MPI_COMM_WORLD
            );
            MPI_Gather(
                hostname,
                MPI_MAX_PROCESSOR_NAME,
                MPI_CHAR,
                rank == 0 ? hostbuf.data() : nullptr,
                MPI_MAX_PROCESSOR_NAME,
                MPI_CHAR,
                0,
                MPI_COMM_WORLD
            );

            if (rank == 0) {
                for (int r = 0; r < world_size; ++r) {
                    const char* h = hostbuf.data() + static_cast<std::size_t>(r) * MPI_MAX_PROCESSOR_NAME;
                    std::cout << "process " << r
                        << " on " << h
                        << " handled " << rows_per_rank[static_cast<std::size_t>(r)] << " rows"
                        << " [" << starts[static_cast<std::size_t>(r)] << " - " << ends[static_cast<std::size_t>(r)] << "]"
                        << std::endl;
                }
            }
        }

        const auto clustering_start = Clock::now();
        KMeansResult result = run_kmeans_distributed(
            local_values, local_rows, dims, global_rows, std::move(initial_centroids), config, rank
        );
        const auto clustering_end = Clock::now();

        std::vector<int> label_counts;
        std::vector<int> label_displs;
        if (rank == 0) {
            label_counts.resize(static_cast<std::size_t>(world_size), 0);
            label_displs.resize(static_cast<std::size_t>(world_size), 0);

            std::size_t row_offset = 0;
            for (int r = 0; r < world_size; ++r) {
                const std::size_t rr = rows_for_rank(global_rows, world_size, r);
                label_counts[static_cast<std::size_t>(r)] = static_cast<int>(rr);
                label_displs[static_cast<std::size_t>(r)] = static_cast<int>(row_offset);
                row_offset += rr;
            }
        }

        std::vector<std::uint64_t> all_labels;
        if (rank == 0) {
            all_labels.resize(global_rows);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const auto gather_start = Clock::now();

        MPI_Gatherv(
            result.local_labels.data(),
            static_cast<int>(result.local_labels.size()),
            MPI_UINT64_T,
            rank == 0 ? all_labels.data() : nullptr,
            rank == 0 ? label_counts.data() : nullptr,
            rank == 0 ? label_displs.data() : nullptr,
            MPI_UINT64_T,
            0,
            MPI_COMM_WORLD
        );

        MPI_Barrier(MPI_COMM_WORLD);
        const auto gather_end = Clock::now();

        double gather_ms =
            std::chrono::duration<double, std::milli>(gather_end - gather_start).count();

        if (rank == 0) {
            const fs::path clustered_csv =
                config.clustered_out ? *config.clustered_out : default_clustered_output_path(config);

            const std::string cluster_column = resolve_cluster_column(config);

            const auto write_start = Clock::now();

            RunMetrics metrics;
            metrics.rows = global_rows;
            metrics.cols = dims;
            metrics.k = config.k;
            metrics.max_iter = config.max_iter;
            metrics.tolerance = config.tolerance;
            metrics.seed = config.seed;
            metrics.limit = config.limit;
            metrics.iterations = result.iterations;
            metrics.converged = result.converged;
            metrics.inertia = result.inertia;
            metrics.load_ms = load_ms;
            metrics.scatter_ms = scatter_ms;
            metrics.compute_ms = result.compute_ms;
            metrics.clustering_ms =
                std::chrono::duration<double, std::milli>(clustering_end - clustering_start).count();
            metrics.communication_ms = result.communication_ms;
            metrics.gather_ms = gather_ms;
            metrics.world_size = world_size;
            metrics.tag = config.tag;

            if (config.labels_out) {
                write_labels_csv(*config.labels_out, all_labels);
            }

            ensure_clustered_csv_exists(config.input_csv, clustered_csv);
            write_clustered_csv(clustered_csv, cluster_column, all_labels);

            if (config.centroids_out) {
                write_centroids_csv(*config.centroids_out, global_dataset.feature_names, result.centroids, config.k);
            }

            const auto write_end = Clock::now();
            const auto total_end = Clock::now();
            metrics.write_ms = std::chrono::duration<double, std::milli>(write_end - write_start).count();
            metrics.total_ms =
                metrics.load_ms +
                metrics.scatter_ms +
                metrics.clustering_ms +
                metrics.gather_ms +
                metrics.write_ms;

            std::cout << std::fixed << std::setprecision(3);
            std::cout << "MPI k-means completed\n";
            std::cout << "Input:         " << config.input_csv.string() << '\n';
            std::cout << "Clustered CSV: " << clustered_csv.string() << '\n';
            std::cout << "Cluster col:   " << cluster_column << '\n';
            std::cout << "Rows:          " << metrics.rows << '\n';
            std::cout << "Features:      " << metrics.cols << '\n';
            std::cout << "k:             " << metrics.k << '\n';
            std::cout << "Processes:     " << metrics.world_size << '\n';
            std::cout << "Iterations:    " << metrics.iterations
                << (metrics.converged ? " (converged)" : " (hit max_iter)") << '\n';
            std::cout << "Inertia:       " << metrics.inertia << '\n';

            std::cout << "\nTiming Breakdown\n";
            std::cout << "-----------------------------\n";
            std::cout << "Load time:     " << metrics.load_ms << " ms\n";
            std::cout << "Scatter time:  " << metrics.scatter_ms << " ms\n";
            std::cout << "Compute time:  " << metrics.compute_ms << " ms\n";
            std::cout << "Comm time:     " << metrics.communication_ms << " ms\n";
            std::cout << "Gather time:   " << metrics.gather_ms << " ms\n";
            std::cout << "Write time:    " << metrics.write_ms << " ms\n";
            std::cout << "Cluster time:  " << metrics.clustering_ms << " ms\n";
            std::cout << "Total time:    " << metrics.total_ms << " ms\n";
        }

        MPI_Finalize();
        return 0;
    }
    catch (const std::exception& ex) {
        if (rank == 0) {
            std::cerr << ex.what() << '\n';
        }
        MPI_Finalize();
        return 1;
    }
}