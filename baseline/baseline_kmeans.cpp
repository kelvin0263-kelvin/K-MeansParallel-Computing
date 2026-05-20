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


// store the configuration parameters that passed via command line arguments
struct Config {
    fs::path input_csv;
    std::size_t k = 0;
    std::size_t max_iter = 100;
    double tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t limit = 0;
    std::optional<fs::path> clustered_out;
    std::string cluster_column;
};

// store the loaded dataset from the input CSV file
struct Dataset {
    std::vector<std::string> feature_names;
    std::vector<float> values;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// store the results of the k-means clustering process
struct KMeansResult {
    std::vector<float> centroids;
    std::vector<std::size_t> labels;
    double inertia = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
    double clustering_ms = 0.0;
};


// store the metrics and parameters of a single run, used for outputting to metrics.CSV file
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
    double clustering_ms = 0.0;
    double write_ms = 0.0;
    double total_ms = 0.0;
};

namespace {


    // function to parse a single line of CSV, handling quoted fields and commas inside quotes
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

    // function to print usage information and throw an error
    [[noreturn]] void usage_error(const std::string& message) {
        std::ostringstream oss;
        oss
            << "Error: " << message << "\n\n"
            << "Usage:\n"
            << "  baseline_kmeans --input <csv> --k <clusters> [options]\n\n"
            << "Options:\n"
            << "  --max-iter <int>       Default: 100\n"
            << "  --tol <float>          Default: 1e-4\n"
            << "  --seed <int>           Default: 42\n"
            << "  --limit <rows>         Load only the first N rows. 0 means full dataset.\n"
            << "  --clustered-out <csv>  Shared output CSV that stores cluster columns.\n"
            << "  --cluster-column <n>   Column name written into the shared output CSV.\n";
        throw std::runtime_error(oss.str());
    }

    // function to parse command line arguments into a Config struct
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
            else if (arg == "--clustered-out") {
                config.clustered_out = fs::path(require_value(arg));
            }
            else if (arg == "--cluster-column") {
                config.cluster_column = require_value(arg);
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

    // function to load a dataset from a CSV file, returning a Dataset struct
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

    // function to compute the squared Euclidean distance between a data point and a centroid
    double squared_distance(
        const std::vector<float>& data,
        std::size_t data_offset,
        const std::vector<float>& centroids,
        std::size_t centroid_offset,
        std::size_t dims
    ) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dims; ++d) {
            const double diff = static_cast<double>(data[data_offset + d]) -
                static_cast<double>(centroids[centroid_offset + d]);
            sum += diff * diff;
        }
        return sum;
    }


    // function to perform k-means clustering on the given dataset with the specified configuration, returning a KMeansResult struct
    KMeansResult run_kmeans(const Dataset& dataset, const Config& config) {
        if (config.k > dataset.rows) {
            throw std::runtime_error("k cannot be larger than the number of rows");
        }

        const std::size_t dims = dataset.cols;
        const std::size_t rows = dataset.rows;

        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<std::size_t> dist(0, rows - 1);


        // Step 2: Initialize centroids by randomly selecting k distinct rows from the dataset
        std::vector<float> centroids(config.k * dims, 0.0f);
        std::unordered_set<std::size_t> chosen_rows;
        chosen_rows.reserve(config.k);
        for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
            std::size_t row_index = dist(rng);
            while (!chosen_rows.insert(row_index).second) {
                row_index = dist(rng);
            }
            const std::size_t row_offset = row_index * dims;
            const std::size_t centroid_offset = cluster * dims;
            std::copy_n(dataset.values.begin() + static_cast<std::ptrdiff_t>(row_offset), dims,
                centroids.begin() + static_cast<std::ptrdiff_t>(centroid_offset));
        }

        std::vector<std::size_t> labels(rows, 0);
        std::vector<float> new_centroids(config.k * dims, 0.0f);
        std::vector<std::size_t> counts(config.k, 0);

        KMeansResult result;
        const auto clustering_start = Clock::now();

        // Step 3: Main k-means loop , assignment, update, and convergence check and repeat until convergence or max iterations reached
        for (std::size_t iter = 0; iter < config.max_iter; ++iter) {
            std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0);

            double inertia = 0.0;

            // Step 3.1: assign each data point to the nearest centroid
            for (std::size_t row = 0; row < rows; ++row) {
                const std::size_t row_offset = row * dims;

                std::size_t best_cluster = 0;
                double best_distance = std::numeric_limits<double>::max();
                for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                    // Core = compute the squared distance from this data point to the current centroid
                    const double distance = squared_distance(
                        dataset.values, row_offset, centroids, cluster * dims, dims
                    );
                    if (distance < best_distance) {
                        best_distance = distance;
                        best_cluster = cluster;
                    }
                }

                labels[row] = best_cluster;
                inertia += best_distance;
                ++counts[best_cluster];

                const std::size_t centroid_offset = best_cluster * dims;
                for (std::size_t d = 0; d < dims; ++d) {
                    new_centroids[centroid_offset + d] += dataset.values[row_offset + d];
                }
            }

            // update centroids by computing the mean of assigned points, and handle empty clusters by reinitializing to a random data point
            for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                if (counts[cluster] == 0) {
                    const std::size_t replacement_row = dist(rng);
                    const std::size_t row_offset = replacement_row * dims;
                    const std::size_t centroid_offset = cluster * dims;
                    std::copy_n(dataset.values.begin() + static_cast<std::ptrdiff_t>(row_offset), dims,
                        new_centroids.begin() + static_cast<std::ptrdiff_t>(centroid_offset));
                    counts[cluster] = 1;
                    continue;
                }

                const float inv_count = 1.0f / static_cast<float>(counts[cluster]);
                const std::size_t centroid_offset = cluster * dims;
                for (std::size_t d = 0; d < dims; ++d) {
                    new_centroids[centroid_offset + d] *= inv_count;
                }
            }

            // compute the maximum centroid shift to check for convergence
            double max_shift = 0.0;
            for (std::size_t cluster = 0; cluster < config.k; ++cluster) {
                const double shift = std::sqrt(squared_distance(
                    centroids, cluster * dims, new_centroids, cluster * dims, dims
                ));
                if (shift > max_shift) {
                    max_shift = shift;
                }
            }

            centroids.swap(new_centroids);
            result.iterations = iter + 1;
            result.inertia = inertia;

            if (max_shift <= config.tolerance) {
                result.converged = true;
                break;
            }
        }

        result.clustering_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - clustering_start
        ).count();

        result.centroids = std::move(centroids);
        result.labels = std::move(labels);
        return result;
    }

    // function to write cluster labels into the clustered CSV file as a named column.
    // If the column already exists, it is overridden; otherwise a new column is appended.
    //
    // ? FAST PATH: when the column already exists, we locate it by counting
    //   commas to find byte boundaries and do a direct string splice.
    void write_clustered_csv(
        const fs::path& clustered_path,
        const std::string& column_name,
        const std::vector<std::size_t>& labels
    ) {
        std::ifstream fin(clustered_path);
        if (!fin) {
            throw std::runtime_error("Failed to open clustered CSV for reading: " + clustered_path.string());
        }

        std::string header_line;
        if (!std::getline(fin, header_line)) {
            throw std::runtime_error("Clustered CSV is empty: " + clustered_path.string());
        }
        if (!header_line.empty() && header_line.back() == '\r') header_line.pop_back();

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
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            lines.push_back(std::move(line));
        }
        fin.close();

        // Use a large output buffer to minimise I/O syscalls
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
            const std::size_t label = (row < labels.size()) ? labels[row] : 0;

            if (col_index < 0) {
                fout << raw << ',' << label << '\n';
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

                fout.write(raw.data(), static_cast<std::streamsize>(col_start));
                fout << label;
                if (col_end < raw.size()) {
                    fout.write(raw.data() + col_end,
                        static_cast<std::streamsize>(raw.size() - col_end));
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
        return "cluster_baseline";
    }

    void ensure_clustered_csv_exists(const fs::path& input_csv,
        const fs::path& clustered_csv) {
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
            throw std::runtime_error(
                "Failed to create clustered CSV from input: " + clustered_csv.string());
        }
    }

}  // namespace
    // main function to execute the k-means clustering process based on command line arguments, and output results and metrics
int main(int argc, char** argv) {
    try {
        const auto total_start = Clock::now();

        // Step 1 read --k --max-iter --tol from command line arguments
        const Config config = parse_args(argc, argv);


        const auto load_start = Clock::now();
        const Dataset dataset = load_dataset(config.input_csv, config.limit);
        const auto load_end = Clock::now();

        const KMeansResult result = run_kmeans(dataset, config);

        const fs::path clustered_csv = config.clustered_out
            ? *config.clustered_out
            : default_clustered_output_path(config);
        const std::string cluster_column = resolve_cluster_column(config);

        // Ensure the shared comparison CSV exists, then update only this algorithm's column.
        const auto write_start = Clock::now();
        ensure_clustered_csv_exists(config.input_csv, clustered_csv);
        write_clustered_csv(clustered_csv, cluster_column, result.labels);
        const auto write_end = Clock::now();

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
            result.clustering_ms,
            std::chrono::duration<double, std::milli>(write_end - write_start).count(),
            std::chrono::duration<double, std::milli>(total_end - total_start).count(),
        };

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Baseline k-means completed\n";
        std::cout << "Input:       " << config.input_csv.string() << '\n';
        std::cout << "Clustered CSV:" << clustered_csv.string() << '\n';
        std::cout << "Cluster col: " << cluster_column << '\n';
        std::cout << "Rows:        " << dataset.rows << '\n';
        std::cout << "Features:    " << dataset.cols << '\n';
        std::cout << "k:           " << config.k << '\n';
        std::cout << "Iterations:  " << result.iterations
            << (result.converged ? " (converged)" : " (hit max_iter)") << '\n';
        std::cout << "Inertia:     " << result.inertia << '\n';
        std::cout << "Load time:   " << metrics.load_ms << " ms\n";
        std::cout << "Cluster time:" << metrics.clustering_ms << " ms\n";
        std::cout << "Write time:  " << metrics.write_ms << " ms\n";
        std::cout << "Total time:  " << metrics.total_ms << " ms\n";

        return 0;
    }
    catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
