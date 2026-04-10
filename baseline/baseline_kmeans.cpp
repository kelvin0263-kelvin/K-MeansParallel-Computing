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
    std::optional<fs::path> labels_out;
    std::optional<fs::path> centroids_out;
    std::optional<fs::path> metrics_out;
    std::string tag = "baseline";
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
    double total_ms = 0.0;
    std::string tag;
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
            } else {
                in_quotes = !in_quotes;
            }
        } else if (ch == ',' && !in_quotes) {
            fields.push_back(current);
            current.clear();
        } else {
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
        << "  --labels-out <csv>     Save cluster labels.\n"
        << "  --centroids-out <csv>  Save centroid matrix.\n"
        << "  --metrics-out <csv>    Append run metrics to a CSV file.\n"
        << "  --tag <name>           Label used in metrics output.\n";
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
        } else if (arg == "--k") {
            config.k = static_cast<std::size_t>(std::stoull(require_value(arg)));
        } else if (arg == "--max-iter") {
            config.max_iter = static_cast<std::size_t>(std::stoull(require_value(arg)));
        } else if (arg == "--tol") {
            config.tolerance = std::stod(require_value(arg));
        } else if (arg == "--seed") {
            config.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
        } else if (arg == "--limit") {
            config.limit = static_cast<std::size_t>(std::stoull(require_value(arg)));
        } else if (arg == "--labels-out") {
            config.labels_out = fs::path(require_value(arg));
        } else if (arg == "--centroids-out") {
            config.centroids_out = fs::path(require_value(arg));
        } else if (arg == "--metrics-out") {
            config.metrics_out = fs::path(require_value(arg));
        } else if (arg == "--tag") {
            config.tag = require_value(arg);
        } else {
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

    // function to escape a string for CSV output, adding quotes if it contains special characters
std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos) {
        return value;
    }
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') {
            escaped += "\"\"";
        } else {
            escaped.push_back(ch);
        }
    }
    escaped.push_back('"');
    return escaped;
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

    result.centroids = std::move(centroids);
    result.labels = std::move(labels);
    return result;
}


    // function to write cluster labels to a CSV file with "row_index,cluster" format
void write_labels_csv(const fs::path& path, const std::vector<std::size_t>& labels) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to write labels file: " + path.string());
    }

    out << "row_index,cluster\n";
    for (std::size_t row = 0; row < labels.size(); ++row) {
        out << row << ',' << labels[row] << '\n';
    }
}

    // function to write centroids to a CSV file, with the first column as "cluster" and the rest as feature values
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

    // function to append run metrics to a CSV file, adding a header if the file does not exist or is empty
void append_metrics_csv(const fs::path& path, const RunMetrics& metrics) {
    const bool write_header = !fs::exists(path) || fs::file_size(path) == 0;
    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to write metrics file: " + path.string());
    }

    if (write_header) {
        out << "tag,rows,cols,k,max_iter,tolerance,seed,limit,iterations,converged,inertia,load_ms,clustering_ms,total_ms\n";
    }

    out << csv_escape(metrics.tag) << ','
        << metrics.rows << ','
        << metrics.cols << ','
        << metrics.k << ','
        << metrics.max_iter << ','
        << metrics.tolerance << ','
        << metrics.seed << ','
        << metrics.limit << ','
        << metrics.iterations << ','
        << (metrics.converged ? 1 : 0) << ','
        << std::fixed << std::setprecision(6)
        << metrics.inertia << ','
        << metrics.load_ms << ','
        << metrics.clustering_ms << ','
        << metrics.total_ms << '\n';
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

        const auto clustering_start = Clock::now();
        const KMeansResult result = run_kmeans(dataset, config);
        const auto clustering_end = Clock::now();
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
            std::chrono::duration<double, std::milli>(clustering_end - clustering_start).count(),
            std::chrono::duration<double, std::milli>(total_end - total_start).count(),
            config.tag,
        };

        if (config.labels_out) {
            write_labels_csv(*config.labels_out, result.labels);
        }
        if (config.centroids_out) {
            write_centroids_csv(*config.centroids_out, dataset.feature_names, result.centroids, config.k);
        }
        if (config.metrics_out) {
            append_metrics_csv(*config.metrics_out, metrics);
        }

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Baseline k-means completed\n";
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

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
