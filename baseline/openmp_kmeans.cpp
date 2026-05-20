#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#if defined(_MSC_VER)
#include <malloc.h>
#endif
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

namespace fs = std::filesystem;

enum class Approach
{
    Serial,
    Parallel,
    Dynamic,
    Guided,
};

// store the configuration parameters that passed via command line arguments
struct Config
{
    fs::path input_csv;
    std::size_t k = 0;
    std::size_t max_iter = 100;
    double tolerance = 1e-4;
    unsigned int seed = 42;
    std::size_t limit = 0;
    Approach approach = Approach::Parallel;
    int threads = 0;
    int chunk = 0;
    std::optional<std::string> omp_proc_bind_override;
    std::optional<std::string> omp_places_override;
    std::optional<fs::path> labels_out;
    std::optional<fs::path> centroids_out;
    std::optional<fs::path> clustered_out;
    std::optional<fs::path> metrics_out;
    std::string cluster_column = "cluster";
    std::string tag = "openmp";
};

// store the loaded dataset from the input CSV file
struct Dataset
{
    std::vector<std::string> feature_names;
    std::vector<float> values;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// store the results of the k-means clustering process
struct KMeansResult
{
    std::vector<float> centroids;
    std::vector<std::size_t> labels;
    double inertia = 0.0;
    std::size_t iterations = 0;
    int threads_used = 1;
    bool converged = false;
    double clustering_ms = 0.0;
};

// store the metrics and parameters of a single run, used for outputting to metrics.CSV file
struct RunMetrics
{
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t k = 0;
    std::size_t max_iter = 0;
    double tolerance = 0.0;
    unsigned int seed = 0;
    std::size_t limit = 0;
    std::string approach;
    int threads = 0;
    int chunk = 0;
    std::string omp_proc_bind;
    std::string omp_places;
    std::size_t iterations = 0;
    bool converged = false;
    double inertia = 0.0;
    double load_ms = 0.0;
    double clustering_ms = 0.0;
    double write_ms = 0.0;
    double total_ms = 0.0;
    std::string tag;
};

namespace
{

    [[noreturn]] void usage_error(const std::string& message);
    void print_usage(std::ostream& out);

    std::string to_lower_copy(const std::string& value)
    {
        std::string lowered = value;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char ch)
            { return static_cast<char>(std::tolower(ch)); });
        return lowered;
    }

    Approach parse_approach(const std::string& value)
    {
        const std::string normalized = to_lower_copy(value);
        if (normalized == "serial")
        {
            return Approach::Serial;
        }
        if (normalized == "parallel" || normalized == "static")
        {
            return Approach::Parallel;
        }
        if (normalized == "dynamic")
        {
            return Approach::Dynamic;
        }
        if (normalized == "guided")
        {
            return Approach::Guided;
        }

        usage_error(
            "Invalid --approach value: " + value +
            ". Expected serial, parallel, dynamic, or guided.");
    }

    std::string approach_name(Approach approach)
    {
        switch (approach)
        {
        case Approach::Serial:
            return "serial";
        case Approach::Parallel:
            return "parallel";
        case Approach::Dynamic:
            return "dynamic";
        case Approach::Guided:
            return "guided";
        }
        return "parallel";
    }

    std::string schedule_name(Approach approach)
    {
        switch (approach)
        {
        case Approach::Serial:
            return "serial";
        case Approach::Parallel:
            return "static";
        case Approach::Dynamic:
            return "dynamic";
        case Approach::Guided:
            return "guided";
        }
        return "static";
    }

    bool is_parallel_approach(Approach approach)
    {
        return approach != Approach::Serial;
    }

    int effective_thread_count(int configured_threads)
    {
        return configured_threads > 0 ? configured_threads : omp_get_max_threads();
    }

    omp_sched_t omp_schedule_kind(Approach approach)
    {
        switch (approach)
        {
        case Approach::Parallel:
            return omp_sched_static;
        case Approach::Dynamic:
            return omp_sched_dynamic;
        case Approach::Guided:
            return omp_sched_guided;
        case Approach::Serial:
            return omp_sched_static;
        }
        return omp_sched_static;
    }

    // function to parse a single line of CSV, handling quoted fields and commas inside quotes
    std::vector<std::string> parse_csv_line(const std::string& line)
    {
        std::vector<std::string> fields;
        std::string current;
        bool in_quotes = false;

        for (std::size_t i = 0; i < line.size(); ++i)
        {
            const char ch = line[i];
            if (ch == '"')
            {
                if (in_quotes && i + 1 < line.size() && line[i + 1] == '"')
                {
                    current.push_back('"');
                    ++i;
                }
                else
                {
                    in_quotes = !in_quotes;
                }
            }
            else if (ch == ',' && !in_quotes)
            {
                fields.push_back(current);
                current.clear();
            }
            else
            {
                current.push_back(ch);
            }
        }

        fields.push_back(current);
        return fields;
    }

    // function to print usage information and throw an error
    void print_usage(std::ostream& out)
    {
        out
            << "Usage:\n"
            << "  openmp_kmeans --input <csv> --k <clusters> [options]\n\n"
            << "Options:\n"
            << "  --max-iter <int>       Default: 100\n"
            << "  --tol <float>          Default: 1e-4\n"
            << "  --seed <int>           Default: 42\n"
            << "  --limit <rows>         Load only the first N rows. 0 means full dataset.\n"
            << "  --approach <name>      serial, parallel, dynamic, or guided. Default: parallel\n"
            << "  --threads <int>        OpenMP thread count. 0 means omp_get_max_threads().\n"
            << "  --chunk <int>          Chunk size for the selected OpenMP schedule. 0 uses the runtime default.\n"
            << "  --static-chunk <int>   Backward-compatible alias for --chunk.\n"
            << "  --omp-proc-bind <val>  Override OMP_PROC_BIND for this run.\n"
            << "  --omp-places <val>     Override OMP_PLACES for this run.\n"
            << "  --labels-out <csv>     Save cluster labels.\n"
            << "  --centroids-out <csv>  Save centroid matrix.\n"
            << "  --clustered-out <csv>  Save the input rows with an appended cluster column.\n"
            << "  --cluster-column <name> Name of the appended cluster column. Default: cluster\n"
            << "  --metrics-out <csv>    Append run metrics to a CSV file.\n"
            << "  --tag <name>           Label used in metrics output.\n"
            << "  --help, -h             Show this help message.\n";
    }

    [[noreturn]] void usage_error(const std::string& message)
    {
        std::ostringstream oss;
        oss << "Error: " << message << "\n\n";
        print_usage(oss);
        throw std::runtime_error(oss.str());
    }

    [[noreturn]] void usage_exit_success()
    {
        print_usage(std::cout);
        std::exit(0);
    }

    // function to parse command line arguments into a Config struct
    Config parse_args(int argc, char** argv)
    {
        Config config;

        if (argc == 2)
        {
            const std::string arg = argv[1];
            if (arg == "--help" || arg == "-h")
            {
                usage_exit_success();
            }
        }

        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            auto require_value = [&](const std::string& flag) -> std::string
                {
                    if (i + 1 >= argc)
                    {
                        usage_error("Missing value for " + flag);
                    }
                    return argv[++i];
                };

            if (arg == "--input")
            {
                config.input_csv = require_value(arg);
            }
            else if (arg == "--k")
            {
                config.k = static_cast<std::size_t>(std::stoull(require_value(arg)));
            }
            else if (arg == "--max-iter")
            {
                config.max_iter = static_cast<std::size_t>(std::stoull(require_value(arg)));
            }
            else if (arg == "--tol")
            {
                config.tolerance = std::stod(require_value(arg));
            }
            else if (arg == "--seed")
            {
                config.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
            }
            else if (arg == "--limit")
            {
                config.limit = static_cast<std::size_t>(std::stoull(require_value(arg)));
            }
            else if (arg == "--approach")
            {
                config.approach = parse_approach(require_value(arg));
            }
            else if (arg == "--threads")
            {
                config.threads = std::stoi(require_value(arg));
            }
            else if (arg == "--chunk")
            {
                config.chunk = std::stoi(require_value(arg));
            }
            else if (arg == "--static-chunk")
            {
                config.chunk = std::stoi(require_value(arg));
            }
            else if (arg == "--omp-proc-bind")
            {
                config.omp_proc_bind_override = require_value(arg);
            }
            else if (arg == "--omp-places")
            {
                config.omp_places_override = require_value(arg);
            }
            else if (arg == "--labels-out")
            {
                config.labels_out = fs::path(require_value(arg));
            }
            else if (arg == "--centroids-out")
            {
                config.centroids_out = fs::path(require_value(arg));
            }
            else if (arg == "--clustered-out")
            {
                config.clustered_out = fs::path(require_value(arg));
            }
            else if (arg == "--cluster-column")
            {
                config.cluster_column = require_value(arg);
            }
            else if (arg == "--metrics-out")
            {
                config.metrics_out = fs::path(require_value(arg));
            }
            else if (arg == "--tag")
            {
                config.tag = require_value(arg);
            }
            else if (arg == "--help" || arg == "-h")
            {
                usage_exit_success();
            }
            else
            {
                usage_error("Unknown argument: " + arg);
            }
        }

        if (config.input_csv.empty())
        {
            usage_error("--input is required");
        }
        if (config.k == 0)
        {
            usage_error("--k must be greater than zero");
        }
        if (config.threads < 0)
        {
            usage_error("--threads must be zero or greater");
        }
        if (config.chunk < 0)
        {
            usage_error("--chunk must be zero or greater");
        }

        return config;
    }

    void set_process_env(const char* name, const std::string& value)
    {
#if defined(_WIN32)
        if (_putenv_s(name, value.c_str()) != 0)
        {
            throw std::runtime_error("Failed to set environment variable: " + std::string(name));
        }
#else
        if (setenv(name, value.c_str(), 1) != 0)
        {
            throw std::runtime_error("Failed to set environment variable: " + std::string(name));
        }
#endif
    }

    void apply_openmp_environment(const Config& config)
    {
        if (config.omp_proc_bind_override)
        {
            set_process_env("OMP_PROC_BIND", *config.omp_proc_bind_override);
        }
        if (config.omp_places_override)
        {
            set_process_env("OMP_PLACES", *config.omp_places_override);
        }
    }

    // function to escape a string for CSV output, adding quotes if it contains special characters
    std::string csv_escape(const std::string& value)
    {
        if (value.find_first_of(",\"\n\r") == std::string::npos)
        {
            return value;
        }
        std::string escaped = "\"";
        for (char ch : value)
        {
            if (ch == '"')
            {
                escaped += "\"\"";
            }
            else
            {
                escaped.push_back(ch);
            }
        }
        escaped.push_back('"');
        return escaped;
    }

    // function to load a dataset from a CSV file, returning a Dataset struct
    Dataset load_dataset(const fs::path& path, std::size_t limit, int load_threads)
    {
        std::ifstream file(path);
        if (!file)
        {
            throw std::runtime_error("Failed to open input file: " + path.string());
        }

        std::string header_line;
        if (!std::getline(file, header_line))
        {
            throw std::runtime_error("Input file is empty: " + path.string());
        }
        if (!header_line.empty() && header_line.back() == '\r')
        {
            header_line.pop_back();
        }

        Dataset dataset;
        dataset.feature_names = parse_csv_line(header_line);
        dataset.cols = dataset.feature_names.size();
        if (dataset.cols == 0)
        {
            throw std::runtime_error("No columns found in input file: " + path.string());
        }

        std::vector<std::string> raw_rows;
        if (limit > 0)
        {
            raw_rows.reserve(limit);
        }

        std::string line;
        while (std::getline(file, line))
        {
            if (!line.empty() && line.back() == '\r')
            {
                line.pop_back();
            }
            if (line.empty())
            {
                continue;
            }

            raw_rows.push_back(line);
            if (limit > 0 && raw_rows.size() >= limit)
            {
                break;
            }
        }

        dataset.rows = raw_rows.size();
        if (dataset.rows == 0)
        {
            throw std::runtime_error("No data rows loaded from input file");
        }

        dataset.values.resize(dataset.rows * dataset.cols);
        const bool use_parallel_parse = load_threads > 1 && dataset.rows >= 4096;

        if (!use_parallel_parse)
        {
            for (std::size_t row = 0; row < dataset.rows; ++row)
            {
                const std::vector<std::string> fields = parse_csv_line(raw_rows[row]);
                if (fields.size() != dataset.cols)
                {
                    std::ostringstream oss;
                    oss << "Malformed row " << (row + 2)
                        << ": expected " << dataset.cols
                        << " columns but found " << fields.size();
                    throw std::runtime_error(oss.str());
                }

                const std::size_t row_offset = row * dataset.cols;
                for (std::size_t col = 0; col < dataset.cols; ++col)
                {
                    dataset.values[row_offset + col] = std::stof(fields[col]);
                }
            }

            return dataset;
        }

        std::atomic<bool> parse_failed{ false };
        std::string parse_error;

#pragma omp parallel for schedule(static) num_threads(load_threads)
        for (std::ptrdiff_t signed_row = 0;
            signed_row < static_cast<std::ptrdiff_t>(dataset.rows);
            ++signed_row)
        {
            if (parse_failed.load(std::memory_order_relaxed))
            {
                continue;
            }

            const std::size_t row = static_cast<std::size_t>(signed_row);
            try
            {
                const std::vector<std::string> fields = parse_csv_line(raw_rows[row]);
                if (fields.size() != dataset.cols)
                {
                    std::ostringstream oss;
                    oss << "Malformed row " << (row + 2)
                        << ": expected " << dataset.cols
                        << " columns but found " << fields.size();
                    throw std::runtime_error(oss.str());
                }

                const std::size_t row_offset = row * dataset.cols;
                for (std::size_t col = 0; col < dataset.cols; ++col)
                {
                    dataset.values[row_offset + col] = std::stof(fields[col]);
                }
            }
            catch (const std::exception& ex)
            {
                bool expected = false;
                if (parse_failed.compare_exchange_strong(expected, true, std::memory_order_relaxed))
                {
#pragma omp critical
                    parse_error = ex.what();
                }
            }
        }

        if (parse_failed.load(std::memory_order_relaxed))
        {
            throw std::runtime_error(parse_error);
        }

        return dataset;
    }

    // function to compute the squared Euclidean distance between a data point and a centroid
    double squared_distance(
        const std::vector<float>& data,
        std::size_t data_offset,
        const std::vector<float>& centroids,
        std::size_t centroid_offset,
        std::size_t dims)
    {
        double sum = 0.0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+ : sum)
#endif
        for (std::size_t d = 0; d < dims; ++d)
        {
            const double diff = static_cast<double>(data[data_offset + d]) -
                static_cast<double>(centroids[centroid_offset + d]);
            sum += diff * diff;
        }
        return sum;
    }

    template <typename T>
    std::size_t cache_line_padded_size(std::size_t elements)
    {
        constexpr std::size_t cache_line_bytes = 64;
        const std::size_t elements_per_line =
            std::max<std::size_t>(1, cache_line_bytes / sizeof(T));
        return ((elements + elements_per_line - 1) / elements_per_line) * elements_per_line;
    }

    template <typename T, std::size_t Alignment>
    class AlignedAllocator
    {
    public:
        using value_type = T;

        AlignedAllocator() noexcept = default;

        template <typename U>
        AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

        template <typename U>
        struct rebind
        {
            using other = AlignedAllocator<U, Alignment>;
        };

        T* allocate(std::size_t n)
        {
            if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
            {
                throw std::bad_array_new_length();
            }

            void* ptr = nullptr;
#if defined(_MSC_VER)
            ptr = _aligned_malloc(n * sizeof(T), Alignment);
            if (ptr == nullptr)
            {
                throw std::bad_alloc();
            }
#else
            if (posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0)
            {
                throw std::bad_alloc();
            }
#endif
            return static_cast<T*>(ptr);
        }

        void deallocate(T* ptr, std::size_t) noexcept
        {
#if defined(_MSC_VER)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    };

    template <typename T, std::size_t Alignment, typename U, std::size_t OtherAlignment>
    bool operator==(const AlignedAllocator<T, Alignment>&, const AlignedAllocator<U, OtherAlignment>&)
    {
        return Alignment == OtherAlignment;
    }

    template <typename T, std::size_t Alignment, typename U, std::size_t OtherAlignment>
    bool operator!=(const AlignedAllocator<T, Alignment>& lhs, const AlignedAllocator<U, OtherAlignment>& rhs)
    {
        return !(lhs == rhs);
    }

    std::string env_value_or_unset(const char* name)
    {
        const char* value = std::getenv(name);
        return value == nullptr ? "unset" : value;
    }

    // function to perform k-means clustering on the given dataset with the specified configuration, returning a KMeansResult struct
    KMeansResult run_kmeans(const Dataset& dataset, const Config& config)
    {
        if (config.k > dataset.rows)
        {
            throw std::runtime_error("k cannot be larger than the number of rows");
        }

        const std::size_t dims = dataset.cols;
        const std::size_t rows = dataset.rows;
        const std::size_t centroid_values = config.k * dims;

        int thread_count = 1;
        if (is_parallel_approach(config.approach))
        {
            omp_set_dynamic(0);
            if (config.threads > 0)
            {
                omp_set_num_threads(config.threads);
            }

#pragma omp parallel
            {
#pragma omp single
                thread_count = omp_get_num_threads();
            }
        }

        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<std::size_t> dist(0, rows - 1);

        std::vector<float> centroids(centroid_values, 0.0f);
        std::unordered_set<std::size_t> chosen_rows;
        chosen_rows.reserve(config.k);
        for (std::size_t cluster = 0; cluster < config.k; ++cluster)
        {
            std::size_t row_index = dist(rng);
            while (!chosen_rows.insert(row_index).second)
            {
                row_index = dist(rng);
            }
            const std::size_t row_offset = row_index * dims;
            const std::size_t centroid_offset = cluster * dims;
            std::copy_n(dataset.values.begin() + static_cast<std::ptrdiff_t>(row_offset), dims,
                centroids.begin() + static_cast<std::ptrdiff_t>(centroid_offset));
        }

        std::vector<std::size_t> labels(rows, 0);
        std::vector<float> new_centroids(centroid_values, 0.0f);
        std::vector<std::size_t> counts(config.k, 0);
        const std::size_t sums_stride = cache_line_padded_size<double>(centroid_values);
        const std::size_t counts_stride = cache_line_padded_size<std::size_t>(config.k);
        std::vector<double, AlignedAllocator<double, 64>> thread_sums(
            static_cast<std::size_t>(thread_count) * sums_stride, 0.0);
        std::vector<std::size_t, AlignedAllocator<std::size_t, 64>> thread_counts(
            static_cast<std::size_t>(thread_count) * counts_stride, 0);

        KMeansResult result;
        result.threads_used = thread_count;
        const double clustering_start = omp_get_wtime();

        if (!is_parallel_approach(config.approach))
        {
            for (std::size_t iter = 0; iter < config.max_iter; ++iter)
            {
                std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
                std::fill(counts.begin(), counts.end(), 0);

                double inertia = 0.0;

                for (std::size_t row = 0; row < rows; ++row)
                {
                    const std::size_t row_offset = row * dims;

                    std::size_t best_cluster = 0;
                    double best_distance = std::numeric_limits<double>::max();
                    for (std::size_t cluster = 0; cluster < config.k; ++cluster)
                    {
                        const double distance = squared_distance(
                            dataset.values, row_offset, centroids, cluster * dims, dims);
                        if (distance < best_distance)
                        {
                            best_distance = distance;
                            best_cluster = cluster;
                        }
                    }

                    labels[row] = best_cluster;
                    inertia += best_distance;
                    ++counts[best_cluster];

                    const std::size_t centroid_offset = best_cluster * dims;
                    for (std::size_t d = 0; d < dims; ++d)
                    {
                        new_centroids[centroid_offset + d] += dataset.values[row_offset + d];
                    }
                }

                for (std::size_t cluster = 0; cluster < config.k; ++cluster)
                {
                    if (counts[cluster] == 0)
                    {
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
                    for (std::size_t d = 0; d < dims; ++d)
                    {
                        new_centroids[centroid_offset + d] *= inv_count;
                    }
                }

                double max_shift = 0.0;
                for (std::size_t cluster = 0; cluster < config.k; ++cluster)
                {
                    const double shift = std::sqrt(squared_distance(
                        centroids, cluster * dims, new_centroids, cluster * dims, dims));
                    if (shift > max_shift)
                    {
                        max_shift = shift;
                    }
                }

                centroids.swap(new_centroids);
                result.iterations = iter + 1;
                result.inertia = inertia;

                if (max_shift <= config.tolerance)
                {
                    result.converged = true;
                    break;
                }
            }

            result.centroids = std::move(centroids);
            result.labels = std::move(labels);
            result.clustering_ms = (omp_get_wtime() - clustering_start) * 1000.0;
            return result;
        }

        omp_set_schedule(omp_schedule_kind(config.approach), config.chunk);

        bool stop_requested = false;
        double iteration_inertia = 0.0;
        double max_shift = 0.0;
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            double* local_sums = thread_sums.data() + static_cast<std::size_t>(tid) * sums_stride;
            std::size_t* local_counts =
                thread_counts.data() + static_cast<std::size_t>(tid) * counts_stride;

            for (std::size_t iter = 0; iter < config.max_iter; ++iter)
            {
                std::fill(local_sums, local_sums + sums_stride, 0.0);
                std::fill(local_counts, local_counts + counts_stride, 0);

#pragma omp single
                {
                    std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
                    std::fill(counts.begin(), counts.end(), 0);
                    iteration_inertia = 0.0;
                    max_shift = 0.0;
                    stop_requested = false;
                }

#pragma omp for schedule(runtime) reduction(+ : iteration_inertia)
                for (std::ptrdiff_t signed_row = 0;
                    signed_row < static_cast<std::ptrdiff_t>(rows);
                    ++signed_row)
                {
                    const std::size_t row = static_cast<std::size_t>(signed_row);
                    const std::size_t row_offset = row * dims;

                    std::size_t best_cluster = 0;
                    double best_distance = std::numeric_limits<double>::max();
                    for (std::size_t cluster = 0; cluster < config.k; ++cluster)
                    {
                        const double distance = squared_distance(
                            dataset.values, row_offset, centroids, cluster * dims, dims);
                        if (distance < best_distance)
                        {
                            best_distance = distance;
                            best_cluster = cluster;
                        }
                    }

                    labels[row] = best_cluster;
                    iteration_inertia += best_distance;
                    ++local_counts[best_cluster];

                    const std::size_t centroid_offset = best_cluster * dims;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                    for (std::size_t d = 0; d < dims; ++d)
                    {
                        local_sums[centroid_offset + d] += dataset.values[row_offset + d];
                    }
                }

#pragma omp for schedule(static)
                for (std::ptrdiff_t signed_cluster = 0;
                    signed_cluster < static_cast<std::ptrdiff_t>(config.k);
                    ++signed_cluster)
                {
                    const std::size_t cluster = static_cast<std::size_t>(signed_cluster);
                    std::size_t total_count = 0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+ : total_count)
#endif
                    for (int worker = 0; worker < thread_count; ++worker)
                    {
                        total_count += thread_counts[
                            static_cast<std::size_t>(worker) * counts_stride + cluster
                        ];
                    }
                    counts[cluster] = total_count;
                }

#pragma omp for schedule(static)
                for (std::ptrdiff_t signed_value = 0;
                    signed_value < static_cast<std::ptrdiff_t>(centroid_values);
                    ++signed_value)
                {
                    const std::size_t value_index = static_cast<std::size_t>(signed_value);
                    const std::size_t cluster = value_index / dims;
                    if (counts[cluster] == 0)
                    {
                        continue;
                    }

                    double sum = 0.0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+ : sum)
#endif
                    for (int worker = 0; worker < thread_count; ++worker)
                    {
                        sum += thread_sums[
                            static_cast<std::size_t>(worker) * sums_stride + value_index
                        ];
                    }
                    new_centroids[value_index] = static_cast<float>(
                        sum / static_cast<double>(counts[cluster])
                        );
                }

#pragma omp single
                {
                    for (std::size_t cluster = 0; cluster < config.k; ++cluster)
                    {
                        if (counts[cluster] != 0)
                        {
                            continue;
                        }

                        const std::size_t replacement_row = dist(rng);
                        const std::size_t row_offset = replacement_row * dims;
                        const std::size_t centroid_offset = cluster * dims;
                        std::copy_n(
                            dataset.values.begin() + static_cast<std::ptrdiff_t>(row_offset),
                            dims,
                            new_centroids.begin() + static_cast<std::ptrdiff_t>(centroid_offset)
                        );
                        counts[cluster] = 1;
                    }
                }

#pragma omp for reduction(max : max_shift)
                for (std::ptrdiff_t signed_cluster = 0;
                    signed_cluster < static_cast<std::ptrdiff_t>(config.k);
                    ++signed_cluster)
                {
                    const std::size_t cluster = static_cast<std::size_t>(signed_cluster);
                    const double shift = std::sqrt(squared_distance(
                        centroids, cluster * dims, new_centroids, cluster * dims, dims
                    ));
                    if (shift > max_shift)
                    {
                        max_shift = shift;
                    }
                }

#pragma omp single
                {
                    centroids.swap(new_centroids);
                    result.iterations = iter + 1;
                    result.inertia = iteration_inertia;

                    if (max_shift <= config.tolerance)
                    {
                        result.converged = true;
                        stop_requested = true;
                    }
                }

                if (stop_requested)
                {
                    break;
                }
            }
        }

        result.centroids = std::move(centroids);
        result.labels = std::move(labels);
        result.clustering_ms = (omp_get_wtime() - clustering_start) * 1000.0;
        return result;
    }

    // function to write cluster labels to a CSV file with "row_index,cluster" format
    void write_labels_csv(const fs::path& path, const std::vector<std::size_t>& labels)
    {
        std::ofstream out(path);
        if (!out)
        {
            throw std::runtime_error("Failed to write labels file: " + path.string());
        }

        out << "row_index,cluster\n";
        for (std::size_t row = 0; row < labels.size(); ++row)
        {
            out << row << ',' << labels[row] << '\n';
        }
    }

    // function to write centroids to a CSV file, with the first column as "cluster" and the rest as feature values
    void write_centroids_csv(
        const fs::path& path,
        const std::vector<std::string>& feature_names,
        const std::vector<float>& centroids,
        std::size_t k)
    {
        const std::size_t dims = feature_names.size();

        std::ofstream out(path);
        if (!out)
        {
            throw std::runtime_error("Failed to write centroids file: " + path.string());
        }

        out << "cluster";
        for (const std::string& name : feature_names)
        {
            out << ',' << csv_escape(name);
        }
        out << '\n';

        out << std::fixed << std::setprecision(6);
        for (std::size_t cluster = 0; cluster < k; ++cluster)
        {
            out << cluster;
            const std::size_t offset = cluster * dims;
            for (std::size_t d = 0; d < dims; ++d)
            {
                out << ',' << centroids[offset + d];
            }
            out << '\n';
        }
    }

    void write_clustered_csv(
        const fs::path& output_path,
        const std::string& cluster_column,
        const std::vector<std::size_t>& labels,
        const fs::path& input_path)
    {
        std::ifstream in(input_path);
        if (!in)
        {
            throw std::runtime_error("Failed to open input file for clustered output: " + input_path.string());
        }

        std::ofstream out(output_path);
        if (!out)
        {
            throw std::runtime_error("Failed to write clustered output file: " + output_path.string());
        }

        std::string line;
        if (!std::getline(in, line))
        {
            throw std::runtime_error("Input file is empty: " + input_path.string());
        }
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }

        out << line << ',' << csv_escape(cluster_column) << '\n';

        std::size_t row_index = 0;
        while (row_index < labels.size() && std::getline(in, line))
        {
            if (!line.empty() && line.back() == '\r')
            {
                line.pop_back();
            }
            if (line.empty())
            {
                continue;
            }

            out << line << ',' << labels[row_index] << '\n';
            ++row_index;
        }

        if (row_index != labels.size())
        {
            std::ostringstream oss;
            oss << "Clustered output row count mismatch: wrote " << row_index
                << " rows for " << labels.size() << " labels";
            throw std::runtime_error(oss.str());
        }
    }

    fs::path ensure_clustered_csv_exists(const fs::path& input_path, const fs::path& output_path)
    {
        if (input_path == output_path)
        {
            throw std::runtime_error("--clustered-out must be different from --input");
        }

        const fs::path parent = output_path.parent_path();
        if (!parent.empty())
        {
            fs::create_directories(parent);
        }

        return output_path;
    }

    // function to append run metrics to a CSV file, adding a header if the file does not exist or is empty
    void append_metrics_csv(const fs::path& path, const RunMetrics& metrics)
    {
        const bool write_header = !fs::exists(path) || fs::file_size(path) == 0;
        std::ofstream out(path, std::ios::app);
        if (!out)
        {
            throw std::runtime_error("Failed to write metrics file: " + path.string());
        }

        if (write_header)
        {
            out << "tag,rows,cols,k,max_iter,tolerance,seed,limit,approach,threads,chunk,omp_proc_bind,omp_places,iterations,converged,inertia,load_ms,clustering_ms,write_ms,total_ms\n";
        }

        out << csv_escape(metrics.tag) << ','
            << metrics.rows << ','
            << metrics.cols << ','
            << metrics.k << ','
            << metrics.max_iter << ','
            << metrics.tolerance << ','
            << metrics.seed << ','
            << metrics.limit << ','
            << csv_escape(metrics.approach) << ','
            << metrics.threads << ','
            << metrics.chunk << ','
            << csv_escape(metrics.omp_proc_bind) << ','
            << csv_escape(metrics.omp_places) << ','
            << metrics.iterations << ','
            << (metrics.converged ? 1 : 0) << ','
            << std::fixed << std::setprecision(6)
            << metrics.inertia << ','
            << metrics.load_ms << ','
            << metrics.clustering_ms << ','
            << metrics.write_ms << ','
            << metrics.total_ms << '\n';
    }

} // namespace
  // main function to execute the k-means clustering process based on command line arguments, and output results and metrics
int main(int argc, char** argv)
{
    try
    {
        const double total_start = omp_get_wtime();
        const Config config = parse_args(argc, argv);
        apply_openmp_environment(config);

        int load_threads = 1;
        if (is_parallel_approach(config.approach))
        {
            omp_set_dynamic(0);
            load_threads = effective_thread_count(config.threads);
        }

        const double load_start = omp_get_wtime();
        const Dataset dataset = load_dataset(config.input_csv, config.limit, load_threads);
        const double load_end = omp_get_wtime();

        const KMeansResult result = run_kmeans(dataset, config);

        const int effective_threads = result.threads_used;
        const double write_start = omp_get_wtime();
        std::optional<fs::path> clustered_csv;

        if (config.labels_out)
        {
            write_labels_csv(*config.labels_out, result.labels);
        }
        if (config.centroids_out)
        {
            write_centroids_csv(*config.centroids_out, dataset.feature_names, result.centroids, config.k);
        }
        if (config.clustered_out)
        {
            clustered_csv = ensure_clustered_csv_exists(config.input_csv, *config.clustered_out);
            write_clustered_csv(
                *clustered_csv,
                config.cluster_column,
                result.labels,
                config.input_csv
            );
        }
        const double write_end = omp_get_wtime();
        const double total_end = write_end;

        const RunMetrics metrics{
            dataset.rows,
            dataset.cols,
            config.k,
            config.max_iter,
            config.tolerance,
            config.seed,
            config.limit,
            approach_name(config.approach),
            effective_threads,
            config.chunk,
            env_value_or_unset("OMP_PROC_BIND"),
            env_value_or_unset("OMP_PLACES"),
            result.iterations,
            result.converged,
            result.inertia,
            (load_end - load_start) * 1000.0,
            result.clustering_ms,
            (write_end - write_start) * 1000.0,
            (total_end - total_start) * 1000.0,
            config.tag,
        };
        if (config.metrics_out)
        {
            append_metrics_csv(*config.metrics_out, metrics);
        }

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "OpenMP k-means completed\n";
        std::cout << "Input:       " << config.input_csv.string() << '\n';
        std::cout << "Rows:        " << dataset.rows << '\n';
        std::cout << "Features:    " << dataset.cols << '\n';
        std::cout << "k:           " << config.k << '\n';
        std::cout << "Approach:    " << metrics.approach << '\n';
        std::cout << "Threads:     " << effective_threads << '\n';
        std::cout << "Schedule:    " << schedule_name(config.approach);
        if (is_parallel_approach(config.approach) && config.chunk > 0)
        {
            std::cout << ", chunk=" << config.chunk;
        }
        std::cout << '\n';
        std::cout << "OMP_PROC_BIND: " << metrics.omp_proc_bind << '\n';
        std::cout << "OMP_PLACES:    " << metrics.omp_places << '\n';
        std::cout << "Iterations:  " << result.iterations
            << (result.converged ? " (converged)" : " (hit max_iter)") << '\n';
        std::cout << "Inertia:     " << result.inertia << '\n';
        std::cout << "Load time:   " << metrics.load_ms << " ms\n";
        std::cout << "Cluster time:" << metrics.clustering_ms << " ms\n";
        if (clustered_csv)
        {
            std::cout << "Clustered CSV:" << clustered_csv->string() << '\n';
            std::cout << "Cluster col: " << config.cluster_column << '\n';
        }
        std::cout << "Write time:  " << metrics.write_ms << " ms\n";
        std::cout << "Total time:  " << metrics.total_ms << " ms\n";

        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
