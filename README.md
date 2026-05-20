# Distributed and Parallel K-Means

This project compares several implementations of k-means clustering for numeric CSV datasets:

- Serial C++ baseline
- MPI distributed CPU version
- OpenMP shared-memory CPU version
- CUDA GPU version
- Hybrid OpenMP + CUDA version

The code is intended for performance comparison across CPU-only, distributed-memory, GPU, and hybrid execution models. Each executable loads a numeric CSV file, runs k-means, writes cluster assignments, and prints timing metrics.

## Repository Structure

```text
.
├── CMakeLists.txt
└── baseline/
    ├── baseline_kmeans.cpp
    ├── cuda_kmeans.cu
    ├── hybrid_openMP_cuda_kmeans.cu
    ├── mpi_kmeans.cpp
    └── openmp_kmeans.cpp
```

## Implementations

| Target | Source file | Parallel model | Notes |
| --- | --- | --- | --- |
| `baseline_kmeans` | `baseline/baseline_kmeans.cpp` | Serial CPU | Reference implementation |
| `mpi_kmeans` | `baseline/mpi_kmeans.cpp` | MPI | Splits work across MPI processes |
| `openmp_kmeans` | `baseline/openmp_kmeans.cpp` | OpenMP | Supports static, dynamic, guided, and serial scheduling modes |
| `cuda_kmeans` | `baseline/cuda_kmeans.cu` | CUDA | Runs assignment/update work on the GPU |
| `hybrid_openMP_cuda_kmeans` | `baseline/hybrid_openMP_cuda_kmeans.cu` | OpenMP + CUDA | Uses CPU threads to drive one or more GPUs |

The MPI, OpenMP, CUDA, and hybrid targets are optional. CMake builds each target only when the required toolchain or library is available.

## Requirements

- CMake 3.20 or newer
- A C++17 compiler
- Optional: MPI implementation for `mpi_kmeans`
- Optional: OpenMP-capable compiler/runtime for `openmp_kmeans`
- Optional: NVIDIA CUDA Toolkit for `cuda_kmeans`
- Optional: NVIDIA CUDA Toolkit + OpenMP for `hybrid_openMP_cuda_kmeans`

The CMake file currently sets CUDA architecture `89`, which is suitable for Ada Lovelace GPUs such as RTX 40-series cards. Change `CUDA_ARCHITECTURES` in `CMakeLists.txt` if you are building for a different GPU generation.

## Input Data Format

The input must be a CSV file with:

- One header row
- Numeric feature values in every data row
- A consistent number of columns across all rows

Example:

```csv
feature_1,feature_2,feature_3
1.2,4.5,7.8
2.1,3.9,6.4
5.0,1.2,0.8
```

The project does not require the dataset to be committed to the repository. Large CSV files should stay local and be passed with `--input`.

## Build

Configure and build with CMake:

```bash
cmake -S . -B build
cmake --build build --config Release
```

On Windows with Visual Studio, the executables are usually written under:

```text
build/Release/
```

On single-config generators such as Ninja or Makefiles, they are usually written under:

```text
build/
```

## Run Examples

Replace `data.csv` with your numeric input CSV.

### Serial Baseline

```bash
./build/baseline_kmeans --input data.csv --k 4
```

With an explicit output file:

```bash
./build/baseline_kmeans \
  --input data.csv \
  --k 4 \
  --max-iter 100 \
  --tol 1e-4 \
  --seed 42 \
  --clustered-out clustered_baseline.csv \
  --cluster-column baseline_cluster
```

### MPI

```bash
mpirun -np 4 ./build/mpi_kmeans --input data.csv --k 4
```

With optional label and centroid output:

```bash
mpirun -np 4 ./build/mpi_kmeans \
  --input data.csv \
  --k 4 \
  --labels-out labels_mpi.csv \
  --centroids-out centroids_mpi.csv \
  --clustered-out clustered_mpi.csv \
  --cluster-column mpi_cluster \
  --tag mpi_4_processes
```

### OpenMP

```bash
./build/openmp_kmeans --input data.csv --k 4 --threads 8
```

Available scheduling approaches are `serial`, `parallel`, `dynamic`, and `guided`:

```bash
./build/openmp_kmeans \
  --input data.csv \
  --k 4 \
  --approach guided \
  --threads 8 \
  --chunk 256 \
  --clustered-out clustered_openmp.csv \
  --metrics-out metrics_openmp.csv \
  --tag openmp_guided_8
```

### CUDA

```bash
./build/cuda_kmeans --input data.csv --k 4
```

```bash
./build/cuda_kmeans \
  --input data.csv \
  --k 4 \
  --max-iter 50 \
  --clustered-out clustered_cuda.csv \
  --cluster-column cuda_cluster
```

### Hybrid OpenMP + CUDA

```bash
./build/hybrid_openMP_cuda_kmeans --input data.csv --k 4
```

```bash
./build/hybrid_openMP_cuda_kmeans \
  --input data.csv \
  --k 4 \
  --threads 2 \
  --read-threads 8 \
  --write-threads 4 \
  --block-size 256 \
  --kernel auto \
  --clustered-out clustered_hybrid.csv \
  --cluster-column hybrid_cluster
```

## Common Options

Most implementations support these options:

| Option | Description |
| --- | --- |
| `--input <csv>` | Input numeric CSV file |
| `--k <clusters>` | Number of clusters |
| `--max-iter <int>` | Maximum k-means iterations |
| `--tol <float>` | Convergence tolerance |
| `--seed <int>` | Random seed for centroid initialization |
| `--limit <rows>` | Load only the first N rows; `0` means full dataset |
| `--clustered-out <csv>` | Output CSV containing cluster assignments |
| `--cluster-column <name>` | Name of the cluster column written to output |

Implementation-specific options:

| Executable | Extra options |
| --- | --- |
| `mpi_kmeans` | `--labels-out`, `--centroids-out`, `--tag` |
| `openmp_kmeans` | `--approach`, `--threads`, `--chunk`, `--static-chunk`, `--omp-proc-bind`, `--omp-places`, `--labels-out`, `--centroids-out`, `--metrics-out`, `--tag` |
| `cuda_kmeans` | Uses CUDA-specific GPU kernels; default `--k` is 4 and default `--max-iter` is 50 |
| `hybrid_openMP_cuda_kmeans` | `--threads`, `--read-threads`, `--write-threads`, `--block-size`, `--no-cache`, `--kernel auto|smem|global` |

## Output

Each run prints:

- Dataset size
- Number of features
- Number of clusters
- Iteration count and convergence status
- Final inertia
- Load, clustering, write, and total time

Output CSV files depend on the executable and selected options. Clustered output appends or writes a cluster label column for each row.

## Notes

- Build output folders, local datasets, generated CSV files, IDE files, and caches are intentionally ignored.
- The CUDA and hybrid implementations require an NVIDIA GPU and CUDA runtime.
- The MPI implementation prints final output from the root process.
- For fair benchmarking, use the same input, `k`, seed, tolerance, and iteration limit across implementations.

