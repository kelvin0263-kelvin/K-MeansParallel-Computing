# Baseline C++ K-Means

This baseline reads the prepared numeric matrix from `processed/cleaned_kmeans_input.csv` and runs serial k-means on the CPU. It is the correctness and performance reference for the later OpenMP, MPI, and CUDA versions.

## Build In Visual Studio

1. Open the folder `d:\Desktop\DistributedAndParelel` in Visual Studio.
2. Visual Studio should detect `CMakeLists.txt` automatically.
3. Choose an `x64` configuration such as `Debug` or `Release`.
4. Build the target `baseline_kmeans`.

If you prefer the command line:

```powershell
cmake -S . -B build
cmake --build build --config Release
```

The executable will be under either:
- `.\build\Release\baseline_kmeans.exe`
- or a Visual Studio managed path such as `.\out\build\x64-Debug\baseline_kmeans.exe`

## Run A Single Baseline Experiment

Recommended starting run:

```powershell
.\build\Release\baseline_kmeans.exe `
  --input .\processed\cleaned_kmeans_input.csv `
  --k 4 `
  --max-iter 100 `
  --tol 1e-4 `
  --seed 42 `
  --metrics-out .\experiments\baseline_metrics.csv `
  --tag full_209306_k4
```

Useful options:
- `--limit 50000` loads only the first 50,000 rows for a smaller test
- `--labels-out .\experiments\labels_k4.csv` saves cluster assignments
- `--centroids-out .\experiments\centroids_k4.csv` saves centroid values

## Performance Evaluation Cases

The provided experiment script runs several non-trivial cases:
- 50,000 rows with `k=4`
- 100,000 rows with `k=4`
- full dataset with `k=4`
- full dataset with `k=5`

Run it with:

```powershell
.\experiments\run_baseline_experiments.ps1 `
  -ExePath .\build\Release\baseline_kmeans.exe `
  -InputCsv .\processed\cleaned_kmeans_input.csv `
  -Repeats 3
```

Outputs:
- `.\experiments\baseline_metrics.csv`
- `.\experiments\baseline_metrics_summary.csv`

These are enough to report:
- runtime growth as dataset size increases
- runtime change when `k` increases
- repeatability across multiple runs


--input D:\Desktop\DistributedAndParelel\processed\cleaned_kmeans_input.csv --k 4 --limit 50000 --max-iter 100 --tol 1e-4 --seed 42 --metrics-out D:\Desktop\DistributedAndParelel\experiments\baseline_metrics.csv --tag sample_50000_k4

--input D:\Desktop\DistributedAndParelel\processed\cleaned_kmeans_input.csv --k 4 --limit 100000 --max-iter 100 --tol 1e-4 --seed 42 --metrics-out D:\Desktop\DistributedAndParelel\experiments\baseline_metrics.csv --tag sample_100000_k4

--input D:\Desktop\DistributedAndParelel\processed\cleaned_kmeans_input.csv --k 4 --max-iter 100 --tol 1e-4 --seed 42 --metrics-out D:\Desktop\DistributedAndParelel\experiments\baseline_metrics.csv --tag full_209306_k4

--input D:\Desktop\DistributedAndParelel\processed\cleaned_kmeans_input.csv --k 5 --max-iter 100 --tol 1e-4 --seed 42 --metrics-out D:\Desktop\DistributedAndParelel\experiments\baseline_metrics.csv --tag full_209306_k5




run multiple k and datarow

and then write the result back into the .csv (calculate the time also)


process is MPI
thread is OoenMP
gpu is CUDA