cmake_minimum_required(VERSION 3.20)

project(DistributedAndParelelKMeans LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Baseline (serial) ────────────────────────────────────────────────────────
add_executable(baseline_kmeans
    baseline/baseline_kmeans.cpp
)
target_compile_options(baseline_kmeans PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /EHsc>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

# ── MPI parallel ─────────────────────────────────────────────────────────────
find_package(MPI REQUIRED)

add_executable(mpi_kmeans
    baseline/mpi_kmeans.cpp
)
target_compile_options(mpi_kmeans PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /EHsc>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(mpi_kmeans PRIVATE MPI::MPI_CXX)
