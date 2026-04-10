cmake_minimum_required(VERSION 3.20)

# Enable CUDA language so CMake knows how to invoke nvcc.
# Falls back gracefully when CUDA is not available (mpi_cuda_kmeans is skipped).
project(DistributedAndParelelKMeans LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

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

# ── MPI + CUDA hybrid ────────────────────────────────────────────────────────
# Requires: CUDA Toolkit, nvcc, and an MPI installation with CUDA awareness.
# Target GPU: NVIDIA GeForce RTX 4070 Ti  →  Compute Capability 8.9
find_package(CUDAToolkit QUIET)

if(CUDAToolkit_FOUND)
    add_executable(mpi_cuda_kmeans
        baseline/mpi_cuda_kmeans.cu
    )

    # Generate PTX + SASS for CC 8.9 (RTX 40-series Ada Lovelace).
    # Also embed PTX (89-virtual) so the driver can JIT for future archs.
    set_target_properties(mpi_cuda_kmeans PROPERTIES
        CUDA_ARCHITECTURES "89"
        LINKER_LANGUAGE CUDA
    )

    # Treat .cu files as C++17 (nvcc flag --std=c++17 is set by cmake via
    # CMAKE_CUDA_STANDARD above, but be explicit for older CMakes).
    target_compile_options(mpi_cuda_kmeans PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --expt-relaxed-constexpr
            -Xcompiler=-Wall
        >
    )

    target_link_libraries(mpi_cuda_kmeans PRIVATE
        MPI::MPI_CXX
        CUDA::cudart
    )

    message(STATUS "mpi_cuda_kmeans target enabled (CUDA ${CUDAToolkit_VERSION})")
else()
    message(STATUS "CUDAToolkit not found — mpi_cuda_kmeans target skipped")
endif()

# ── OpenMP + CUDA hybrid ──────────────────────────────────────────────────────
# One OpenMP thread per GPU; each thread drives its own CUDA stream.
# On a single-GPU node, multiple streams allow async overlap of data
# transfer and computation between thread chunks.
find_package(OpenMP REQUIRED)

if(CUDAToolkit_FOUND AND OpenMP_CXX_FOUND)
    add_executable(openMP_cuda_kmeans
        baseline/openMP_cuda_kmeans.cu
    )

    set_target_properties(openMP_cuda_kmeans PROPERTIES
        CUDA_ARCHITECTURES "89"
        LINKER_LANGUAGE    CUDA
    )

    # Pass the OpenMP flag through nvcc's -Xcompiler to the host compiler.
    # GCC/Clang use -fopenmp; MSVC uses /openmp.
    target_compile_options(openMP_cuda_kmeans PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --expt-relaxed-constexpr
            $<IF:$<CXX_COMPILER_ID:MSVC>,
                -Xcompiler=/openmp,
                -Xcompiler=-fopenmp>
        >
    )

    target_link_libraries(openMP_cuda_kmeans PRIVATE
        CUDA::cudart
        OpenMP::OpenMP_CXX
    )

    message(STATUS "openMP_cuda_kmeans target enabled")
else()
    if(NOT CUDAToolkit_FOUND)
        message(STATUS "openMP_cuda_kmeans skipped — CUDAToolkit not found")
    else()
        message(STATUS "openMP_cuda_kmeans skipped — OpenMP not found")
    endif()
endif()

# ── OpenMP + CUDA + pinned memory ────────────────────────────────────────────
# Same parallelism as openMP_cuda_kmeans but all host↔device transfers use
# page-locked (pinned) memory for true DMA without CPU-side staging.
if(CUDAToolkit_FOUND AND OpenMP_CXX_FOUND)
    add_executable(openMP_cuda_pinMemory_kmeans
        baseline/openMP_cuda_pinMemory_kmeans.cu
    )

    set_target_properties(openMP_cuda_pinMemory_kmeans PROPERTIES
        CUDA_ARCHITECTURES "89"
        LINKER_LANGUAGE    CUDA
    )

    target_compile_options(openMP_cuda_pinMemory_kmeans PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --expt-relaxed-constexpr
            $<IF:$<CXX_COMPILER_ID:MSVC>,
                -Xcompiler=/openmp,
                -Xcompiler=-fopenmp>
        >
    )

    target_link_libraries(openMP_cuda_pinMemory_kmeans PRIVATE
        CUDA::cudart
        OpenMP::OpenMP_CXX
    )

    message(STATUS "openMP_cuda_pinMemory_kmeans target enabled")
else()
    message(STATUS "openMP_cuda_pinMemory_kmeans skipped — CUDA or OpenMP not found")
endif()
