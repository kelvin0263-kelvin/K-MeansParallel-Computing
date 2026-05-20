cmake_minimum_required(VERSION 3.20)

project(DistributedAndParelelKMeans LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckLanguage)

function(apply_common_warnings target_name)
    target_compile_options(${target_name} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /EHsc>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
    )
endfunction()

set(HAVE_CUDA FALSE)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(HAVE_CUDA TRUE)
        message(STATUS "CUDA enabled for optional hybrid targets (${CUDAToolkit_VERSION})")
    else()
        message(STATUS "CUDA compiler found, but CUDAToolkit was not found")
    endif()
else()
    message(STATUS "CUDA compiler not found; CUDA targets will be skipped")
endif()

find_package(MPI QUIET)
if(MPI_CXX_FOUND)
    message(STATUS "MPI found; MPI targets enabled")
else()
    message(STATUS "MPI not found; MPI targets will be skipped")
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found; OpenMP targets enabled")
else()
    message(STATUS "OpenMP not found; OpenMP targets will be skipped")
endif()

# Baseline serial version
add_executable(baseline_kmeans
    baseline/baseline_kmeans.cpp
)
apply_common_warnings(baseline_kmeans)

# MPI CPU version
if(MPI_CXX_FOUND)
    add_executable(mpi_kmeans
        baseline/mpi_kmeans.cpp
    )
    apply_common_warnings(mpi_kmeans)
    target_link_libraries(mpi_kmeans PRIVATE MPI::MPI_CXX)
endif()

# OpenMP CPU version
if(OpenMP_CXX_FOUND)
    add_executable(openmp_kmeans
        baseline/openmp_kmeans.cpp
    )
    apply_common_warnings(openmp_kmeans)
    if(MSVC)
        target_compile_options(openmp_kmeans PRIVATE /openmp:llvm)
    else()
        target_link_libraries(openmp_kmeans PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# OpenMP + CUDA hybrid version
if(HAVE_CUDA AND OpenMP_CXX_FOUND)
    add_executable(hybrid_openMP_cuda_kmeans
        baseline/hybrid_openMP_cuda_kmeans.cu
    )

    set_target_properties(hybrid_openMP_cuda_kmeans PROPERTIES
        CUDA_ARCHITECTURES "89"
        LINKER_LANGUAGE CUDA
    )

    target_compile_options(hybrid_openMP_cuda_kmeans PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --expt-relaxed-constexpr
            $<IF:$<CXX_COMPILER_ID:MSVC>,
                -Xcompiler=/openmp,
                -Xcompiler=-fopenmp>
        >
    )

    target_link_libraries(hybrid_openMP_cuda_kmeans PRIVATE
        CUDA::cudart
        OpenMP::OpenMP_CXX
    )
endif()

# CUDA standalone version
if(HAVE_CUDA)
    add_executable(cuda_kmeans
        baseline/cuda_kmeans.cu
    )

    set_target_properties(cuda_kmeans PROPERTIES
        CUDA_ARCHITECTURES "89"
        LINKER_LANGUAGE CUDA
    )

    target_compile_options(cuda_kmeans PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )

    target_link_libraries(cuda_kmeans PRIVATE
        CUDA::cudart
    )
endif()
