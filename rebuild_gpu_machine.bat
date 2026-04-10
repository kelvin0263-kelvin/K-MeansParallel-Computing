@echo off
REM Run this script on the GPU machine (D:\ParallelAssignment)
REM It pulls the latest CMakeLists.txt and rebuilds the missing targets.

cd /d D:\ParallelAssignment

echo === Pulling latest changes (includes updated CMakeLists.txt) ===
git pull

echo === Deleting stale CMake cache so targets are re-evaluated ===
if exist out\build\x64-Release\CMakeCache.txt (
    del /f out\build\x64-Release\CMakeCache.txt
)
if exist out\build\x64-Debug\CMakeCache.txt (
    del /f out\build\x64-Debug\CMakeCache.txt
)

echo === Re-configure CMake (Release) ===
cmake -S . -B out\build\x64-Release -DCMAKE_BUILD_TYPE=Release

echo === Build only the pinned-memory target ===
cmake --build out\build\x64-Release --target openMP_cuda_pinMemory_kmeans -j4

echo === Done ===
