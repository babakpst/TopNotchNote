# CMake build for ../../blaslt_gemm_cpp_hip.cpp (hipBLASLt version)
# Companion example for: topnotchnote.com/gpu/blaslt_gemm_cpp.html
#
# Build and run on a ROCm machine, from this folder:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=/opt/rocm
#   cmake --build build
#   ./build/blaslt_gemm_cpp_hip
#
# The program has no GPU kernels of its own: it calls the HIP runtime and
# hipBLASLt from host code, so it builds as plain C++ linked to hip::host.
# Not run for the page: the site's only GPU is an Nvidia card.

cmake_minimum_required(VERSION 3.21)

project(blaslt_gemm_cpp_hip LANGUAGES CXX)

find_package(hip REQUIRED)        # provides hip::host
find_package(hipblaslt REQUIRED)  # provides roc::hipblaslt

add_executable(blaslt_gemm_cpp_hip ../../blaslt_gemm_cpp_hip.cpp)
target_compile_features(blaslt_gemm_cpp_hip PRIVATE cxx_std_17)
target_link_libraries(blaslt_gemm_cpp_hip PRIVATE hip::host roc::hipblaslt)
