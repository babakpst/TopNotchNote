# CMake build for ../../blaslt_gemm_cpp.cu (cuBLASLt version)
# Companion example for: topnotchnote.com/gpu/blaslt_gemm_cpp.html
#
# Build and run, from this folder:
#   cmake -S . -B build
#   cmake --build build
#   ./build/blaslt_gemm_cpp
#
# CMAKE_CUDA_ARCHITECTURES defaults to "native" below (the GPU in this machine).
# To build for another GPU, pass e.g. -DCMAKE_CUDA_ARCHITECTURES=80 to the first command.

cmake_minimum_required(VERSION 3.24)   # "native" CUDA architectures need 3.24

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(blaslt_gemm_cpp LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)     # provides the CUDA::cublasLt target

add_executable(blaslt_gemm_cpp ../../blaslt_gemm_cpp.cu)
target_compile_features(blaslt_gemm_cpp PRIVATE cxx_std_17)
target_link_libraries(blaslt_gemm_cpp PRIVATE CUDA::cublasLt CUDA::cudart)
