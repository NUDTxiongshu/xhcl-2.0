# option(CUDNN_BENCHMARK "NVIDIA GPU cudnn benchmark_test" OFF)

include_directories(
  ${PROJECT_SOURCE_DIR}/tests/benchmark/include
  ${PROJECT_SOURCE_DIR}/tests/benchmark/ops_benchmark/include/
  ${PROJECT_SOURCE_DIR}/tests/cpu_base/include/
  ${PROJECT_SOURCE_DIR}/include/
  ${PROJECT_SOURCE_DIR}/tools/doctest/
  ${PROJECT_SOURCE_DIR}/tools/nanobench/
)

if(CUDA_PLATFORM)
  include_directories(
    ${PROJECT_SOURCE_DIR}/tests/benchmark/cudnn_benchmark/include/
  )
  add_definitions(-DCUDNN_BENCHMARK)
  add_subdirectory(cudnn_benchmark)
  add_subdirectory(cnn_benchmark)
endif(CUDA_PLATFORM)

add_subdirectory(ops_benchmark)
