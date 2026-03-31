add_executable(gemm_benchmark "gemm_benchmark.cpp" "main.cpp")

target_link_libraries(gemm_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(gemm_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
