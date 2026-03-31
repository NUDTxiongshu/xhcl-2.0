add_executable(matmul_benchmark "matmul_benchmark.cpp" "main.cpp")

target_link_libraries(matmul_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(matmul_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
