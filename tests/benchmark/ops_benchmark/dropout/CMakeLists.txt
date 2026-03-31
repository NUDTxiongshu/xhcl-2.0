add_executable(dropout_benchmark "main.cpp" "dropout_benchmark.cpp")

target_link_libraries(dropout_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(dropout_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
