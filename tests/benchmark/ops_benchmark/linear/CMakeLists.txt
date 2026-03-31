add_executable(linear_benchmark "main.cpp" "linear_benchmark.cpp")

target_link_libraries(linear_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(linear_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
