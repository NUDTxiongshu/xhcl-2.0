add_executable(remainder_benchmark "main.cpp" "remainder_benchmark.cpp")

target_link_libraries(remainder_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(remainder_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
