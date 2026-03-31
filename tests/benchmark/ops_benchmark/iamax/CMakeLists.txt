add_executable(iamax_benchmark "main.cpp" "iamax_benchmark.cpp")

target_link_libraries(iamax_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(iamax_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)