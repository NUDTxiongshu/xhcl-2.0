add_executable(clamp_benchmark "main.cpp" "clamp_benchmark.cpp")

target_link_libraries(clamp_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(clamp_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
