add_executable(gemv_benchmark "gemv_benchmark.cpp" "main.cpp")

target_link_libraries(gemv_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(gemv_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
