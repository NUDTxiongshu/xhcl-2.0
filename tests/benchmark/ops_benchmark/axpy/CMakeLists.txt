add_executable(axpy_benchmark "main.cpp" "axpy_benchmark.cpp")

target_link_libraries(axpy_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(axpy_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
