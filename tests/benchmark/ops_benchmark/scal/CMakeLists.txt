add_executable(scal_benchmark "main.cpp" "scal_benchmark.cpp")

target_link_libraries(scal_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(scal_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
