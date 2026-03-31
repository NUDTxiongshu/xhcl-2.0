add_executable(swiglu_benchmark "main.cpp" "swiglu_benchmark.cpp")

target_link_libraries(swiglu_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(swiglu_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
