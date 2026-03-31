add_executable(histgram_benchmark "main.cpp" "histgram_benchmark.cpp")

target_link_libraries(histgram_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(histgram_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
