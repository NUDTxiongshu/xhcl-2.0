# add_executable(normalization_benchmark "main.cpp" "batch_normal_inference_benchmark.cpp" "batch_normal_benchmark.cpp" "layer_normal_benchmark.cpp"
#                "rms_normal_benchmark.cpp")
add_executable(normalization_benchmark "main.cpp" "rms_normal_benchmark.cpp")

target_link_libraries(normalization_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(normalization_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
