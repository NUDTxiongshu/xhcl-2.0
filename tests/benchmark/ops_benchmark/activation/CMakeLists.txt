if(CUDNN_BENCHMARK)
  add_executable(activation_benchmark "main.cpp" "relu_benchmark.cpp"
    "sigmoid_benchmark.cpp" "tanh_benchmark.cpp"
    "gelu_benchmark.cpp" "silu_benchmark.cpp")
else()
  add_executable(activation_benchmark "main.cpp" "relu_benchmark.cpp"
    "silu_benchmark.cpp" "sigmoid_benchmark.cpp"
    "gelu_benchmark.cpp" "tanh_benchmark.cpp")
endif(CUDNN_BENCHMARK)

target_link_libraries(activation_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(activation_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
