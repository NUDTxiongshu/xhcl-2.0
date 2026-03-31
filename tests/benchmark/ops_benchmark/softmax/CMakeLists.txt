# add_executable(softmax_benchmark "main.cpp" "softmax_benchmark.cpp")

if(CUDNN_BENCHMARK)
  add_executable(softmax_benchmark "main.cpp" "softmax_fast_benchmark.cpp")

  target_link_libraries(softmax_benchmark PUBLIC
    ${BENCHMARK_LIB_REQUEST}
  )

  set_target_properties(softmax_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
  )
endif(CUDNN_BENCHMARK)
