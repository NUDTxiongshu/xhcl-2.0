if(CUDNN_BENCHMARK)
  add_executable(data_op_benchmark "main.cpp" "fill_benchmark.cpp"
    "zeros_benchmark.cpp" "ones_benchmark.cpp"
    "copy_benchmark.cpp" "full_benchmark.cpp")
else()
  add_executable(data_op_benchmark "main.cpp" "fill_benchmark.cpp"
    "zeros_benchmark.cpp" "ones_benchmark.cpp"
    "copy_benchmark.cpp" "concat_benchmark.cpp"
    "upsample_nearest_2d_benchmark.cpp"
    "index_select_benchmark.cpp"
    "clone_benchmark.cpp" "contiguous_benchmark.cpp"
    "full_benchmark.cpp" "index_benchmark.cpp"
    "index_put_benchmark.cpp" "item_benchmark.cpp"
    "repeat_benchmark.cpp" "stack_benchmark.cpp")
endif(CUDNN_BENCHMARK)

target_link_libraries(data_op_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(data_op_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
