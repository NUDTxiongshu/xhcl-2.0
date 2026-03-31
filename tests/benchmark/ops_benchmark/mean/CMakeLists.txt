# if(CUDNN_BENCHMARK)
# add_executable(mean_benchmark "main.cpp" "mean_all_col_benchmark.cpp"
# "mean_all_row_benchmark.cpp"
# "mean_single_row_benchmark.cpp")
# else()
# add_executable(mean_benchmark "main.cpp" "mean_all_col_benchmark.cpp"
# "mean_all_row_benchmark.cpp"
# "mean_single_row_benchmark.cpp"
# "mean_single_col_benchmark.cpp")
# endif()

add_executable(mean_benchmark "main.cpp" "mean_single_row_benchmark.cpp")

target_link_libraries(mean_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(mean_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)