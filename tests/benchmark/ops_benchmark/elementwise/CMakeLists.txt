# add_executable(elementwise_benchmark "main.cpp" "mul_benchmark.cpp" "add_benchmark.cpp"
# "sub_benchmark.cpp" "div_benchmark.cpp" "pow_benchmark.cpp"
# "maximum_benchmark.cpp" "minimum_benchmark.cpp"
# "neg_benchmark.cpp" "reciprocal_benchmark.cpp"
# "max_benchmark.cpp" "min_benchmark.cpp" "divide_benchmark.cpp"
# "atan_benchmark.cpp" "exp_benchmark.cpp" "log_benchmark.cpp"
# "sqrt_benchmark.cpp")
# if(CUDNN_BENCHMARK)
#   add_executable(elementwise_benchmark "main.cpp" "add_benchmark.cpp" "sub_benchmark.cpp"
#     "mul_benchmark.cpp" "minimum_benchmark.cpp" "maximum_benchmark.cpp"
#     "sqrt_benchmark.cpp" "max_benchmark.cpp" "min_benchmark.cpp")
# else()
#   add_executable(elementwise_benchmark "main.cpp" "mul_benchmark.cpp" "add_benchmark.cpp"
#     "sub_benchmark.cpp" "div_benchmark.cpp" "pow_benchmark.cpp"
#     "maximum_benchmark.cpp" "minimum_benchmark.cpp"
#     "neg_benchmark.cpp" "reciprocal_benchmark.cpp"
#     "max_benchmark.cpp" "min_benchmark.cpp" "divide_benchmark.cpp"
#     "atan_benchmark.cpp" "exp_benchmark.cpp" "log_benchmark.cpp"
#     "sqrt_benchmark.cpp" "cos_benchmark.cpp" "sin_benchmark.cpp" "bitwise_benchmark.cpp"
#     )
# endif(CUDNN_BENCHMARK)
add_executable(elementwise_benchmark "main.cpp" "cos_benchmark.cpp" "sin_benchmark.cpp" "bitwise_benchmark.cpp")

target_link_libraries(elementwise_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(elementwise_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
