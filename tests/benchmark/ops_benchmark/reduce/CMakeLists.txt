# add_executable(reduce_benchmark "main.cpp" "reduceadd_benchmark.cpp" 
#              "reduceand_benchmark.cpp" "reduceargmax_benchmark.cpp")
add_executable(reduce_benchmark "main.cpp" "reduceand_benchmark.cpp"
             "reduceargmax_benchmark.cpp")

target_link_libraries(reduce_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(reduce_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
