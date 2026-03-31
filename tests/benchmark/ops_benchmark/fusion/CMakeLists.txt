# add_executable(fusion_benchmark "bmm_benchmark.cpp" "addcmul_benchmark.cpp" "addmm_benchmark.cpp" "main.cpp" )
add_executable(fusion_benchmark "addmm_benchmark.cpp" "main.cpp")

target_link_libraries(fusion_benchmark PUBLIC
  ${BENCHMARK_LIB_REQUEST}
)

set_target_properties(fusion_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/ops
)
