
add_executable(implicit_gemm_benchmark "implicit_gemm_benchmark.cpp" "main.cpp" )

target_link_libraries(implicit_gemm_benchmark PUBLIC
        xhcl
        cpu_base_lib
        cuda_base_lib
        cudnn_benchmark_lib
        ${CMAKE_DL_LIBS}
)

set_target_properties(implicit_gemm_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/cnn
)

add_executable(direct_conv_benchmark "direct_conv_benchmark.cpp" "main.cpp" )

target_link_libraries(direct_conv_benchmark PUBLIC
        xhcl
        cpu_base_lib
        cuda_base_lib
        cudnn_benchmark_lib
        ${CMAKE_DL_LIBS}
)

set_target_properties(direct_conv_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/cnn
)
