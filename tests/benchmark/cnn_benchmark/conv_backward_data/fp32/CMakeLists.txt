add_executable(conv_backward_data_nchw_benchmark_fp32 "conv_backward_data_nchw_benchmark_fp32.cpp")
add_executable(manual_test_conv_fp32 "manual_test_fp32.cpp")
add_executable(manual_test_conv_nchw_fp32 "manual_test_nchw_fp32.cpp")

target_link_libraries(conv_backward_data_nchw_benchmark_fp32 PUBLIC
        xhcl
        cpu_base_lib
        cuda_base_lib
        cudnn_benchmark_lib
        ${CMAKE_DL_LIBS}
)

target_link_libraries(manual_test_conv_fp32 PUBLIC
        xhcl
        cpu_base_lib
        cuda_base_lib
        cudnn_benchmark_lib
        ${CMAKE_DL_LIBS}
)

target_link_libraries(manual_test_conv_nchw_fp32 PUBLIC
        xhcl
        cpu_base_lib
        cuda_base_lib
        cudnn_benchmark_lib
        ${CMAKE_DL_LIBS}
)

set_target_properties(conv_backward_data_nchw_benchmark_fp32 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/cnn
)

set_target_properties(manual_test_conv_fp32 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/cnn
)

set_target_properties(manual_test_conv_nchw_fp32 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/benchmark/cnn
)
