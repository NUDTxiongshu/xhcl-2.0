add_executable(convolution_test "main.cpp" "convolution_benchmark.cpp")

target_link_libraries(convolution_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(convolution_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
  )
endif(CUDNN)

set_target_properties(convolution_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

