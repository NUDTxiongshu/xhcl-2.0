add_executable(matmul_test "main.cpp" "matmul_benchmark.cpp")

target_link_libraries(matmul_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(matmul_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
    ${CUDA_cublas_LIBRARY}
  )
endif(CUDNN)

set_target_properties(matmul_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)
