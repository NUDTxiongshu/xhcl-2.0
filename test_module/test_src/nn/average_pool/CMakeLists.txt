add_executable(average_pool_test "main.cpp" "average_pool_benchmark.cpp")

target_link_libraries(average_pool_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(average_pool_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
  )
endif(CUDNN)

set_target_properties(average_pool_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

