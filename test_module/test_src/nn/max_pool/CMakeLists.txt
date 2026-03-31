add_executable(max_pool_test "main.cpp" "max_pool_benchmark.cpp")

target_link_libraries(max_pool_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(max_pool_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
  )
endif(CUDNN)

set_target_properties(max_pool_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

