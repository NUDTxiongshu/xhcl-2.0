add_executable(upsample_nearest2d_test "main.cpp" "upsample_nearest2d_benchmark.cpp")

target_link_libraries(upsample_nearest2d_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(upsample_nearest2d_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
  )
endif(CUDNN)

set_target_properties(upsample_nearest2d_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

