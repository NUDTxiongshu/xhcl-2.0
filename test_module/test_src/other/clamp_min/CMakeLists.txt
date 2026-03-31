add_executable(clamp_test "main.cpp" "clamp_benchmark.cpp")

target_link_libraries(clamp_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(clamp_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
  )
endif(CUDNN)

set_target_properties(clamp_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

