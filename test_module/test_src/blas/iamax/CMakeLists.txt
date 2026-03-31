add_executable(iamax_test "main.cpp" "iamax_benchmark.cpp")

target_link_libraries(iamax_test PUBLIC
  xhcl
  ${CMAKE_DL_LIBS}
)
if(CUDNN)
  target_link_libraries(iamax_test PUBLIC
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
  )
endif(CUDNN)

set_target_properties(iamax_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

