add_executable(addmm_test "main.cpp" "addmm_benchmark.cpp")

target_link_libraries(addmm_test PUBLIC
                      xhcl
                      ${CMAKE_DL_LIBS}
                      )
if(CUDNN)
  target_link_libraries(addmm_test PUBLIC
                        ${CUDA_LIBRARIES}
                        ${CUDNN_LIBRARY}
                        ${CUDA_cublas_LIBRARY}
                        )
endif(CUDNN)

set_target_properties(addmm_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)
