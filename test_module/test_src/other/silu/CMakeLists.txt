add_executable(silu_test_module "main.cpp" "silu_benchmark.cpp")

target_link_libraries(silu_test_module PUBLIC
                      xhcl
                      ${CMAKE_DL_LIBS}
                      )
if(CUDNN)
  target_link_libraries(silu_test_module PUBLIC
                        ${CUDA_LIBRARIES}
                        ${CUDNN_LIBRARY}
                        )
endif(CUDNN)

set_target_properties(silu_test_module PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/test_module/ops
)

