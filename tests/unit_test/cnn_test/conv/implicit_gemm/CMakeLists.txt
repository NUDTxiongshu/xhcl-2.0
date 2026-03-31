add_executable(implicit_gemm_conv implicit_gemm_test.cpp main.cpp)

target_link_libraries(implicit_gemm_conv PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(implicit_gemm_conv PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(implicit_gemm_conv PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/cnn
)
