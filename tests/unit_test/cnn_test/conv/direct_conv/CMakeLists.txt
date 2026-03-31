add_executable(direct_conv direct_conv_test.cpp main.cpp)

target_link_libraries(direct_conv PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(direct_conv PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(direct_conv PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/cnn
)
