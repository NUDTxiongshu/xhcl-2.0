add_executable(swiglu swiglu_test.cpp main.cpp)

target_link_libraries(swiglu PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(swiglu PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(swiglu PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
