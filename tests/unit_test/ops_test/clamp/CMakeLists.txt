#file(GLOB ACTIVATION_SOURCE "*.cpp")
add_executable(clamp clamp_test.cpp main.cpp)

target_link_libraries(clamp PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(clamp PUBLIC
    cuda_base_lib
  )
endif()


set_target_properties(clamp PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
