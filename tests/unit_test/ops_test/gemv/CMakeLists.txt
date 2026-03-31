
#file(GLOB ACTIVATION_SOURCE "*.cpp")
add_executable(gemv gemv_test.cpp main.cpp)

target_link_libraries(gemv PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(gemv PUBLIC
    cuda_base_lib
  )
endif()


set_target_properties(gemv PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
