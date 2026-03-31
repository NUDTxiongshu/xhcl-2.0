file(GLOB ACTIVATION_SOURCE "*.cpp")

add_executable(axpy ${ACTIVATION_SOURCE})

target_link_libraries(axpy PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(axpy PUBLIC
    cuda_base_lib
  )
endif()


set_target_properties(axpy PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
# target_compile_options(axpy PUBLIC -g)
