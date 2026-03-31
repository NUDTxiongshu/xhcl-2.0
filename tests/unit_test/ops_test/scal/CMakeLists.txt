file(GLOB ACTIVATION_SOURCE "*.cpp")

add_executable(scal ${ACTIVATION_SOURCE})

target_link_libraries(scal PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(scal PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(scal PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
# target_compile_options(scal PUBLIC -g)
