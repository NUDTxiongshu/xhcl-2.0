
file(GLOB STACK_SOURCE "*.cpp")
add_executable(stack ${STACK_SOURCE})

target_link_libraries(stack PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(stack PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(stack PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
