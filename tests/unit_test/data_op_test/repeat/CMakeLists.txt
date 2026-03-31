
file(GLOB REPEAT_SOURCE "*.cpp")
add_executable(repeat ${REPEAT_SOURCE})

target_link_libraries(repeat PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(repeat PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(repeat PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
