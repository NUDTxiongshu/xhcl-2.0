
file(GLOB COPY_SOURCE "*.cpp")
add_executable(copy ${COPY_SOURCE})

target_link_libraries(copy PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(copy PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(copy PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
