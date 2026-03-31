
file(GLOB CLONE_SOURCE "*.cpp")
add_executable(clone ${CLONE_SOURCE})

target_link_libraries(clone PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(clone PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(clone PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
