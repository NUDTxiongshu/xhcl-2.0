
file(GLOB CONTIGUOUS_SOURCE "*.cpp")
add_executable(contiguous ${CONTIGUOUS_SOURCE})

target_link_libraries(contiguous PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(contiguous PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(contiguous PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
