
file(GLOB REMAINDER_SOURCE "*.cpp")
add_executable(remainder ${REMAINDER_SOURCE})

target_link_libraries(remainder PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(remainder PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(remainder PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
