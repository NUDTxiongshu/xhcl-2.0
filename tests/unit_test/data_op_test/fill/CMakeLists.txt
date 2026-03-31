
file(GLOB FILL_SOURCE "main.cpp" "fill_test.cpp")
add_executable(fill ${FILL_SOURCE})

target_link_libraries(fill PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(fill PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(fill PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
