
file(GLOB ONES_SOURCE "*.cpp")
add_executable(ones ${ONES_SOURCE})

target_link_libraries(ones PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(ones PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(ones PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
