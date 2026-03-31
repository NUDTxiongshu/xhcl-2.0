
file(GLOB INDEX_SOURCE "*.cpp")
add_executable(index ${INDEX_SOURCE})

target_link_libraries(index PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(index PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(index PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
