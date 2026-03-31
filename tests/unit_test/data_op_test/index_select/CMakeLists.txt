
file(GLOB INDEX_SELECT_SOURCE "*.cpp")
add_executable(index_select ${INDEX_SELECT_SOURCE})

target_link_libraries(index_select PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(index_select PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(index_select PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
