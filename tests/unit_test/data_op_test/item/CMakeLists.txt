
file(GLOB ITEM_SOURCE "*.cpp")
add_executable(item ${ITEM_SOURCE})

target_link_libraries(item PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(item PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(item PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
