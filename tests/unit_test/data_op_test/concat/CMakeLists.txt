
file(GLOB CONCAT_SOURCE "*.cpp")
add_executable(concat ${CONCAT_SOURCE})

target_link_libraries(concat PUBLIC
        xhcl
        cpu_base_lib
        ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(concat PUBLIC
    cuda_base_lib
  )
endif()


set_target_properties(concat PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)
