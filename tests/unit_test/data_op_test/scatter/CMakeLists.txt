file(GLOB SCATTER_SOURCES "*.cpp")

add_executable(scatter ${SCATTER_SOURCES})

target_link_libraries(scatter PUBLIC
    xhcl
    cpu_base_lib
    ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
    target_link_libraries(scatter PUBLIC
        cuda_base_lib
    )
endif()

set_target_properties(scatter PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/data_op
)