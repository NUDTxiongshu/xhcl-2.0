add_executable(histgram histgram_test.cpp main.cpp)

target_link_libraries(histgram PUBLIC
  xhcl
  cpu_base_lib
  ${CMAKE_DL_LIBS}
)

if(CUDA_PLATFORM)
  target_link_libraries(histgram PUBLIC
    cuda_base_lib
  )
endif()

set_target_properties(histgram PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/unit_test/ops
)
