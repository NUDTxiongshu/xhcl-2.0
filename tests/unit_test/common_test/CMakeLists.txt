set(SYCL_COMPILER_OPTION -g)

if (CUDA_PLATFORM)
  if (COREX_PLATFORM)
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=bi-iluvatar-ilurt)
  else()
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=nvptx64-nvidia-cuda)
  endif()
elseif(ROCM_PLATFORM)
  if(HYGON_PLATFORM)
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=hygon)
  else()
    set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=amdgcn-amd-amdhsa -Xsycl-target-backend --offload-arch=gfx90a)
  endif()
elseif(ONEAPI_PLATFORM)
  set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=spir64)
elseif(VUCA_PLATFORM)
  set(SYCL_COMPILER_OPTION ${SYCL_COMPILER_OPTION} -fsycl-targets=vastai-unknown-unknown)  
endif()

file(GLOB COMMON_TEST_SOURCES "factor_test.cpp"

  # "queue_test.cpp"
  # "queue_test1.cpp"
  # "relu_test_xhcl_cudnn.cpp"
  # "relu_test_xhcl_cudnn1.cpp"
  # "tensor_new_test.cpp"
)

foreach(COMMON_TEST_SOURCE_FILE ${COMMON_TEST_SOURCES})
  get_filename_component(BIN_NAME ${COMMON_TEST_SOURCE_FILE} NAME_WE)

  add_executable(${BIN_NAME} ${COMMON_TEST_SOURCE_FILE})
  target_link_libraries(${BIN_NAME} PUBLIC xhcl ${CMAKE_DL_LIBS})
  set_target_properties(${BIN_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY
    ${CMAKE_BINARY_DIR}/bin/unit_test/common_test
  )
endforeach()
