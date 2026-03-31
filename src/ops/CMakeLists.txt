file(GLOB OPS_SOURCES "*/common/*.cpp" "*/backend/sycl/sycl_*.cpp" "*/backend/sycl/int32/*.cpp"
                     "*/backend/sycl/int16/*.cpp" "*/backend/sycl/fp32/*.cpp" "*/backend/sycl/fp16/*.cpp")

if(CUDA_PLATFORM)
  file(GLOB CUDA_OPS_SOURCES "*/backend/cuda/cuda_*.cpp")
elseif(ROCM_PLATFORM)
  file(GLOB ROCM_OPS_SOURCES "*/backend/rocm/rocm_*.cpp")
elseif(ONEAPI_PLATFORM)
  file(GLOB ONEAPI_OPS_SOURCES "*/backend/oneapi/oneapi_*.cpp")
elseif(VUCA_PLATFORM)
  file(GLOB VUCA_OPS_SOURCES "*/backend/vuca/vuca_*.cpp")
endif()

if(BF16_SUP)
  file(GLOB BF16_SUP_SOURCES "*/backend/sycl/bf16/*.cpp")
endif()

if(INT8_SUP)
  file(GLOB INT8_SUP_SOURCES "*/backend/sycl/int8/*.cpp")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
add_library(xhcl_ops OBJECT)
target_sources(xhcl_ops PRIVATE ${OPS_SOURCES} ${CUDA_OPS_SOURCES} ${ROCM_OPS_SOURCES} ${ONEAPI_OPS_SOURCES}
                                ${VUCA_OPS_SOURCES} ${BF16_SUP_SOURCES} ${INT8_SUP_SOURCES})

target_include_directories(xhcl_ops PUBLIC ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src/include/
  ${PROJECT_SOURCE_DIR}/src/include/sycl)

if(CUDA_PLATFORM)
  target_include_directories(xhcl_ops PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/cuda)
elseif(ROCM_PLATFORM)
  target_include_directories(xhcl_ops PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/rocm)
elseif(ONEAPI_PLATFORM)
  target_include_directories(xhcl_ops PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/oneapi)
elseif(VUCA_PLATFORM)
  target_include_directories(xhcl_ops PUBLIC
    ${PROJECT_SOURCE_DIR}/src/include/vuca)
endif()

target_compile_options(xhcl_ops PUBLIC ${SYCL_COMPILER_OPTION})
target_link_options(xhcl_ops PUBLIC ${SYCL_COMPILER_OPTION})
