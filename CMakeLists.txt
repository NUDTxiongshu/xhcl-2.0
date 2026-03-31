 cmake_minimum_required(VERSION 2.8.12)

if(NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "/opt/intel/oneapi/compiler/2024.2/bin/icx" CACHE STRING "C compiler" FORCE)
  #set(CMAKE_C_COMPILER "/home/llvm/build/install/bin/cmcc" CACHE STRING "C compiler" FORCE)
endif()

if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "/opt/intel/oneapi/compiler/2024.2/bin/icpx" CACHE STRING "C++ compiler" FORCE)
  #set(CMAKE_CXX_COMPILER "/home/llvm/build/install/bin/cmcc" CACHE STRING "C++ compiler" FORCE)
endif()

if(POLICY CMP0022)
  cmake_policy(SET CMP0022 NEW)
endif()

# Foo::Bar always refers to an IMPORTED target
if(POLICY CMP0028)
  cmake_policy(SET CMP0028 NEW)
endif()

if(POLICY CMP0054)
  cmake_policy(SET CMP0054 NEW)
endif()

# Enable RPATH on MacOS/OSX
if(POLICY CMP0042)
  cmake_policy(SET CMP0042 NEW)
endif()

# Do not export symbols from executables
if(POLICY CMP0065)
  cmake_policy(SET CMP0065 NEW)
endif()

# Pass linker flags to try_compile
if(POLICY CMP0056)
  cmake_policy(SET CMP0056 NEW)
endif()

# Always link with full path
if(POLICY CMP0060)
  cmake_policy(SET CMP0060 NEW)
endif()

# Pass compiler flags to try_compile
if(POLICY CMP0066)
  cmake_policy(SET CMP0066 NEW)
endif()

# Use <PackageName>_ROOT env. variable as a prefix
if(POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()

# Install rules order
if(POLICY CMP0082)
  cmake_policy(SET CMP0082 NEW)
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "")
  message(STATUS "CMAKE_BUILD_TYPE is unset, defaulting to Release")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING
    "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel RelWithAssert RelWithMDd...")
endif()

set(PROJECT_NAME "XHCL")
set(PROJECT_FULL_NAME "XinHe High Performance Compute Library for SYCL (XHCL)")
set(PROJECT_VERSION "0.0.0")

if(CMAKE_VERSION VERSION_LESS 3.0)
  project(${PROJECT_NAME} C CXX)
else()
  cmake_policy(SET CMP0048 NEW)
  project(${PROJECT_NAME} VERSION "${PROJECT_VERSION}" LANGUAGES C CXX)
endif()

# Set the target architecture.
if(NOT XHCL_TARGET_ARCH)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64.*|AARCH64.*|arm64.*|ARM64.*)")
    set(XHCL_TARGET_ARCH "AARCH64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ppc64.*|PPC64.*|powerpc64.*)")
    set(XHCL_TARGET_ARCH "PPC64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(s390x.*|S390X.*)")
    set(XHCL_TARGET_ARCH "S390X")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(rv.*|RV.*|riscv.*|RISCV.*)")
    set(XHCL_TARGET_ARCH "RV64")
  else()
    set(XHCL_TARGET_ARCH "X64")
  endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

set(LIB_PACKAGE_NAME "xhcl")
set(CMAKE_SRC_CCXX_FLAGS) # SRC specifics
set(CMAKE_EXAMPLE_CCXX_FLAGS) # EXAMPLE specifics
set(CMAKE_TEST_CCXX_FLAGS) # TESTS specifics

string(TOUPPER "${CMAKE_BUILD_TYPE}" UPPERCASE_CMAKE_BUILD_TYPE)

# Set output directories for the project
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

message(STATUS "XHCL_TARGET_ARCH: ${XHCL_TARGET_ARCH}")

option(CUDA_PLATFORM "NVIDIA GPU" ON)
option(ROCM_PLATFORM "AMD GPU" OFF)
option(COREX_PLATFORM "COREX GPU" OFF)
option(ONEAPI_PLATFORM "INTEL GPU" OFF)
option(VUCA_PLATFORM "VAST GPU" OFF)
option(HYGON_PLATFORM "HYGON GPU" OFF)
option(DEBUG_MODE "debug mode" OFF)
option(BUILD_SHARED_LIBRARY "build shared library" ON)
option(BUILD_TEST "build test .bin/.exe" ON)
option(BUILD_BENCHMARK " build benchmark" ON)
option(BUILD_TEST_MODULE "build test_module" OFF)
option(BF16_SUP "BF16 support" ON)
option(INT8_SUP "INT8 support" ON)

if(CUDA_PLATFORM AND ROCM_PLATFORM)
  message(FATAL_ERROR "You cannot set both CUDA_PLATFORM and ROCM_PLATFORM to ON simultaneously. "
                      "Please choose only one platform: NVIDIA (CUDA) or AMD (ROCm).")
endif()

if(BF16_SUP)
  add_definitions(-DBF16_SUP)
endif(BF16_SUP)

if(INT8_SUP)
  add_definitions(-DINT8_SUP)
endif(INT8_SUP)

if(DEBUG_MODE)
  add_definitions(-DDEBUG_MODE)
endif(DEBUG_MODE)

include_directories("/home/llvm/build/install/include")

if(CUDA_PLATFORM)
  add_compile_definitions(NVIDIA_PLATFORM)
  add_compile_definitions(SET_DEVICE_CUDA)

  # 设置 CUDA 相关的参数
  find_package(CUDA REQUIRED)
  include_directories(${CUDA_INCLUDE_DIRS})

  find_path(CUDNN_INCLUDE_DIR cudnn.h
    HINTS
    ${CUDA_TOOLKIT_ROOT_DIR}
    "/usr/local/cuda"
    # "/usr/local/corex"
    "/usr/"
    "/home/cudnn/"
    PATH_SUFFIXES include include/cudnn include/x86_64-linux-gnu/cudnn
  )

  find_library(CUDNN_LIBRARY
    NAMES cudnn
    HINTS
    ${CUDA_TOOLKIT_ROOT_DIR}
    "/usr/local/cuda"
    # "/usr/local/corex"
    "/usr/"
    "/home/cudnn/"
    PATH_SUFFIXES lib64 lib lib/x86_64-linux-gnu/cudnn
  )

  if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
    set(CUDNN_FOUND TRUE)
  else()
    set(CUDNN_FOUND FALSE)
  endif()

  if(CUDNN_FOUND)
    set(CUDNN_LIBRARIES ${CUDNN_LIBRARY})
    set(CUDNN_INCLUDE_DIRS ${CUDNN_INCLUDE_DIR})
    include_directories(${CUDNN_INCLUDE_DIRS})
    message(STATUS "Found cuDNN: ${CUDNN_LIBRARY}")
    message(STATUS "cuDNN include directory: ${CUDNN_INCLUDE_DIR}")
  else()
    message(FATAL_ERROR "cuDNN not found!")
  endif()
endif()

if(ROCM_PLATFORM)
  add_compile_definitions(AMD_PLATFORM)
  add_compile_definitions(SET_DEVICE_ROCM)

    find_package(hip REQUIRED
      HINTS
      /opt/rocm
      /custom/rocm/install
      $ENV{ROCM_PATH}
      PATH_SUFFIXES lib/cmake/hip share/cmake/hip lib/cmake hip/cmake
    )
    include_directories(${HIP_INCLUDE_DIRS})
    message(STATUS "Found HIP_INCLUDE_DIRS: ${HIP_INCLUDE_DIRS}")

    find_path(MIOPEN_INCLUDE_DIR miopen/miopen.h
        HINTS
            ${ROCM_PATH}            
            ${HIP_PATH}             
            /opt/rocm               
            /opt/rocm-*/            
            /usr/local              
            /usr
        PATH_SUFFIXES include include/rocm include/rocm/miopen
    )
    include_directories(${MIOPEN_INCLUDE_DIR})
    message(STATUS "MIOPEN_INCLUDE_DIR: ${MIOPEN_INCLUDE_DIR}")

    find_library(MIOPEN_LIBRARY
        NAMES MIOpen libMIOpen        
        HINTS
            ${ROCM_PATH}
            ${HIP_PATH}
            /opt/rocm
            /opt/rocm-*/
            /usr/local
            /usr
        PATH_SUFFIXES lib lib64 lib/rocm lib/rocm/miopen
    )
    message(STATUS "MIOPEN_LIBRARY: ${MIOPEN_LIBRARY}")

    if(MIOPEN_INCLUDE_DIR AND MIOPEN_LIBRARY)
        set(MIOPEN_FOUND TRUE)
    else()
        set(MIOPEN_FOUND FALSE)
    endif()

    if(MIOPEN_FOUND)
        set(MIOPEN_LIBRARIES ${MIOPEN_LIBRARY})
        set(MIOPEN_INCLUDE_DIRS ${MIOPEN_INCLUDE_DIR})

        message(STATUS "Found MIOpen: ${MIOPEN_LIBRARY}")
        message(STATUS "MIOpen include directory: ${MIOPEN_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "MIOpen not found! Please check your ROCm installation or set ROCM_PATH/HIP_PATH.")
    endif()

    find_path(ROCBLAS_INCLUDE_DIR rocblas.h
        HINTS
            ${ROCM_PATH}
            ${HIP_PATH}
            /opt/rocm
            /opt/rocm-*/
            /usr/local
            /usr
        PATH_SUFFIXES include include/rocblas include/rocm/rocblas
    )
    include_directories(${ROCBLAS_INCLUDE_DIR})
    message(STATUS "ROCBLAS_INCLUDE_DIR: ${ROCBLAS_INCLUDE_DIR}")

    find_library(ROCBLAS_LIBRARY
        NAMES rocblas librocblas
        HINTS
            ${ROCM_PATH}
            ${HIP_PATH}
            /opt/rocm/lib
            /opt/rocm-*/lib
            /usr/local
            /usr
        PATH_SUFFIXES lib lib64 lib/rocm lib/rocm/rocblas
    )
    message(STATUS "ROCBLAS_LIBRARY: ${ROCBLAS_LIBRARY}")
    set(HIP_LIBRARY "/opt/rocm/lib/libamdhip64.so")
    if(NOT ROCBLAS_INCLUDE_DIR OR NOT ROCBLAS_LIBRARY)
        message(FATAL_ERROR "Could not find rocBLAS. Include dir: ${ROCBLAS_INCLUDE_DIR}, Library: ${ROCBLAS_LIBRARY}")
    endif()

endif()

if(COREX_PLATFORM)
  include_directories("/usr/local/corex/include")
  set(CUDA_LIBRARIES "/usr/local/corex/lib64/libcudart.so")
  set(CUDNN_LIBRARY "/usr/local/corex/lib64/libcudnn.so")
  set(CUDA_cublas_LIBRARY "/usr/local/corex/lib64/libcublas.so")
  set(CUDA_PLATFORM ON)
  add_compile_definitions(NVIDIA_PLATFORM)
  add_compile_definitions(SET_DEVICE_CUDA)
endif()

if(ONEAPI_PLATFORM)
  add_compile_definitions(INTEL_PLATFORM)
  add_compile_definitions(SET_DEVICE_ONEAPI)

  include_directories("/home/huangqiang/oneDNN/prebuild/include")
  #-lmkl_sycl -lmkl_intel_ilp64 -lmkl_sequential -lmkl_core -ldnnl
  set(ONEDNN_LIBRARY "/home/huangqiang/oneDNN/prebuild/lib/libdnnl.so")

endif()

if(VUCA_PLATFORM)
  add_compile_definitions(VAST_PLATFORM)
  add_compile_definitions(SET_DEVICE_VUCA)
  include_directories("/opt/vastai/vaststream/include")
  set(VUCA_LIBRARY "/opt/vastai/vaststream/lib/libvnnl.so" "/opt/vastai/vaststream/lib/libvaccrt.so")
endif()

if(HYGON_PLATFORM)
  add_compile_definitions(AMD_PLATFORM)
  add_compile_definitions(SET_DEVICE_ROCM)
  set(HIP_LIBRARY "/opt/dtk/lib/libamdhip64.so")
  set(MIOPEN_LIBRARY "/opt/dtk/lib/libMIOpen.so")
  set(ROCBLAS_LIBRARY "/opt/dtk/lib/librocblas.so")
  include_directories("/opt/dtk/include")
  set(ROCM_PLATFORM ON)
endif()

add_subdirectory(src)

if(BUILD_TEST)
  add_compile_options(-w)
  add_subdirectory(tests)
endif(BUILD_TEST)

if(BUILD_TEST_MODULE)
  add_subdirectory(test_module)
endif(BUILD_TEST_MODULE)

# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
execute_process(COMMAND cp ../tools/cpplint/pre-commit ../.git/hooks)
