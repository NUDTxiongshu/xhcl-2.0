if(ASCEND_PLATFORM)
cmake_minimum_required(VERSION 3.14)
else()
cmake_minimum_required(VERSION 2.8.12)
endif()

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/lib")


if(CUDA_PLATFORM)
    if (COREX_PLATFORM)
        project(MultiGPU_ModularBuild LANGUAGES C CXX)

        file(GLOB CORE_SRC
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*.cu"
        )

        set(ILU_COMPILER "/usr/local/corex/bin/clang")
        set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_corex.so)

        message(STATUS "CORE_SRC: ${CORE_SRC}")
        message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")

        add_custom_command(
            OUTPUT ${OUTPUT_SO}
            COMMAND ${ILU_COMPILER}
                -x ivcore
                --cuda-gpu-arch=ivcore11
                -shared
                -fPIC
                -o ${OUTPUT_SO}
                ${CORE_SRC}
                -I${CMAKE_CURRENT_SOURCE_DIR}/include/cuda/
                -I/usr/local/corex/include/
                -L/usr/local/corex/lib64/
                -lcudart
            DEPENDS ${CORE_SRC}
            COMMENT "Building libhardcode_corex.so with ${ILU_COMPILER}"
        )

        add_custom_target(
            hardcode_corex ALL
            DEPENDS ${OUTPUT_SO}
        )
    else()
        project(MultiGPU_ModularBuild LANGUAGES C CXX CUDA)

        include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include/cuda)

        file(GLOB CORE_SRC
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*.cu"
        )

        find_package(CUDAToolkit REQUIRED)

        add_library(hardcode_cuda SHARED ${CORE_SRC})

        target_include_directories(hardcode_cuda PUBLIC
            ${CUDAToolkit_INCLUDE_DIRS}
        )

        target_link_libraries(hardcode_cuda PRIVATE CUDA::cudart)
        target_link_libraries(hardcode_cuda PRIVATE CUDA::cublas)
    endif()
endif()


# ==============================================================
# ---------------------------- ROCm -----------------------------
# ==============================================================
if(ROCM_PLATFORM)
    if(HYGON_PLATFORM)
        project(MultiGPU_ModularBuild LANGUAGES C CXX)

        file(GLOB CORE_SRC
            "${CMAKE_CURRENT_SOURCE_DIR}/src/rocm/*.cpp"
        )

        set(HIPCC "/opt/dtk/bin/hipcc")
        
        set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_rocm.so)

        message(STATUS "CORE_SRC: ${CORE_SRC}")
        message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")
        add_custom_command(
            OUTPUT ${OUTPUT_SO}
            COMMAND ${HIPCC}
                -shared
                -fPIC
                -o ${OUTPUT_SO}
                ${CORE_SRC}
                -I${CMAKE_CURRENT_SOURCE_DIR}/include/rocm
                -L/opt/dtk/lib
                -lamdhip64
            DEPENDS ${CORE_SRC}
            COMMENT "Building libhardcode_rocm.so with ${HIPCC}"
        )

        add_custom_target(
            hardcode_rocm ALL
            DEPENDS ${OUTPUT_SO}
        )
    else ()
        project(MultiGPU_ModularBuild LANGUAGES C CXX HIP)
        # include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include/rocm)

        file(GLOB CORE_SRC
            "${CMAKE_CURRENT_SOURCE_DIR}/src/rocm/*.cpp"
        )

        find_program(HIPCC hipcc REQUIRED)
        
        set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_rocm.so)

        message(STATUS "CORE_SRC: ${CORE_SRC}")
        message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")
        add_custom_command(
            OUTPUT ${OUTPUT_SO}
            COMMAND ${HIPCC}
                -shared
                -fPIC
                -o ${OUTPUT_SO}
                ${CORE_SRC}
                -I${CMAKE_CURRENT_SOURCE_DIR}/include/rocm
                -L/opt/rocm/lib
                -lamdhip64
            DEPENDS ${CORE_SRC}
            COMMENT "Building libhardcode_rocm.so with ${HIPCC}"
        )

        add_custom_target(
            hardcode_rocm ALL
            DEPENDS ${OUTPUT_SO}
        )
    endif()
endif()


# ==============================================================
# ---------------------------- Oneapi-----------------------------
# ==============================================================
if(ONEAPI_PLATFORM)
    project(MultiGPU_ModularBuild LANGUAGES C CXX)

    file(GLOB CORE_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/oneapi/*.cpp"
    )

    set(ICPX "/home/llvm/build/install/bin/cmcc++")
    # set(ENV{LD_LIBRARY_PATH} "/opt/intel/oneapi/compiler/2024.1/lib/:$ENV{LD_LIBRARY_PATH}")
    set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_oneapi.so)

    message(STATUS "CORE_SRC: ${CORE_SRC}")
    message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")
    add_custom_command(
        OUTPUT ${OUTPUT_SO}
        COMMAND ${ICPX}
            -shared
            -fPIC
            -fsycl
            -fsycl-targets=spir64
            -o ${OUTPUT_SO}
            ${CORE_SRC}
            -I${CMAKE_CURRENT_SOURCE_DIR}/include/oneapi/
            -I/home/llvm/build/install/include/
            -L/home/llvm/build/install/lib/
            #-l${ONEDNN_LIBRARY}
        DEPENDS ${CORE_SRC}
        COMMENT "Building libhardcode_oneapi.so with ${ICPX}"
    )

    add_custom_target(
        hardcode_oneapi ALL
        DEPENDS ${OUTPUT_SO}
    )
endif()

#==============================================================
#---------------------------- Vuca-----------------------------
#==============================================================
if(VUCA_PLATFORM)
    project(MultiGPU_ModularBuild LANGUAGES C CXX)
    add_compile_definitions(VUCA_DEVICE)
    include_directories(
        ${CMAKE_SOURCE_DIR}/../../tools/doctest/
        ${CMAKE_SOURCE_DIR}/../../tools/nanobench/
        /opt/vastai/vaststream/include
    )

    file(GLOB CORE_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/vuca/*.cpp"
    )

    set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_vuca.so)

    message(STATUS "CORE_SRC: ${CORE_SRC}")
    message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")
    add_custom_command(
        OUTPUT ${OUTPUT_SO}
        COMMAND g++
            -shared
            -fPIC
            -o ${OUTPUT_SO}
            ${CORE_SRC}
            -I${CMAKE_CURRENT_SOURCE_DIR}/include/vuca/
            -I/opt/vastai/vaststream/include/
            -L/opt/vastai/vaststream/lib/
            -lvnnl
            -lvaccrt
            -lodsp
            -Wl,-rpath=/opt/vastai/vaststream/lib
        DEPENDS ${CORE_SRC}
        COMMENT "Building libhardcode_vuca.so with g++"
    )

    add_custom_target(
        hardcode_vuca ALL
        DEPENDS ${OUTPUT_SO}
    )

    add_executable(vuca_perf ${CMAKE_SOURCE_DIR}/api_perf.cpp ${CMAKE_SOURCE_DIR}/main_perf.cpp)
    add_executable(vuca_acc ${CMAKE_SOURCE_DIR}/api_acc.cpp ${CMAKE_SOURCE_DIR}/main_acc.cpp)
    target_link_libraries(vuca_perf ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_vuca.so)
    target_link_libraries(vuca_acc ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_vuca.so)
endif()

# ==============================================================
# ---------------------------- Supa-----------------------------
# ==============================================================
if(SUPA_PLATFORM)
    add_compile_definitions(SUPA_DEVICE)
    project(MultiGPU_ModularBuild LANGUAGES C CXX)
    include_directories(
        ${CMAKE_SOURCE_DIR}/../../tools/doctest/
        ${CMAKE_SOURCE_DIR}/../../tools/nanobench/
    )

    file(GLOB CORE_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/supa/*.cpp"
    )

    set(SUPA_PATH "/usr/local/birensupa/sdk/1.9.0.0.rc1/")
    set(BRCC_COMPILER "${SUPA_PATH}/brcc/bin/brcc")
    set(SUBLAS_INC "${SUPA_PATH}/sublas/include")
    set(SUBLAS_LIB "${SUPA_PATH}/sublas/lib")
    
    set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_supa.so)

    message(STATUS "CORE_SRC: ${CORE_SRC}")
    message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")
    add_custom_command(
        OUTPUT ${OUTPUT_SO}
        COMMAND ${BRCC_COMPILER}
            -x supa
            -shared
            -fPIC
            -o ${OUTPUT_SO}
            ${CORE_SRC}
            -I${CMAKE_CURRENT_SOURCE_DIR}/include/supa
            -I${SUBLAS_INC}
            -L${SUBLAS_LIB}
            -lsublas
            -I${SUPA_PATH}/supa/include
            -L${SUPA_PATH}/supa/lib
            -lsupa-runtime
            -lpthread -ldl 
        DEPENDS ${CORE_SRC}
        COMMENT "Building libhardcode_supa.so with ${BRCC_COMPILER}"
    )

    add_custom_target(
        hardcode_supa ALL
        DEPENDS ${OUTPUT_SO}
    )

    add_executable(supa_perf ${CMAKE_SOURCE_DIR}/api_perf.cpp ${CMAKE_SOURCE_DIR}/main_perf.cpp)
    add_executable(supa_acc ${CMAKE_SOURCE_DIR}/api_acc.cpp ${CMAKE_SOURCE_DIR}/main_acc.cpp)
    target_link_libraries(supa_perf ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_supa.so)
    target_link_libraries(supa_acc ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_supa.so)
endif()

# ==============================================================
# ---------------------------- Ascend----------------------------
# ==============================================================
if(ASCEND_PLATFORM)
    project(MultiGPU_ModularBuild LANGUAGES C CXX)
    add_compile_definitions(ASCEND_DEVICE)
    include_directories(
        ${CMAKE_SOURCE_DIR}/../../tools/doctest/
        ${CMAKE_SOURCE_DIR}/../../tools/nanobench/
        /usr/local/Ascend/ascend-toolkit/latest/include
    )

    file(GLOB CORE_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ascend/*.cpp"
    )

    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    set(ASCEND_INC "${ASCEND_PATH}/include")
    set(ASCEND_LIB "${ASCEND_PATH}/lib64")
    
    set(OUTPUT_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_ascend.so)

    message(STATUS "CORE_SRC: ${CORE_SRC}")
    message(STATUS "OUTPUT_SO: ${OUTPUT_SO}")
    add_custom_command(
        OUTPUT ${OUTPUT_SO}
        COMMAND g++
            -shared
            -fPIC
            -o ${OUTPUT_SO}
            ${CORE_SRC}
            -I${CMAKE_CURRENT_SOURCE_DIR}/include/ascend
            -I${ASCEND_INC}
            -L${ASCEND_LIB}
            -lascendcl
            -lnnopbase
            -lopapi
        DEPENDS ${CORE_SRC}
        COMMENT "Building libhardcode_ascend.so with g++"
    )

    add_custom_target(
        hardcode_ascend ALL
        DEPENDS ${OUTPUT_SO}
    )
    add_executable(ascend_perf ${CMAKE_SOURCE_DIR}/api_perf.cpp ${CMAKE_SOURCE_DIR}/main_perf.cpp)
    add_executable(ascend_acc ${CMAKE_SOURCE_DIR}/api_acc.cpp ${CMAKE_SOURCE_DIR}/main_acc.cpp)
    target_link_libraries(ascend_perf ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_ascend.so)
    target_link_libraries(ascend_acc ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libhardcode_ascend.so)
endif()
