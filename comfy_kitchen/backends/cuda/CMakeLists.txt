cmake_minimum_required(VERSION 3.18)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

project(comfy_kitchen_cuda LANGUAGES CXX CUDA)

# Enable compiler launchers only after CMake identifies the host and CUDA
# compilers. This keeps ccache out of the MSVC/NVCC detection probes on
# Windows, while still wrapping all target compilation commands.
if(DEFINED COMFY_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${COMFY_CXX_COMPILER_LAUNCHER}")
    message(STATUS "C++ compiler launcher: ${CMAKE_CXX_COMPILER_LAUNCHER}")
endif()
if(DEFINED COMFY_CUDA_COMPILER_LAUNCHER)
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${COMFY_CUDA_COMPILER_LAUNCHER}")
    message(STATUS "CUDA compiler launcher: ${CMAKE_CUDA_COMPILER_LAUNCHER}")
endif()

find_package(CUDAToolkit REQUIRED)

if(MSVC)
    # MSVC flags
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /std:c++20")
    # Use standard-conforming preprocessor (required by CCCL 2.8+)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Zc:preprocessor")
    # Static runtime linking - embeds C/C++ runtime (no DLL dependencies)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Zi /Od /MTd")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 /MT")
    endif()
else()
    # GCC/Clang flags
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility=hidden -fdiagnostics-color=always")
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
       set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
    else()
       set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
    endif()
endif()

# Find Python (required by nanobind - must use "Python" not "Python3")
# Only require Development.Module for extension modules, not full Development
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED Development.SABIModule)

# Find nanobind
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import nanobind; print(nanobind.cmake_dir())"
    OUTPUT_VARIABLE NB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE NB_RESULT
)

if(NOT NB_RESULT EQUAL 0)
    message(FATAL_ERROR "nanobind not found. Install with: pip install nanobind")
endif()

list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# Check CUDA version
if(CUDAToolkit_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR "ComfyKitchen CUDA backend requires CUDA 12.8 or newer. Found ${CUDAToolkit_VERSION}")
endif()

message(STATUS "Found CUDA version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA toolkit root: ${CUDAToolkit_ROOT}")

# Configure CUDA architectures
# Defaults are defined in setup.py and passed via -DCOMFY_CUDA_ARCHS
# Use setup.py --cuda-archs="..." to override
if(NOT DEFINED COMFY_CUDA_ARCHS)
    message(FATAL_ERROR "COMFY_CUDA_ARCHS must be set (should be passed from setup.py)")
endif()

message(STATUS "CUDA architectures: ${COMFY_CUDA_ARCHS}")
set(CMAKE_CUDA_ARCHITECTURES "${COMFY_CUDA_ARCHS}")

# CUDA-specific flags
set(CUDA_NVCC_FLAGS
    -U__CUDA_NO_HALF_OPERATORS__
    -U__CUDA_NO_HALF_CONVERSIONS__
    -U__CUDA_NO_BFLOAT16_OPERATORS__
    -U__CUDA_NO_BFLOAT16_CONVERSIONS__
    -U__CUDA_NO_BFLOAT162_OPERATORS__
    -U__CUDA_NO_BFLOAT162_CONVERSIONS__
    --expt-relaxed-constexpr
    --expt-extended-lambda
    --use_fast_math
    --compress-mode=size
)

# Pass MSVC standard-conforming preprocessor flag to nvcc (required by CCCL 2.8+)
if(MSVC)
    list(APPEND CUDA_NVCC_FLAGS -Xcompiler=/Zc:preprocessor)
    # Work around MSVC's dependent non-type parameter-pack deduction bug in
    # CuTe (NVIDIA/cutlass#3065). C++20 implicitly enables /permissive-,
    # which produces C3545 in cute/stride.hpp on Windows ARM64.
    if(COMFY_MSVC_PERMISSIVE)
        list(APPEND CUDA_NVCC_FLAGS -Xcompiler=/permissive)
    endif()
    # Suppress harmless warnings from CCCL headers (unused variables in constexpr contexts)
    list(APPEND CUDA_NVCC_FLAGS --diag-suppress=177)
endif()

# Optimization flags
list(APPEND CUDA_NVCC_FLAGS -O3)

# Line info for profiling (Nsight Compute/Systems)
# Can be enabled via setup.py --lineinfo
if(NOT DEFINED COMFY_ENABLE_LINEINFO)
    set(COMFY_ENABLE_LINEINFO OFF)
endif()

if(COMFY_ENABLE_LINEINFO OR CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "Enabling NVCC line information for profiling")
    list(APPEND CUDA_NVCC_FLAGS -lineinfo)
endif()

# Source files
set(CUDA_SOURCES
    ops/per_tensor_quantize.cu
    ops/quantize_nvfp4.cu
    ops/quantize_mxfp8.cu
    ops/cublas_gemm_nvfp4.cu
    ops/cublas_gemm_int8.cu
    ops/cutlass_gemm_int8.cu
    ops/cutlass_gemm_fp16.cu
    ops/cutlass_conv3d_fp16.cu
    ops/group_norm_pad3d.cu
    ops/turing_int8.cu
    ops/int8_linear.cu
    ops/convrot_w4a4.cu
    ops/turing_int4.cu
    ops/rms_rope.cu
    ops/na3d.cu
    sage_attention/sol_attn.cu
    sage_attention/sol_attn_preprocess.cu
    sage_attention/sol_attn_producer.cu
    sage_attention/sol_attn_vtranspose.cu
    sage_attention/sol_attn_route.cu
    sage_attention/sol_attn_exact.cu
    sage_attention/sol_attn_token.cu
    sage_attention/sol_key_order.cu
    sage_attention/vsa2_router.cu
    ops/quantize_svdquant_w4a4.cu
    ops/scaled_mm_svdquant_w4a4.cu
    ops/awq_w4a16.cu
    ops/w4a8_gemm.cu
    ops/memmove.cu
    ops/adaln.cu
    ops/turing_cache_decode.cu
    ops/flash_decode.cu
    ops/gated_delta.cu
    ops/delaunay3d.cu
    ops/mesh_bvh.cu
    ops/connected_components.cu
    ops/edge_collapse.cu
    ops/min_cut.cu
    sage_attention/quant_v_int8.cu
    sage_attention/quant_qk_int8.cu
    sage_attention/turing_cross.cu
    sage_attention/turing_dense.cu
    sage_attention/turing_decode.cu
    sage_attention/sage_attn_launcher.cu
    sage_attention/int8_decode.cu
)

set(CPP_SOURCES
    dlpack_bindings.cpp
    int8_decode_bindings.cpp
)

# Keep CUDA compilation independent of the Python extension target. The
# kernels consume CUDA, DLPack, and project headers only, so a compiler cache
# can reuse their fatbin objects across CPython wheel builds. _C remains the
# only Python-facing shared library.
add_library(comfy_kitchen_cuda_kernels OBJECT ${CUDA_SOURCES})
target_compile_options(comfy_kitchen_cuda_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_NVCC_FLAGS}>
)
target_include_directories(comfy_kitchen_cuda_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/sage_attention
    ${CMAKE_CURRENT_SOURCE_DIR}/flash_compat
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/flash-attention/csrc/flash_attn/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/cutlass/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

# CUTLASS (header-only) for the near-peak INT8 GEMM. Vendored at
# third_party/cutlass (or pass -DCOMFY_CUTLASS_DIR). Optional: without it the
# CUTLASS op compiles to a stub and int8_linear falls back to cuBLAS.
if(NOT DEFINED COMFY_CUTLASS_DIR)
    set(COMFY_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/cutlass/include")
endif()
if(EXISTS "${COMFY_CUTLASS_DIR}/cutlass/version.h")
    message(STATUS "CUTLASS found: ${COMFY_CUTLASS_DIR}")
    target_include_directories(comfy_kitchen_cuda_kernels PRIVATE ${COMFY_CUTLASS_DIR})
    target_compile_definitions(comfy_kitchen_cuda_kernels PRIVATE COMFY_HAVE_CUTLASS)
else()
    message(STATUS "CUTLASS not found at ${COMFY_CUTLASS_DIR} - int8 GEMM uses cuBLAS only")
endif()

# Create the nanobind module
# Python 3.12+: Use stable ABI (abi3) for forward compatibility with 3.13+
# Python 3.10/3.11: Version-specific module (nanobind stable ABI requires 3.12+)
if(Python_VERSION VERSION_GREATER_EQUAL "3.12")
    message(STATUS "Python ${Python_VERSION} detected - enabling stable ABI (abi3)")
    nanobind_add_module(_C NB_STATIC STABLE_ABI LTO ${CPP_SOURCES})
    # Explicitly set abi3 suffix
    if(WIN32)
        set_target_properties(_C PROPERTIES SUFFIX ".abi3.pyd")
    else()
        set_target_properties(_C PROPERTIES SUFFIX ".abi3.so")
    endif()
    target_compile_definitions(_C PRIVATE Py_LIMITED_API=0x030C0000)
else()
    message(STATUS "Python ${Python_VERSION} detected - building version-specific wheel")
    nanobind_add_module(_C NB_STATIC LTO ${CPP_SOURCES})
endif()

target_sources(_C PRIVATE $<TARGET_OBJECTS:comfy_kitchen_cuda_kernels>)

# TMA/WGMMA/UMMA require architecture-specific images. Compile the same unit
# once per requested, validated architecture; generic/SM120 kernels stay in the
# existing target. Family requests (e.g. 100f) also contain the native 100 image.
if(EXISTS "${COMFY_CUTLASS_DIR}/cutlass/version.h")
    set(int8_tma_archs "")
    foreach(arch IN LISTS COMFY_CUDA_ARCHS)
        if(arch MATCHES "^(90|100)(a|f)?(-real)?$")
            list(APPEND int8_tma_archs "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES int8_tma_archs)
    foreach(cc IN LISTS int8_tma_archs)
        add_library(comfy_int8_sm${cc} OBJECT ops/cutlass_gemm_int8_tma.cu)
        set_target_properties(comfy_int8_sm${cc} PROPERTIES
            CUDA_ARCHITECTURES "${cc}a-real"
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_compile_definitions(comfy_int8_sm${cc} PRIVATE COMFY_INT8_GEMM_ARCH=${cc})
        target_compile_options(comfy_int8_sm${cc} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_NVCC_FLAGS}>)
        target_include_directories(comfy_int8_sm${cc} PRIVATE
            "${COMFY_CUTLASS_DIR}" "${COMFY_CUTLASS_DIR}/../tools/util/include")
        target_compile_definitions(comfy_kitchen_cuda_kernels PRIVATE COMFY_HAVE_INT8_SM${cc})
        target_sources(_C PRIVATE $<TARGET_OBJECTS:comfy_int8_sm${cc}>)
    endforeach()
endif()

# Sol-Attn's head width is a compile-time constant (sol_layout.cuh): its sources are built again for
# every width other than 128. This list is the only one: the binding dispatches on it (SOL_WIDTHS) and
# Python reads it back as _C.sol_attn_head_dims.
set(SOL_ATTN_EXTRA_HEAD_DIMS 64 96 256)
list(TRANSFORM SOL_ATTN_EXTRA_HEAD_DIMS REPLACE "(.+)" "X(\\1, name)" OUTPUT_VARIABLE SOL_WIDTHS)
list(JOIN SOL_WIDTHS " " SOL_WIDTHS)
file(CONFIGURE OUTPUT sol_attn_widths.h CONTENT "#define SOL_WIDTHS(X, name) ${SOL_WIDTHS}\n")
target_include_directories(_C PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
set(SOL_ATTN_SOURCES ${CUDA_SOURCES})
list(FILTER SOL_ATTN_SOURCES INCLUDE REGEX "sol_attn")
foreach(hd ${SOL_ATTN_EXTRA_HEAD_DIMS})
    add_library(comfy_sol_attn_hd${hd} OBJECT ${SOL_ATTN_SOURCES})
    target_compile_definitions(comfy_sol_attn_hd${hd} PRIVATE SOL_HEAD_DIM=${hd})
    target_compile_options(comfy_sol_attn_hd${hd} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_NVCC_FLAGS}>)
    target_include_directories(comfy_sol_attn_hd${hd} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/sage_attention ${CUDAToolkit_INCLUDE_DIRS})
    target_sources(_C PRIVATE $<TARGET_OBJECTS:comfy_sol_attn_hd${hd}>)
endforeach()

# The packed converter requires architecture-specific images. Derive these
# from the requested architectures; NVCC supplies the members of 'f' families.
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.1")
    execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-code
        OUTPUT_VARIABLE convrot_gpu_codes RESULT_VARIABLE convrot_list_status)
    if(NOT convrot_list_status EQUAL 0)
        message(FATAL_ERROR "Cannot query NVCC architecture support for ConvRot")
    endif()
    string(REGEX MATCHALL "sm_[0-9]+" convrot_family_archs "${convrot_gpu_codes}")
    list(TRANSFORM convrot_family_archs REPLACE "^sm_" "")
    list(TRANSFORM convrot_family_archs APPEND "a-real")
    set(COMFY_CONVROT_ARCHS "")
    foreach(arch IN LISTS COMFY_CUDA_ARCHS)
        if(NOT arch MATCHES "^([0-9]+)")
            continue()
        endif()
        set(cc "${CMAKE_MATCH_1}")
        if(arch MATCHES "f(-real)?$")
            string(REGEX REPLACE "[0-9]$" "" family "${cc}")
            set(targets ${convrot_family_archs})
            list(FILTER targets INCLUDE REGEX "^${family}[0-9]a-real$")
            list(APPEND COMFY_CONVROT_ARCHS ${targets})
        elseif(cc GREATER_EQUAL 90)
            list(APPEND COMFY_CONVROT_ARCHS "${cc}a-real")
        elseif(cc GREATER_EQUAL 80)
            list(APPEND COMFY_CONVROT_ARCHS "${cc}-real")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES COMFY_CONVROT_ARCHS)
    message(STATUS "ConvRot fast architectures: ${COMFY_CONVROT_ARCHS}")
    if(COMFY_CONVROT_ARCHS)
        set(COMFY_CONVROT_CCS ${COMFY_CONVROT_ARCHS})
        list(TRANSFORM COMFY_CONVROT_CCS REPLACE "[^0-9]" "")
        list(JOIN COMFY_CONVROT_CCS "\\," COMFY_CONVROT_CCS)
        add_library(comfy_convrot_fast OBJECT ops/int8_linear.cu)
        set_target_properties(comfy_convrot_fast PROPERTIES
            CUDA_ARCHITECTURES "${COMFY_CONVROT_ARCHS}"
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_compile_definitions(comfy_convrot_fast PRIVATE
            COMFY_BUILD_CONVROT_FAST "COMFY_CONVROT_CCS=${COMFY_CONVROT_CCS}")
        target_compile_options(comfy_convrot_fast PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_NVCC_FLAGS}>)
        target_include_directories(comfy_convrot_fast PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
        target_compile_definitions(comfy_kitchen_cuda_kernels PRIVATE COMFY_HAVE_CONVROT_BF16)
        target_sources(_C PRIVATE $<TARGET_OBJECTS:comfy_convrot_fast>)
    endif()
endif()

target_compile_definitions(_C PRIVATE NB_STATIC)

# Include directories
target_include_directories(_C PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Link libraries
# Note: cuBLASLt is loaded dynamically at runtime via dlopen/LoadLibrary
# Linux CUDA runtime interoperability fix for issue #245.
# Match the CUDA toolkit selected for compilation and dynamically link its
# runtime without embedding a build-machine-specific library search path.
# On Windows, preserve the existing static-CUDART linkage.
if(UNIX AND NOT APPLE)
    # CMake may find a host libcudart older than the selected NVCC, even when
    # CUDAToolkit_VERSION reports the expected toolchain. An observed build
    # compiled with CUDA 13 but linked to Ubuntu's libcudart.so.11.0.
    # Refuse a compiler/runtime mismatch instead of silently accepting it.
    if(NOT CUDAToolkit_ROOT OR NOT CUDAToolkit_VERSION_MAJOR)
        message(FATAL_ERROR "CUDA toolkit needs explicit CUDAToolkit_ROOT and CUDAToolkit_VERSION_MAJOR")
    endif()
    set(_ck_rt_soname "libcudart.so.${CUDAToolkit_VERSION_MAJOR}")
    set(_ck_rt_candidates
        "${CUDAToolkit_ROOT}/lib/${_ck_rt_soname}"
        "${CUDAToolkit_ROOT}/lib64/${_ck_rt_soname}"
        "${CUDAToolkit_ROOT}/targets/x86_64-linux/lib/${_ck_rt_soname}"
        "${CUDAToolkit_ROOT}/targets/aarch64-linux/lib/${_ck_rt_soname}"
    )
    unset(_ck_selected_cudart)
    foreach(_candidate IN LISTS _ck_rt_candidates)
        if(EXISTS "${_candidate}")
            set(_ck_selected_cudart "${_candidate}")
            break()
        endif()
    endforeach()
    if(NOT _ck_selected_cudart)
        message(FATAL_ERROR
            "CUDA #245: cannot find ${_ck_rt_soname} under selected "
            "CUDAToolkit_ROOT=${CUDAToolkit_ROOT}. Refusing to link an unrelated host CUDA runtime.")
    endif()
    get_target_property(_ck_find_cudart CUDA::cudart IMPORTED_LOCATION)
    message(STATUS "CUDA #245: FindCUDAToolkit CUDA::cudart=${_ck_find_cudart}")
    message(STATUS "CUDA #245: pinned selected CUDA runtime=${_ck_selected_cudart}")
    set_target_properties(comfy_kitchen_cuda_kernels PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    set_target_properties(_C PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    # Link the explicit soname from the selected NVCC toolkit, not a
    # potentially stale CUDA::cudart imported-target cache entry.
    target_link_libraries(_C PRIVATE "${_ck_selected_cudart}")
    # setup.py uses CMAKE_LIBRARY_OUTPUT_DIRECTORY and copies the built extension
    # directly into the wheel: CMake's *build* RPATH is what ships, not an
    # install(TARGETS) step. Never publish absolute build-host CUDA paths.
    # The wheel's CUDA runtime is supplied by the consumer (e.g. PyTorch's
    # already-loaded libcudart.so.<major>), not by a local developer toolkit.
    set_target_properties(_C PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
        INSTALL_RPATH_USE_LINK_PATH FALSE
    )
else()
    target_link_libraries(_C PRIVATE CUDA::cudart_static)
endif()

# On Windows, static cudart requires additional system libraries
if(WIN32)
    target_link_libraries(_C PRIVATE ws2_32)
else()
    # Linux: need libdl for dlopen/dlsym
    target_link_libraries(_C PRIVATE ${CMAKE_DL_LIBS})
endif()

# Ensure Python libraries are properly linked on Windows
if(WIN32)
    target_link_directories(_C PRIVATE ${Python_LIBRARY_DIRS})
endif()

# Fix multi-config generator output directory issue
# By default, multi-config generators put output in Release/Debug subdirectories
# This ensures the library is placed directly in CMAKE_LIBRARY_OUTPUT_DIRECTORY
if(CMAKE_CONFIGURATION_TYPES)
    set_target_properties(_C PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        LIBRARY_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
    )
endif()

# Install target
install(TARGETS _C
    LIBRARY DESTINATION .
    RUNTIME DESTINATION .
)
