# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  86 (Ampere) or 89 (Ada). The fork builds one GPU capability per build; 12.0/12.1 are served by upstream.
#
# Ada fork: upstream's defaults (120 on x86-64, 121 on the Arm64 GB10/N1X) and its "reference capability"
# hack - keeping 120 in an Ada build so message texts and the Blackwell-based test rigs read right - are gone.
# The capability everything sees is the one this tree runs on; the Arm64 CPU support stays (it is a CPU matter
# and combines with an Ada card), only its Blackwell GPU is dropped.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures" FORCE)
endif()

set(BASALT_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 89-real / 89a are still 89
  if(NOT _base MATCHES "^(86|89)$" OR (BASALT_CUDA_CC AND NOT _base STREQUAL BASALT_CUDA_CC))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': this fork builds for one compute capability, sm_86 (Ampere) or sm_89 (Ada); Blackwell cards (12.0, 12.1) are served by upstream")
  endif()
  set(BASALT_CUDA_CC ${_base})
endforeach()
if(NOT BASALT_CUDA_CC)
  message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is empty: name 86 (Ampere) or 89 (Ada)")
endif()
# the architecture of the targets that would use the FP4 / block-scaled tensor-core instructions: always the Ada/Ampere
# kernels here, which the same files carry behind the __CUDA_ARCH__ guards
set(BASALT_CUDA_ARCH_A "${BASALT_CUDA_CC}-real")
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
# <cooperative_groups.h> without libcu++: its own type traits, and no <cuda/atomic>, which brings <chrono> and <format>
# into every kernel file that names a cluster.
add_compile_definitions($<$<COMPILE_LANGUAGE:CUDA>:_CG_LIMIT_INCLUDED_DEPENDENCIES>)
# CMake's finder looks in lib/x64 on Windows (3.31), and CUDA's windows-arm64 packages lay their import libraries in
# lib/arm64 beside it, so name the directory when the toolkit has one. A caller that named it is left alone.
if(BASALT_ARM64 AND WIN32 AND NOT CUDAToolkit_LIBRARY_DIR AND CMAKE_CUDA_COMPILER)
  get_filename_component(_basalt_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  get_filename_component(_basalt_cuda_root "${_basalt_cuda_bin}" DIRECTORY)
  if(IS_DIRECTORY "${_basalt_cuda_root}/lib/arm64")
    set(CUDAToolkit_LIBRARY_DIR "${_basalt_cuda_root}/lib/arm64" CACHE PATH "CUDA's Windows Arm64 libraries")
  endif()
endif()
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
