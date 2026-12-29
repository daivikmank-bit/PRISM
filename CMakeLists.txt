cmake_minimum_required(VERSION 3.20)
project(prism LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PRISM_ENGINE "Build the llama.cpp-based stage engine" ON)
option(PRISM_SANITIZE "Build PRISM code with AddressSanitizer and UBSan" OFF)

find_package(Threads REQUIRED)

# ---- pinned llama.cpp (CPU only, identical flags on every node) ----
if(PRISM_ENGINE)
  set(LLAMA_DIR ${CMAKE_SOURCE_DIR}/third_party/llama.cpp)
  set(STAGE_PATCH ${CMAKE_SOURCE_DIR}/third_party/patches/0001-stage-shard.patch)
  if(NOT EXISTS ${LLAMA_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "llama.cpp is missing: run git submodule update --init")
  endif()
  # Apply the patch once: if it can be reversed, it is already in place.
  execute_process(COMMAND git apply --reverse --check ${STAGE_PATCH}
    WORKING_DIRECTORY ${LLAMA_DIR} RESULT_VARIABLE not_applied OUTPUT_QUIET ERROR_QUIET)
  if(not_applied)
    execute_process(COMMAND git apply ${STAGE_PATCH}
      WORKING_DIRECTORY ${LLAMA_DIR} RESULT_VARIABLE failed)
    if(failed)
      message(FATAL_ERROR "Could not apply ${STAGE_PATCH}; is the submodule at the pinned commit?")
    endif()
  endif()

  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
  set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
  # Plan section 7: every node must produce the same bits, so nothing here may
  # depend on the build machine.
  foreach(off NATIVE METAL BLAS ACCELERATE LLAMAFILE OPENMP)
    set(GGML_${off} OFF CACHE BOOL "" FORCE)
  endforeach()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    foreach(on SSE42 AVX AVX2 FMA F16C BMI2)
      set(GGML_${on} ON CACHE BOOL "" FORCE)
    endforeach()
  endif()
  add_subdirectory(${LLAMA_DIR} EXCLUDE_FROM_ALL)
endif()

# ---- PRISM ----
add_compile_options(-Wall -Wextra)
if(PRISM_SANITIZE)
  add_compile_options(-O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(prism_net STATIC
  src/common/protocol.cpp src/common/socket.cpp
  src/coord/membership.cpp src/worker/activation_log.cpp)
target_include_directories(prism_net PUBLIC src)
target_link_libraries(prism_net PUBLIC Threads::Threads)

if(PRISM_ENGINE)
  add_library(prism_engine STATIC src/worker/stage.cpp)
  target_link_libraries(prism_engine PUBLIC prism_net llama)
endif()

enable_testing()
add_subdirectory(tests)
