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
set(LLAMA_DIR ${CMAKE_SOURCE_DIR}/third_party/llama.cpp)
if(NOT EXISTS ${LLAMA_DIR}/CMakeLists.txt)
  message(FATAL_ERROR "llama.cpp is missing: run git submodule update --init")
endif()
if(PRISM_ENGINE)
  set(STAGE_PATCH ${CMAKE_SOURCE_DIR}/third_party/patches/0001-stage-shard.patch)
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
  src/common/control.cpp src/common/log.cpp src/common/protocol.cpp src/common/socket.cpp
  src/coord/cluster.cpp src/coord/membership.cpp src/coord/metrics.cpp src/coord/planner.cpp
  src/coord/recovery.cpp src/coord/sampler.cpp src/coord/scheduler.cpp
  src/worker/activation_log.cpp)
target_include_directories(prism_net PUBLIC src)
target_include_directories(prism_net SYSTEM PUBLIC ${LLAMA_DIR}/vendor)  # nlohmann/json
target_link_libraries(prism_net PUBLIC Threads::Threads)

if(PRISM_ENGINE)
  # llama.cpp builds this only for its own programs.
  add_library(prism_httplib STATIC ${LLAMA_DIR}/vendor/cpp-httplib/httplib.cpp)
  target_compile_options(prism_httplib PRIVATE -w)
  target_link_libraries(prism_httplib PUBLIC Threads::Threads)

  add_library(prism_engine STATIC
    src/worker/stage.cpp src/worker/worker.cpp src/coord/generate.cpp src/coord/tokenizer.cpp)
  target_link_libraries(prism_engine PUBLIC prism_net llama)

  # Two nodes may only work together if this text is the same on both.
  execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY ${LLAMA_DIR}
    OUTPUT_VARIABLE llama_commit OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  file(MD5 ${STAGE_PATCH} patch_hash)
  string(SUBSTRING ${patch_hash} 0 8 patch_hash)
  set(build_id "llama.cpp ${llama_commit} patch ${patch_hash} ${CMAKE_BUILD_TYPE}")
  string(APPEND build_id " ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR} ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")

  add_executable(prism_worker src/worker/worker_main.cpp)
  target_compile_definitions(prism_worker PRIVATE PRISM_BUILD_ID="${build_id}")
  # The dashboard is one file, compiled into the coordinator.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS dashboard/index.html)
  file(READ dashboard/index.html DASHBOARD_HTML)
  file(CONFIGURE OUTPUT generated/coord/dashboard.h @ONLY CONTENT
    "static const char kDashboard[] = R\"PRISM(@DASHBOARD_HTML@)PRISM\";\n")
  add_executable(prism_coord src/coord/coord_main.cpp src/coord/http_api.cpp)
  target_include_directories(prism_coord PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  target_link_libraries(prism_coord PRIVATE prism_httplib)
  add_executable(prism_single tools/single.cpp)
  foreach(program prism_worker prism_coord prism_single)
    target_link_libraries(${program} PRIVATE prism_engine)
  endforeach()
endif()

enable_testing()
add_subdirectory(tests)
