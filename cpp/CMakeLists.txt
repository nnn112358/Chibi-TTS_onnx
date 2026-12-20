# Author: @nnn112358
# cmake -S cpp -B cpp/build && cmake --build cpp/build -j   -> cpp/build/chibi
# onnxruntime の公式配布物（Linux x64 / aarch64）を自動で取得する。手元のものを使う場合: -DORT_ROOT=/path/to/onnxruntime-linux-x64-1.32.0
cmake_minimum_required(VERSION 3.18)
project(chibi_onnx_cpp CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ORT_VERSION 1.32.0)
set(ORT_ROOT "" CACHE PATH "onnxruntime の公式配布物を展開した場所（空なら取得する）")
if(NOT ORT_ROOT)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(ORT_PACKAGE onnxruntime-linux-x64-${ORT_VERSION})
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(ORT_PACKAGE onnxruntime-linux-aarch64-${ORT_VERSION})
  else()
    message(FATAL_ERROR "この環境の onnxruntime は自動で取得できない。-DORT_ROOT で指定する")
  endif()
  include(FetchContent)
  FetchContent_Declare(ort URL https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_PACKAGE}.tgz)
  FetchContent_MakeAvailable(ort)
  set(ORT_ROOT ${ort_SOURCE_DIR})
endif()

find_package(OpenMP REQUIRED)
add_executable(chibi src/chibi.cpp src/text.cpp src/vocoder.cpp src/main.cpp)
target_include_directories(chibi PRIVATE include ${ORT_ROOT}/include)
target_link_libraries(chibi PRIVATE OpenMP::OpenMP_CXX ${ORT_ROOT}/lib/libonnxruntime.so)
set_target_properties(chibi PROPERTIES BUILD_RPATH ${ORT_ROOT}/lib)
if(NOT MSVC)
  target_compile_options(chibi PRIVATE -O3 -Wall -Wextra)
  set_source_files_properties(src/vocoder.cpp PROPERTIES COMPILE_OPTIONS -ffast-math)
endif()
