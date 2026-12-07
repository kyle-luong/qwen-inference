cmake_minimum_required(VERSION 3.24)
project(qwen_inference LANGUAGES CXX)

option(QWEN_CUDA "Build the GPU engine and its tests" ON)
# CMake 3.24 does not support CMAKE_CUDA_STANDARD 20 with nvcc.
add_compile_options(-std=c++20 "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
enable_testing()

add_executable(test_weights tests/weights.cpp src/weights.cpp)
add_test(NAME loader COMMAND test_weights)

if(QWEN_CUDA)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(engine STATIC src/weights.cpp src/kernels.cu src/model.cu)
  target_link_libraries(engine PUBLIC CUDA::cudart CUDA::cublas)
  add_executable(qwen src/main.cpp)
  target_link_libraries(qwen PRIVATE engine)

  add_executable(test_verify tests/verify.cu)
  target_link_libraries(test_verify PRIVATE engine)
  foreach(name primitives forward decode)
    add_test(NAME ${name} COMMAND test_verify ${name} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endforeach()

  string(TOUPPER "${CMAKE_BUILD_TYPE}" type)
  file(WRITE ${CMAKE_BINARY_DIR}/build.json "{
  \"type\": \"${CMAKE_BUILD_TYPE}\",
  \"cxx\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"cuda\": \"${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\",
  \"cuda_architectures\": \"${CMAKE_CUDA_ARCHITECTURES}\",
  \"cxx_flags\": \"${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${type}}\",
  \"cuda_flags\": \"${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${type}}\"
}
")
endif()
