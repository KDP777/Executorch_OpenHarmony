cmake_minimum_required(VERSION 3.29 FATAL_ERROR)
project(executorch_test CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set options for executorch build.
option(EXECUTORCH_ENABLE_LOGGING "" ON)
option(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER "" ON)
option(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR "" ON)
option(EXECUTORCH_BUILD_EXTENSION_MODULE "" ON)
option(EXECUTORCH_BUILD_EXTENSION_TENSOR "" ON)
# option(EXECUTORCH_BUILD_KERNELS_OPTIMIZED "" ON)
# option(EXECUTORCH_BUILD_XNNPACK "" ON)

# Add ExecuTorch subdirectory
add_subdirectory("executorch")

set(DEMO_SOURCES main.cpp)

# Create executable
add_executable(executorch_test ${DEMO_SOURCES})

# Include directories
target_include_directories(executorch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Link libraries
link_directories("/mnt/ext1/workshop/CNN_executorch/build_ohos/executorch/kernels/portable")

target_link_libraries(
  executorch_test
  PRIVATE executorch
          extension_module_static
          extension_tensor
          # optimized_native_cpu_ops_lib #使用EigenBLAS的优化算子
          portable_kernels #基础算子
          portable_ops_lib #基础算子
)

# Set output directory
set_target_properties(executorch_test
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
