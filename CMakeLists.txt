
cmake_minimum_required(VERSION 3.20)

project(SLIC_OpenCL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(SLIC_OpenCL
    src/main.cpp
    src/slic_cpu.cpp
    src/slic_opencl.cpp
    src/opencl_manager.cpp
    src/slic_gslicr_cpu.cpp
    src/slic_gslicr_opencl.cpp
)

target_include_directories(SLIC_OpenCL PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(SLIC_OpenCL PRIVATE
    OpenCL::OpenCL
    ${OpenCV_LIBS}
)

target_compile_definitions(SLIC_OpenCL PRIVATE
    CL_TARGET_OPENCL_VERSION=120
)
