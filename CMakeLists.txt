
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

# Aplikacja GUI Qt 6
find_package(Qt6 REQUIRED COMPONENTS Widgets)

qt_standard_project_setup()

qt_add_executable(SLIC_GUI
    app/main.cpp
    app/MainWindow.cpp
    app/MainWindow.h
    app/ImageViewer.cpp
    app/ImageViewer.h

    src/slic_cpu.cpp
    src/slic_opencl.cpp
    src/opencl_manager.cpp
    src/slic_gslicr_cpu.cpp
    src/slic_gslicr_opencl.cpp
)

target_link_libraries(SLIC_GUI PRIVATE
    Qt6::Widgets
)
target_include_directories(SLIC_GUI PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(SLIC_GUI PRIVATE
    OpenCL::OpenCL
    ${OpenCV_LIBS}
)
set_target_properties(SLIC_GUI PROPERTIES
    WIN32_EXECUTABLE TRUE
)
add_custom_command(TARGET SLIC_GUI POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory
        "$<TARGET_FILE_DIR:SLIC_GUI>/platforms"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_BINARY_DIR}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}/Qt6/plugins/platforms/qwindows.dll"
        "$<TARGET_FILE_DIR:SLIC_GUI>/platforms/qwindows.dll"
)