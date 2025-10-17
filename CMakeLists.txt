cmake_minimum_required(VERSION 3.10)
project(SampleShellLib)

# Specify the C++ standard
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Source file
set(SOURCE_FILE sampleShell.cpp)

# Output directories
set(EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/exe)
set(LIBRARY_OUTPUT_PATH ${CMAKE_BINARY_DIR}/exe)

# Platform-specific settings
if(APPLE)
    message(STATUS "Building for macOS...")
    add_library(sampleShell SHARED ${SOURCE_FILE})
    set_target_properties(sampleShell PROPERTIES
        OUTPUT_NAME "sampleShell"   # <- no extra "lib" here
        SUFFIX ".dylib"
        ARCHIVE_OUTPUT_DIRECTORY ${LIBRARY_OUTPUT_PATH}
        LIBRARY_OUTPUT_DIRECTORY ${LIBRARY_OUTPUT_PATH}
    )
    target_compile_options(sampleShell PRIVATE -arch x86_64)

elseif(UNIX)
    message(STATUS "Building for Linux...")
    add_library(sampleShell SHARED ${SOURCE_FILE})
    set_target_properties(sampleShell PROPERTIES
        OUTPUT_NAME "sampleShell"   # <- fixed
        SUFFIX ".so"
        POSITION_INDEPENDENT_CODE ON
        ARCHIVE_OUTPUT_DIRECTORY ${LIBRARY_OUTPUT_PATH}
        LIBRARY_OUTPUT_DIRECTORY ${LIBRARY_OUTPUT_PATH}
    )

elseif(WIN32)
    message(STATUS "Building for Windows...")
    add_library(sampleShell SHARED ${SOURCE_FILE})
    set_target_properties(sampleShell PROPERTIES
        OUTPUT_NAME "sampleShell"
        SUFFIX ".dll"
        ARCHIVE_OUTPUT_DIRECTORY ${LIBRARY_OUTPUT_PATH}
        LIBRARY_OUTPUT_DIRECTORY ${LIBRARY_OUTPUT_PATH}
    )

else()
    message(FATAL_ERROR "Unsupported platform!")
endif()
