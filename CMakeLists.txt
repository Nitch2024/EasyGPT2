# Builds EasyGPT2_ggml with the ggml tensor library (downloaded automatically)
#
#   cmake -B build
#   cmake --build build --config Release
#
# Run the program from this folder so it finds the data_ggml folder, for example:
#   build\Release\EasyGPT2_ggml.exe "Alan Turing theorized that computers would one day become"   (Visual Studio)
#   build/EasyGPT2_ggml "Alan Turing theorized that computers would one day become"               (Linux, macOS)

cmake_minimum_required(VERSION 3.14)
project(EasyGPT2 C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
if (MSVC)
    add_compile_options(/utf-8)
endif()

# ggml is downloaded and built as a static library, so the program has no DLL to find at run time
include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(ggml
    GIT_REPOSITORY https://github.com/ggml-org/ggml.git
    GIT_TAG        v0.9.9
    GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(ggml)

# json.hpp is a single file json library, downloaded once into the build folder
if (NOT EXISTS ${CMAKE_BINARY_DIR}/json.hpp)
    file(DOWNLOAD https://github.com/nlohmann/json/releases/download/v3.12.0/json.hpp ${CMAKE_BINARY_DIR}/json.hpp)
endif()

add_executable(EasyGPT2_ggml EasyGPT2_ggml.cpp)
target_include_directories(EasyGPT2_ggml PRIVATE ${CMAKE_BINARY_DIR}) # so #include "json.hpp" finds it
target_link_libraries(EasyGPT2_ggml PRIVATE ggml)
