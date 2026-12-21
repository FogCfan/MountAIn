# Build hôte du module de recadrage, pour la comparaison avec la référence Python
# (tests/check_crop_cpp.py, qui lance ce build lui-même). Sans fichier de toolchain :
#   cmake -S cpp/crop/host_test -B build/host_crop && cmake --build build/host_crop
cmake_minimum_required(VERSION 3.21)
project(crop_host_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(host_crop
    host_crop.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../crop.cpp)
target_include_directories(host_crop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(host_crop PRIVATE -Wall -Wextra -Wconversion -Werror)
