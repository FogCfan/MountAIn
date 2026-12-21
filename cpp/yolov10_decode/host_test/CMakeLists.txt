# Build hôte du décodeur YOLOv10, pour la comparaison avec la référence Python
# (tests/check_yolov10_decode_cpp.py, qui lance ce build lui-même). Sans fichier de toolchain :
#   cmake -S cpp/yolov10_decode/host_test -B build/host_yolov10_decode && cmake --build build/host_yolov10_decode
cmake_minimum_required(VERSION 3.21)
project(yolov10_decode_host_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(host_yolov10_decode
    host_yolov10_decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../yolov10_decode.cpp)
target_include_directories(host_yolov10_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(host_yolov10_decode PRIVATE -Wall -Wextra -Wconversion -Werror)
