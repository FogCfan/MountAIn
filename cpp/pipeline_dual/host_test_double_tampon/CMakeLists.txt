# Test hôte de l'alternance du double tampon RGB (cpp/pipeline_dual/double_tampon.cpp) :
#   cmake -S cpp/pipeline_dual/host_test_double_tampon -B build/host_double_tampon && cmake --build build/host_double_tampon
cmake_minimum_required(VERSION 3.21)
project(double_tampon_host_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(host_dt host_dt.cpp ../double_tampon.cpp)
target_include_directories(host_dt PRIVATE ..)
target_compile_definitions(host_dt PRIVATE DT_HOTE=1)
target_compile_options(host_dt PRIVATE -Wall -Wextra -Werror)
