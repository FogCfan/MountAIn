# Build hôte du module de vote sur plusieurs images, pour la comparaison avec la référence Python
# (tests/check_vote_cpp.py, qui lance ce build lui-même ; cf. REQ-014, REQ-015). Sans fichier de toolchain :
#   cmake -S cpp/vote/host_test -B build/host_vote && cmake --build build/host_vote
cmake_minimum_required(VERSION 3.21)
project(vote_host_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(host_vote
    host_vote.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vote.cpp)
target_include_directories(host_vote PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(host_vote PRIVATE -Wall -Wextra -Wconversion -Werror)
