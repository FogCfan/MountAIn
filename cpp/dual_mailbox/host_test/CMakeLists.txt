# Test hôte de la boîte aux lettres HP/HE à deux fils d'exécution (REQ-026) :
#   cmake -S cpp/dual_mailbox/host_test -B build/host_mailbox && cmake --build build/host_mailbox
cmake_minimum_required(VERSION 3.21)
project(mailbox_host_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

add_executable(host_mailbox host_mailbox.cpp)
target_include_directories(host_mailbox PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(host_mailbox PRIVATE Threads::Threads)
target_compile_options(host_mailbox PRIVATE -Wall -Wextra -Werror)

add_executable(host_he_watch host_he_watch.cpp)
target_include_directories(host_he_watch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(host_he_watch PRIVATE -Wall -Wextra -Werror)

add_executable(host_he_resume host_he_resume.cpp)
target_include_directories(host_he_resume PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(host_he_resume PRIVATE -Wall -Wextra -Werror)
