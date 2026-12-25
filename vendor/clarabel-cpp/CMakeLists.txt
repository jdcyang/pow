cmake_minimum_required(VERSION 3.16)
project(clarabel VERSION 0.11.1 LANGUAGES CXX)

# Self-contained C++ port of the Clarabel conic interior point solver.
# No third-party dependencies.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

file(GLOB_RECURSE CLARABEL_SOURCES CONFIGURE_DEPENDS src/*.cpp)

add_library(clarabel STATIC ${CLARABEL_SOURCES})
target_include_directories(clarabel PUBLIC include)

# tests
enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(test_src ${TEST_SOURCES})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE clarabel)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# examples
file(GLOB EXAMPLE_SOURCES CONFIGURE_DEPENDS examples/*.cpp)
foreach(example_src ${EXAMPLE_SOURCES})
    get_filename_component(example_name ${example_src} NAME_WE)
    add_executable(${example_name} ${example_src})
    target_link_libraries(${example_name} PRIVATE clarabel)
endforeach()
