cmake_minimum_required(VERSION 3.14)
project(OpenCVTutorial)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(GTest REQUIRED)

# Core library
add_library(core_lib src/image_utils.cpp)
target_include_directories(core_lib PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(core_lib PUBLIC ${OpenCV_LIBS})

# Main executable
add_executable(app src/main.cpp)
target_link_libraries(app PRIVATE core_lib)

# Unit tests
enable_testing()

add_executable(unit_tests tests/test_image_utils.cpp)
target_link_libraries(unit_tests PRIVATE core_lib GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(unit_tests)
