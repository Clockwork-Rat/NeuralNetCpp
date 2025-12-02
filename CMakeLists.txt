cmake_minimum_required(VERSION 3.15)

project(NeuralNetwork LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(Boost_USE_STATIC_LIBS OFF)
set(Boost_USE_MULTITHREADED ON)
set(Boost_USE_STATIC_RUNTIME OFF)

find_package(Boost REQUIRED COMPONENTS program_options regex filesystem iostreams)

add_executable(nn_etymology src/main.cpp)

include_directories(
    include
)

add_library(
    network
    src/network.cpp
    src/util.cpp
)

target_link_libraries(nn_etymology PUBLIC network)