cmake_minimum_required(VERSION 3.16)
project(WarehouseDamageCPPCore LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

add_executable(dl_foundations_sandbox src/main.cpp)

enable_testing()
add_test(NAME FoundationsTest COMMAND dl_foundations_sandbox)
