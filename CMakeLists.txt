cmake_minimum_required(VERSION 3.20)
project(vectordb_hnsw_pq8 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /W4)
else()
    add_compile_options(-O3 -Wall -Wextra -Wpedantic)
endif()

add_library(vectordb_core STATIC
    src/pq.cpp
    src/mmap_store.cpp
    src/hnsw.cpp
)
target_include_directories(vectordb_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(vectordb_cli src/main.cpp)
target_link_libraries(vectordb_cli PRIVATE vectordb_core)

enable_testing()
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE vectordb_core)
add_test(NAME vectordb_engine_tests COMMAND test_engine)
