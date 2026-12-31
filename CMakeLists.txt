cmake_minimum_required(VERSION 3.16)
project(tiny_gpt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TINY_GPT_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(tiny_gpt_core STATIC src/tiny_gpt.cpp)
target_include_directories(tiny_gpt_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(tiny_gpt_core PRIVATE /W4 /WX)
else()
    target_compile_options(tiny_gpt_core PRIVATE -Wall -Wextra -Werror)
endif()

if(TINY_GPT_SANITIZERS AND NOT MSVC)
    target_compile_options(tiny_gpt_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(tiny_gpt_core PUBLIC -fsanitize=address,undefined)
endif()

add_executable(tiny-gpt src/main.cpp)
target_link_libraries(tiny-gpt PRIVATE tiny_gpt_core)
if(MSVC)
    target_compile_options(tiny-gpt PRIVATE /W4 /WX)
else()
    target_compile_options(tiny-gpt PRIVATE -Wall -Wextra -Werror)
endif()

add_executable(tiny-gpt-bench src/bench.cpp)
target_link_libraries(tiny-gpt-bench PRIVATE tiny_gpt_core)
if(MSVC)
    target_compile_options(tiny-gpt-bench PRIVATE /W4 /WX)
else()
    target_compile_options(tiny-gpt-bench PRIVATE -Wall -Wextra -Werror)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_tiny_gpt tests/test_tiny_gpt.cpp)
    target_link_libraries(test_tiny_gpt PRIVATE tiny_gpt_core)
    if(MSVC)
        target_compile_options(test_tiny_gpt PRIVATE /W4 /WX)
    else()
        target_compile_options(test_tiny_gpt PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(
        NAME tiny_gpt_tests
        COMMAND test_tiny_gpt
            ${CMAKE_CURRENT_SOURCE_DIR}/model/sherlock.tgpt
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/reference.bin
    )
    add_test(
        NAME tiny_gpt_cli_validation
        COMMAND ${CMAKE_COMMAND}
            -DCLI=$<TARGET_FILE:tiny-gpt>
            -DMODEL=${CMAKE_CURRENT_SOURCE_DIR}/model/sherlock.tgpt
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.cmake
    )
endif()
