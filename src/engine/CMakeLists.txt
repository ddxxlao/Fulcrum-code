cmake_minimum_required(VERSION 3.24)
project(fulcrum_engine LANGUAGES CXX)

set(fulcrum_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_library(hero_spec STATIC
    ../spec/suffix_drafter.cpp
    ../spec/controller.cpp
    ../spec/draft_policy.cpp
    ../spec/draft_source.cpp)
target_include_directories(hero_spec PUBLIC "${fulcrum_root}/include")
target_compile_features(hero_spec PUBLIC cxx_std_20)

add_library(fulcrum_engine STATIC generation.cpp cache_plan.cpp)
add_library(fulcrum::engine ALIAS fulcrum_engine)
target_include_directories(fulcrum_engine PUBLIC "${fulcrum_root}/include")
target_compile_features(fulcrum_engine PUBLIC cxx_std_20)
target_link_libraries(fulcrum_engine PUBLIC hero_spec)

add_executable(fulcrum_timeline_bench EXCLUDE_FROM_ALL "${fulcrum_root}/hero/bench/timeline_bench.cpp")
target_link_libraries(fulcrum_timeline_bench PRIVATE fulcrum::engine)

option(FULCRUM_BUILD_TESTS "Build portable inference tests" ${PROJECT_IS_TOP_LEVEL})
if(FULCRUM_BUILD_TESTS OR HERO_BUILD_TESTS)
  enable_testing()
  function(fulcrum_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE fulcrum::engine)
    add_test(NAME ${name} COMMAND ${name})
  endfunction()
  foreach(name IN ITEMS suffix_drafter controller draft_policy spec_start)
    fulcrum_test(${name}_test ../spec/${name}_test.cpp)
  endforeach()
  fulcrum_test(pcie_hero_test ../core/pcie_hero_test.cpp)
  foreach(name IN ITEMS generation scheduler routing cache_plan timeline native_slots)
    fulcrum_test(fulcrum_${name}_test "${fulcrum_root}/tests/engine/${name}_test.cpp")
  endforeach()
endif()
