set(llama_src "${FULCRUM_LLAMA_SOURCE}/src")
set(cache_source "${llama_src}/llama-moe-cache.cpp")
file(SHA256 "${cache_source}" cache_hash)
if(NOT cache_hash STREQUAL "374684593d574c3c69672e26cc161388f918cd81e03b53879201e5ead5694570")
  message(FATAL_ERROR "The scheduled backend requires llama.cpp revision 1579b02545274244eb159d204218d8dfab37baf0")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cache_source}")
foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
  find_library(${component}_path ${component} PATHS "${FULCRUM_LLAMA_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
  list(APPEND ggml_libs "${${component}_path}")
endforeach()
set(LLAMA_VERSION "1.1.1-fulcrum")
set(LLAMA_BUILD_COMMIT "1579b025")
configure_file("${llama_src}/llama-version.h.in" llama-version.h @ONLY)
file(READ "${cache_source}" original)
string(FIND "${original}" "namespace {" start)
string(FIND "${original}" "using llama_moe_cache_scales" end)
string(SUBSTRING "${original}" 0 ${start} prefix)
string(SUBSTRING "${original}" ${end} -1 rest)
string(FIND "${rest}" "const uint32_t share_q =" start)
string(FIND "${rest}" "if (has_cpu) {" end)
string(SUBSTRING "${rest}" 0 ${start} body)
string(SUBSTRING "${rest}" ${end} -1 suffix)
string(REPLACE "%.0f%% of the misses on the CPU" "Fulcrum post-gating placement" body "${body}")
string(REPLACE ", 100.0*cpu_share);" ");" body "${body}")
string(REPLACE "struct llama_moe_cache::impl {" "struct llama_moe_cache::impl {
    fulcrum::PlacementSession * session = fulcrum::PlacementSession::current;" body "${body}")
string(REPLACE "st.bytes  += bytes;" "st.bytes  += bytes;
        if (session && session->decoding()) session->record(il, placement, n_hit, cpu.size(), fills.size(), bytes);" suffix "${suffix}")
set(integration [=[
        const auto * profile = session && session->decoding() ? &session->profile() : nullptr;
        if (profile && (!has_cpu || n_tokens != 1)) throw std::runtime_error("missing single-token CPU expert path");
        const size_t expert_bytes = g.host_bytes / g.layers.size() / g.ref[0]->ne[2];
        const auto placement = g.lru.plan(il, ids, expert_bytes, profile, n_zero, fills, cpu);
        const size_t n_hit = placement.hits;
]=])
set(adapter [=[
#include "placement_session.hpp"
namespace {
using moe_cache_lru = fulcrum::SlotCache;
]=])
set(generated "${CMAKE_CURRENT_BINARY_DIR}/scheduled-cache.cpp")
file(CONFIGURE OUTPUT "${generated}" CONTENT "${prefix}${adapter}${body}${integration}${suffix}" @ONLY)
file(GLOB core "${llama_src}/*.cpp")
file(GLOB models "${llama_src}/models/*.cpp")
list(REMOVE_ITEM core "${cache_source}")
add_library(fulcrum_llama STATIC ${core} ${models} "${generated}")
set_source_files_properties(${core} "${generated}" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
set_target_properties(fulcrum_llama PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 16 POSITION_INDEPENDENT_CODE ON)
target_include_directories(fulcrum_llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}"
    "${llama_src}" "${LLAMA_INCLUDE_DIR}" "${GGML_INCLUDE_DIR}")
find_package(Threads REQUIRED)
target_link_libraries(fulcrum_llama PUBLIC ${ggml_libs} Threads::Threads PRIVATE fulcrum::engine)
set(LLAMA_LIBRARY fulcrum_llama)

add_executable(fulcrum-calibrate calibrate.cpp expert_compute.cpp)
target_link_libraries(fulcrum-calibrate PRIVATE fulcrum::engine ${ggml_libs})
target_include_directories(fulcrum-calibrate SYSTEM PRIVATE "${GGML_INCLUDE_DIR}")
