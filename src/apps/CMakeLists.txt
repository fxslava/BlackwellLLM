# Single engine instance. Interactive sessions use the C++ facade. The
# existing dense --serve protocol uses the same factory implementation as
# the DLL, linked locally without importing or exporting any entry points.
add_executable(blackwell_llm main.cpp ../core/engine_com.cpp)
target_compile_definitions(blackwell_llm PRIVATE BLACKWELL_CORE_LOCAL)
target_include_directories(blackwell_llm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(blackwell_llm PRIVATE blackwell_core_obj)
blackwell_copy_dstorage_dlls(blackwell_llm)

add_executable(blackwell_bench benchmark.cpp)
target_link_libraries(blackwell_bench PRIVATE blackwell_core)
blackwell_copy_runtime_dlls(blackwell_bench blackwell_core)
blackwell_copy_dstorage_dlls(blackwell_bench)

# Opt-in static CRT profiling for the single-turn Q4 CLI only.
option(BLACKWELL_Q4_ALLOC_PROFILE "Instrument MSVC Release CLI heap calls" OFF)
if(BLACKWELL_Q4_ALLOC_PROFILE)
    if(NOT MSVC OR NOT BLACKWELL_Q4_DRAFTS)
        message(FATAL_ERROR "Allocation probe requires MSVC and Q4 drafts")
    endif()
    target_sources(blackwell_llm PRIVATE q4_alloc_probe.cpp)
    foreach(t blackwell_core_obj blackwell_llm)
        target_compile_definitions(${t} PRIVATE BLACKWELL_Q4_ALLOC_PROFILE)
        target_compile_options(${t} PRIVATE /Zi)
    endforeach()
    target_link_options(blackwell_llm PRIVATE /DEBUG:FULL /OPT:REF /OPT:ICF)
    target_link_libraries(blackwell_llm PRIVATE dbghelp)
endif()
