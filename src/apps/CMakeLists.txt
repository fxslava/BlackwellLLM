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
