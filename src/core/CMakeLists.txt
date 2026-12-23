# ==============================================================================
# ДВИЖОК: blackwell_core_obj (внутренний слой) + blackwell_core (SHARED DLL)
# ==============================================================================
# Двухуровневая поверхность (Object Library Pattern):
#   blackwell_core_obj -- OBJECT-библиотека со ВСЕМИ исходниками движка. Это
#       полнодоверенный white-box-слой: его линкуют юнит-тесты (включают
#       engine_impl.h) и in-tree инструменты (poc_overlay / agent_playground),
#       которым нужен C++-API координатора префилла и paging-заголовки --
#       поверхность, которую COM-интерфейс пока не покрывает.
#   blackwell_core     -- SHARED (DLL) с УЗКОЙ бинарной границей: единственный
#       собственный TU engine_com.cpp экспортирует C-фабрики
#       CreateBlackwellEngine/CreateBlackwellTokenizer (COM-стиль, HRESULT).
#       Никакого WINDOWS_EXPORT_ALL_SYMBOLS: смысл границы -- узость.
#       Внешние потребители (blackwell_bench) линкуют только импорт-библиотеку и
#       включают только blackwell/iblackwell_engine.h.

# blackwell_llm uses the in-process tier for chat and the local --serve adapter.

# Явный список источников (не GLOB) -- см. правило в src/kernels/CMakeLists.txt.
set(CORE_SOURCES
    engine.cpp
    engine_prefill_coordinator.cpp
    hybrid_snapshot_ring.cpp
    runtime_config.cpp
    inference_config.cpp
    inference_session.cpp
    ops_dispatcher.cpp
    safetensors.cpp
    memory_pool.cpp
    moe_storage.cpp
    moe_ffn.cpp
    moe_slice.cpp
    kv_cache/continuous_kv_manager.cpp
    kv_cache/paged_kv_manager.cpp
    tokenizer/unicode.cpp
    tokenizer/bpe_tokenizer.cpp
    tokenizer/tiktoken_tokenizer.cpp
    tokenizer/chat_template.cpp
    tokenizer/tokenizer_factory.cpp
    weight_loader.cpp
    config.cpp
)

# blackwell_dstorage существует только при USE_DIRECT_STORAGE=ON
# (см. cmake/DirectStorage.cmake); тот же гейт добавляет DS-загрузчик в сборку.
if(TARGET blackwell_dstorage)
    list(APPEND CORE_SOURCES direct_storage_loader.cpp)
endif()

add_library(blackwell_core_obj OBJECT ${CORE_SOURCES})
if(BLACKWELL_QSA_RESEARCH)
    target_compile_definitions(blackwell_core_obj PRIVATE BLACKWELL_QSA_RESEARCH)
endif()
if(BLACKWELL_Q4_DRAFTS)
    target_sources(blackwell_core_obj PRIVATE q4_cpu.cpp q4_gemv.cpp q4_team.cpp q4_hybrid_cpu.cpp q4_integer.cpp q4_chat.cpp q4_inference.cpp q4_weights.cpp)
    set_source_files_properties(moe_storage.cpp q4_chat.cpp q4_inference.cpp q4_weights.cpp inference_config.cpp inference_session.cpp PROPERTIES COMPILE_DEFINITIONS BLACKWELL_Q4_DRAFTS)
    # Windows SDK ICU for the checkpoint's Unicode pre-token pattern.
    target_link_libraries(blackwell_core_obj PUBLIC icu)
    set_source_files_properties(q4_cpu.cpp q4_gemv.cpp q4_team.cpp q4_hybrid_cpu.cpp q4_integer.cpp PROPERTIES
        COMPILE_DEFINITIONS BLACKWELL_Q4_DRAFTS COMPILE_OPTIONS "/fp:precise")
endif()

# kernels/dstorage -- PUBLIC: их объектники/импорт-библиотеки должны дойти до
# финальной линковки каждого потребителя OBJECT-библиотеки (тесты, тулзы, DLL).
# nlohmann_json -- PRIVATE: header-only, нужен только на компиляции наших TU.
target_link_libraries(blackwell_core_obj
    PUBLIC  blackwell_kernels
    PRIVATE nlohmann_json::nlohmann_json
)
if(TARGET blackwell_dstorage)
    target_link_libraries(blackwell_core_obj PUBLIC blackwell::dstorage)
endif()

target_include_directories(blackwell_core_obj
    PUBLIC  ${CMAKE_SOURCE_DIR}/include       # blackwell/*.h -- публичный API
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}       # engine_impl.h, kv_cache/, paging/, ssm/, tokenizer/
    PRIVATE ${CMAKE_SOURCE_DIR}/src           # common.h, kernels/*.cuh
)

# --- Бинарная граница ---------------------------------------------------------
add_library(blackwell_core SHARED engine_com.cpp)
target_link_libraries(blackwell_core PRIVATE blackwell_core_obj)
# BLACKWELL_CORE_EXPORTS переключает BLACKWELL_API на dllexport только здесь.
target_compile_definitions(blackwell_core PRIVATE BLACKWELL_CORE_EXPORTS)
target_include_directories(blackwell_core
    PUBLIC  ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_SOURCE_DIR}/src       # common.h: blackwell::cuda_error на границе
)
