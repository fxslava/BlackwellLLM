# Явный список вместо file(GLOB): GLOB вычисляется только на этапе configure,
# поэтому новые ядра (bias.cu, bf16_linear_bias.cu) молча выпадали бы из сборки
# до ручного переконфигурирования.
set(SOURCES
    attention.cu
    awq_linear.cu
    batched_bf16_gemm.cu
    bf16_linear.cu
    bf16_linear_bias.cu
    bf16_linear_residual.cu
    bias.cu
    e8w5_linear.cu
    embedding.cu
    fp8_linear.cu
    full_attention.cu
    kv_evict.cu
    moe_router.cu
    moe_experts.cu
    paged_flash_attention.cu
    rmsnorm.cu
    rope.cu
    sampling.cu
    ssm_kernels.cu
    sym_int4_linear.cu
    swiglu.cu
    turboquant_attention.cu
    turboquant_cache.cu
    turboquant_project.cu
)

# Создаем статическую библиотеку с ядрами
add_library(blackwell_kernels STATIC ${SOURCES})

option(BLACKWELL_Q4_DRAFTS "Private synthetic Qwen4 operator experiments" OFF)
option(BLACKWELL_QSA_RESEARCH "Private connected QSA experiments" OFF)
if(BLACKWELL_QSA_RESEARCH)
    if(NOT BLACKWELL_Q4_DRAFTS)
        message(FATAL_ERROR "BLACKWELL_QSA_RESEARCH requires BLACKWELL_Q4_DRAFTS")
    endif()
    set_source_files_properties(q4_indexer.cu q4_paged_attention.cu PROPERTIES
        COMPILE_DEFINITIONS BLACKWELL_QSA_RESEARCH)
endif()
if(BLACKWELL_Q4_DRAFTS)
    # Standalone operator studies also include these CUDA files directly.
    # Compile the integrated entry points once in this target only.
    set_property(SOURCE q4_indexer.cu q4_paged_attention.cu APPEND PROPERTY
        COMPILE_DEFINITIONS BLACKWELL_Q4_WIDE_KERNELS)
    target_compile_definitions(blackwell_kernels PRIVATE BLACKWELL_Q4_DRAFTS)
    target_sources(blackwell_kernels PRIVATE q4_gemm.cu q4_mix.cu q4_ple.cu q4_indexer.cu q4_portable.cu
        kv_int8.cu q4_paged_attention.cu)
    # Override the target fast-math FTZ default for per-vector scale arithmetic.
    set_source_files_properties(kv_int8.cu PROPERTIES COMPILE_OPTIONS "--ftz=false")
endif()

# --- Настройки для библиотеки ядер (blackwell_kernels) ---

# --- Настройки для библиотеки ядер ---

# Флаги для конфигурации RELEASE
target_compile_options(blackwell_kernels PRIVATE 
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:
        --use_fast_math
        -Xptxas=-O3,-v
        # Пробрасываем стандартный препроцессор и отключаем излишние проверки CCCL
        -Xcompiler=/O2,/Ot,/Zc:preprocessor
        -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
    >
)

# Флаги для конфигурации DEBUG
target_compile_options(blackwell_kernels PRIVATE 
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:
        -g -G
        -Xcompiler=/Zi,/Od,/Zc:preprocessor
        -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
    >
)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set_target_properties(blackwell_kernels PROPERTIES CUDA_PTX_COMPILATION_FLAGS "-v")
endif()

# Ядра самодостаточны (включают только соседние .cuh) и НЕ экспортируют
# include-путей: потребители, читающие kernels/*.cuh, объявляют
# PRIVATE ${CMAKE_SOURCE_DIR}/src сами (см. skill cmake-hygiene).
