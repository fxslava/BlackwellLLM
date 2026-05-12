#pragma once
#include <string>
#include <vector>
#include "gtest_prod.h"
#include "safetensors.h"
#include "memory_pool.h"

class BlackwellEngine {
public:
    BlackwellEngine(const std::string& index_path, size_t max_seq_len = 2048);
    ~BlackwellEngine();

    // Главный публичный интерфейс инференса
    int forward(int token_id, int pos);

private:
    // 🎯 Даем эксклюзивный доступ нашему интеграционному тесту к private секции
    FRIEND_TEST(EngineVerificationTest, LayerByLayerComparison);

    // --- Гранулярные шаги конвейера ---
    void step_embedding(int token_id);
    
    // Блок Attention
    void step_attention_norm(int layer_idx);
    void step_attention_qkv_projections(int layer_idx);
    void step_attention_math(int layer_idx, int pos);
    void step_attention_out(int layer_idx);

    // Блок MLP
    void step_mlp_norm(int layer_idx);
    void step_mlp_projections(int layer_idx);
    void step_mlp_out(int layer_idx);

    // Финальные операции
    void step_final_ops();

    // --- Управление ресурсами и памятью ---
    SafetensorsLoader loader;
    VRAMArena arena;

    // Главные рабочие буферы остаточного потока (проецируются из VRAMArena)
    float* d_X_accum; // Накопитель (Residual stream)
    float* d_X_norm;  // Буфер для нормализованных данных

    // Вспомогательные VRAM-буферы для промежуточных тензоров
    float *d_Q, *d_K, *d_V, *d_Attn_out;
    float *d_Gate, *d_Up, *d_Swiglu_out;
    float *d_logits;
    int* d_next_token;

    // 🎯 Глобальный буфер для динамического Per-Token скейла (Индекс 0: scale, Индекс 1: inv_scale)
    float* d_token_scale;

    // --- Константы архитектуры Llama 3 8B ---
    const size_t num_layers = 32;
    const size_t hidden_dim = 4096;
    const size_t intermediate_dim = 14336;
    const size_t vocab_size = 128256;
};