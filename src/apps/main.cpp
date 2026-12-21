// Interactive applications use the C++ session API. The existing --serve
// protocol stays on the narrow COM boundary used by dense evaluation clients.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <io.h>
#include <windows.h>

#include "blackwell/iblackwell_engine.h"
#include "blackwell/inference_session.h"

namespace {

struct Options {
    blackwell::ChatOptions chat;
    bool serve = false;
    bool inspect = false;
    bool trace_tokens = false;
    bool prefill_loop = false;
};

struct ServeOptions {
    std::string system_prompt;
    uint32_t max_context;
    bool paged_kv;
    bool prefill_loop;
};

void print_usage(const char* exe) {
    std::cout << "Usage: " << exe << " [--model <dir> | <dir>] [options]\n"
        "  -m, --model <dir>      chat default: " << blackwell::ChatOptions{}.model_dir << "\n"
        "  --chat                 interactive text chat (default)\n"
        "  --inspect              validate settings and print the plan without loading weights\n"
        "  --system <text>        custom system prompt\n"
        "  --ctx N                total context positions, including generated tokens\n"
        "  --max-new-tokens N     per-turn generation budget\n"
        "  --temperature F  --top-p F  --top-k N  --seed N\n"
        "  --autotune auto|manual  --preference balanced|performance|quality\n"
        "  --trace-tokens         show visible token IDs and Qwen4 callback latencies\n"
        "\nLocal Qwen4 chat (requires a draft-enabled build)\n"
        "  --reasoning-effort off|low|high|xhigh\n"
        "  --attention-backend auto|reference|simt|tensor-core  (tensor-core is experimental)\n"
        "  --attention reference|tensor   Wave 5 aliases, auto keeps reference math\n"
        "  --kv-slots N --kv-transfer sync|async --residency fixed|dynamic --reserve-mib N\n"
        "  --execution first|gpu|dynamic  --schedule first|gpu|dynamic (override)\n"
        "  --teams N  --threads N  --slots N  --protection 0|1|2  --chunk N\n"
        "  --batched-prefill   experimental GPU, paged BF16 arithmetic, --chunk 2..8\n"
        "  --prefill-mode auto|serial|small|wide  --prefill-width N (1..1024)\n"
        "  --early-demand  --reclaim-banks  --reuse-status  --group-decode  --query-demand (GPU experts)\n"
        "  --mapped-status\n"
        "  --early-shared\n"
        "  --graph-decode\n"
        "  --fusion MASK         native graphs 31 only (1 HC, 2 GDN, 4 shared, 8 routed, 16 QSA, 32 greedy, 64 shared tail, 128 resident KV, 256 early shared, 512 GPU hits, 1024 device directory, 2048 hit bonus, 4096 FIFO join)\n"
        "  --native-graphs MASK  mapped11 bits 1 HC/GDN, 2 router/shared, 4 experts, 8 attention, 16 mapped route (needs 2)\n"
        "  --split-decode  --skip-merge-clear\n"
        "  --async-route  --defer-status\n"
        "  --expert-storage staged|pinned  --pinned-mib N (includes all session pools)\n"
        "  --expert-residency auto|exclusive|replicated  --expert-transfer auto|demand|late|eager\n"
        "  --prefill-stats     report actual width, latency and expert bytes per turn\n"
        "  --ple hybrid|ram|ssd  --kv gpu|ram|gpu_int8|ram_int8|legacy\n"
        "  --arithmetic bf16|ordered  --ram-mib N  --vram-mib N  --pinned-mib N\n"
        "\nDense models\n"
        "  --gpu-layers N  --kv-mode continuous|paged\n"
        "  --split-k N  --gemm-threshold N  (chat only)\n"
        "  --serve [--prefill fast|loop]  legacy batch protocol\n"
        "\nChat commands: /continue (Qwen4), /reset, /cancel-after N (next turn), exit, quit.\n"
        "Press Ctrl+C or Ctrl+Break during generation to cancel the turn.\n"
        "  -h, --help             show this help\n";
}

[[noreturn]] void bad_usage(const std::string& msg) {
    throw std::invalid_argument(msg + "\n       (run with --help for usage)");
}

template<class T>
T number(std::string_view text, std::string_view flag, bool allow_zero = false) {
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || text.starts_with('-') ||
        (!allow_zero && value == T{}) || !std::isfinite(static_cast<double>(value)))
        bad_usage(std::string(flag) + " expects a valid " + (allow_zero ? "nonnegative" : "positive") +
                  (std::numeric_limits<T>::is_integer ? " integer" : " number"));
    return value;
}

template<class T>
T choice(std::string_view name, std::string_view value,
         std::initializer_list<std::pair<std::string_view,T>> choices) {
    std::string allowed;
    for (const auto& [label, result] : choices) {
        if (value == label) return result;
        if (!allowed.empty()) allowed += '|';
        allowed += label;
    }
    bad_usage(std::string(name) + " expects " + allowed);
}

bool parse_args(int argc, char** argv, Options& opt) {
    using namespace blackwell;
    using KV = BlackwellEngine::KVCacheMode;
    auto& chat = opt.chat;
    auto& q = chat.q4;
    q.fit_generation = true;
    bool model_set = false, explicit_chat = false, prefill_set = false;
    std::string chat_only;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!arg.starts_with('-')) {
            if (arg.empty() || model_set) bad_usage("unexpected argument \"" + std::string(arg) + "\"");
            chat.model_dir = arg;
            model_set = true;
            continue;
        }
        const auto eq = arg.find('=');
        const auto name = arg.substr(0, eq);
        if (name == "-h" || name == "--help" || name == "--chat" || name == "--serve" ||
            name == "--inspect" || name == "--trace-tokens") {
            if (eq != arg.npos) bad_usage(std::string(name) + " takes no value");
            if (name == "--serve") opt.serve = true;
            else if (name == "--chat") explicit_chat = true;
            else if (name == "--inspect") opt.inspect = true;
            else if (name == "--trace-tokens") opt.trace_tokens = true;
            else { print_usage(argv[0]); return false; }
            continue;
        }
        auto value = [&]() -> std::string_view {
            if (eq != arg.npos && eq + 1 < arg.size()) return arg.substr(eq + 1);
            if (eq == arg.npos && i + 1 < argc && argv[i + 1][0] != '\0' &&
                !std::string_view(argv[i + 1]).starts_with("--")) return argv[++i];
            bad_usage(std::string(name) + " requires a value");
        };
        auto count = [&]() { return number<uint32_t>(value(), name); };
        if (name == "-m" || name == "--model") {
            if (model_set) bad_usage("specify only one model directory");
            chat.model_dir = value();
            model_set = true;
        } else if (name == "--system") chat.system_prompt = std::string(value());
        else if (name == "--ctx") chat.request.max_context_length = number<int>(value(), name);
        else if (name == "--gpu-layers") chat.overrides.num_gpu_layers = number<int>(value(), name);
        else if (name == "--kv-mode")
            chat.overrides.kv_mode = choice<KV>(name, value(), {{"paged",KV::Paged},{"continuous",KV::Continuous}});
        else if (name == "--prefill") {
            prefill_set = true;
            opt.prefill_loop = choice<bool>(name, value(), {{"loop",true},{"fast",false}});
        } else {
            chat_only = name;
            if (name == "--max-new-tokens") chat.max_new_tokens = count();
            else if (name == "--reasoning-effort") q.reasoning_effort = value();
            else if (name == "--kv-slots") q.kv_slots = count();
            else if (name == "--reserve-mib") q.reserve_mib = count();
            else if (name == "--kv-transfer") q.kv_async = choice<bool>(name,value(),{{"sync",false},{"async",true}});
            else if (name == "--residency") q.dynamic_budget = choice<bool>(name,value(),{{"fixed",false},{"dynamic",true}});
            else if (name == "--attention" || name == "--attention-backend") {
                using A = AttentionBackend;
                q.attention_backend = choice<A>(name,value(),{{"auto",A::automatic},
                    {"reference",A::reference},{"simt",A::simt},
                    {"tensor-core",A::tensor_core},{"tensor",A::tensor_core}});
            }
            else if (name == "--temperature") chat.request.temperature = number<float>(value(),name,true);
            else if (name == "--top-p") chat.request.top_p = number<float>(value(), name);
            else if (name == "--top-k") chat.top_k = count();
            else if (name == "--seed") chat.seed = number<uint32_t>(value(),name,true);
            else if (name == "--teams") q.teams = count();
            else if (name == "--threads") q.threads = count();
            else if (name == "--slots") q.slots = count();
            else if (name == "--batched-prefill") {
                if (eq != arg.npos) bad_usage("--batched-prefill takes no value");
                q.batched_prefill = true;
            }
            else if (name == "--prefill-mode")
                q.prefill_mode = choice<PrefillMode>(name, value(), {{"auto",PrefillMode::automatic},
                    {"serial",PrefillMode::serial},{"small",PrefillMode::small_batch},{"wide",PrefillMode::wide}});
            else if (name == "--prefill-width") q.prefill_width = count();
            else if (name == "--expert-residency")
                q.residency = choice<ExpertResidency>(name, value(), {{"auto",ExpertResidency::automatic},
                    {"exclusive",ExpertResidency::exclusive},{"replicated",ExpertResidency::replicated}});
            else if (name == "--async-route") {
                if (eq != arg.npos) bad_usage("--async-route takes no value");
                q.async_route = true;
            }
            else if (name == "--defer-status") {
                if (eq != arg.npos) bad_usage("--defer-status takes no value");
                q.defer_status = true;
            }
            else if (name == "--split-decode") {
                if (eq != arg.npos) bad_usage("--split-decode takes no value");
                q.split_decode = true;
            }
            else if (name == "--skip-merge-clear") {
                if (eq != arg.npos) bad_usage("--skip-merge-clear takes no value");
                q.skip_merge_clear = true;
            }
            else if (name == "--fusion") {
                auto mask = count();
                if (!mask || mask > 8191) bad_usage("--fusion expects 1..8191");
                q.fusion = static_cast<unsigned>(mask);
            }
            else if (name == "--native-graphs") {
                auto mask = count();
                if (!mask || mask > 31) bad_usage("--native-graphs expects 1..31");
                q.native_graphs = static_cast<unsigned>(mask);
            }
            else if (name == "--graph-decode") {
                if (eq != arg.npos) bad_usage("--graph-decode takes no value");
                q.graph_decode = true;
            }
            else if (name == "--early-shared") {
                if (eq != arg.npos) bad_usage("--early-shared takes no value");
                q.early_shared = true;
            }
            else if (name == "--mapped-status") {
                if (eq != arg.npos) bad_usage("--mapped-status takes no value");
                q.mapped_status = true;
            }
            else if (name == "--group-decode" || name == "--query-demand") {
                if (eq != arg.npos) bad_usage("Grouped decode switches take no value");
                if (name == "--group-decode") q.group_decode = true;
                else q.query_demand = true;
            }
            else if (name == "--early-demand" || name == "--reclaim-banks" || name == "--reuse-status") {
                if (eq != arg.npos) bad_usage("Expert scheduling switches take no value");
                if (name == "--early-demand") q.early_demand = true;
                else if (name == "--reclaim-banks") q.reclaim_banks = true;
                else q.precleared = true;
            }
            else if (name == "--expert-storage")
                q.pinned_experts = choice<bool>(name,value(),{{"staged",false},{"pinned",true}});
            else if (name == "--expert-transfer")
                q.transfer = choice<ExpertTransfer>(name, value(), {{"auto",ExpertTransfer::automatic},
                    {"demand",ExpertTransfer::demand},{"late",ExpertTransfer::late},{"eager",ExpertTransfer::eager}});
            else if (name == "--prefill-stats") {
                if (eq != arg.npos) bad_usage("--prefill-stats takes no value");
                q.diagnostics = true;
            }
            else if (name == "--chunk") q.chunk = count();
            else if (name == "--protection") q.protection = number<unsigned>(value(),name,true);
            else if (name == "--gemm-threshold") chat.overrides.batched_gemm_threshold = number<int>(value(),name);
            else if (name == "--split-k") chat.overrides.attention_split_k_max = number<int>(value(),name,true);
            else if (name == "--ram-mib") chat.ram_bytes = size_t(count()) << 20;
            else if (name == "--vram-mib") chat.vram_bytes = size_t(count()) << 20;
            else if (name == "--pinned-mib") chat.pinned_bytes = size_t(count()) << 20;
            else if (name == "--execution" || name == "--schedule") {
                const auto mode = choice<Execution>(name, value(), {{"first",Execution::cpu_first},
                    {"gpu",Execution::gpu},{"dynamic",Execution::dynamic}});
                if (name == "--execution") chat.execution = mode;
                else q.schedule = mode;
            } else if (name == "--preference")
                chat.preference = choice<Preference>(name, value(), {{"balanced",Preference::balanced},
                    {"performance",Preference::performance},{"quality",Preference::quality}});
            else if (name == "--autotune")
                chat.autotune = choice<bool>(name, value(), {{"auto",true},{"manual",false}});
            else if (name == "--ple")
                q.ple = choice<PleStorage>(name, value(), {{"hybrid",PleStorage::hybrid},
                    {"ram",PleStorage::ram},{"ssd",PleStorage::ssd}});
            else if (name == "--kv")
                q.kv = choice<KvStorage>(name, value(), {{"gpu",KvStorage::gpu},{"ram",KvStorage::ram},
                    {"gpu_int8",KvStorage::gpu_int8},{"ram_int8",KvStorage::ram_int8},{"legacy",KvStorage::legacy}});
            else if (name == "--arithmetic")
                q.arithmetic = choice<ArithmeticMode>(name, value(), {{"bf16",ArithmeticMode::bf16},
                    {"ordered",ArithmeticMode::ordered}});
            else bad_usage("unknown option \"" + std::string(name) + "\"");
        }
    }
    if (opt.serve && (explicit_chat || opt.inspect || opt.trace_tokens || !chat_only.empty()))
        bad_usage("--serve cannot be combined with chat-only options " + chat_only);
    if (!opt.serve && prefill_set) bad_usage("--prefill requires --serve. Use --chunk for Qwen4 chat.");
    if (opt.serve && !model_set) chat.model_dir = "F:/AI/llama-3.1-8B-Instruct-AWQ-INT4";
    return true;
}

void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s failed (hr=0x%08lX)", what,
                      static_cast<unsigned long>(hr));
        throw std::runtime_error(buf);
    }
}

// Single-owner boundary handles: Release() on scope exit.
struct ComRelease {
    template <typename T>
    void operator()(T* p) const {
        if (p) p->Release();
    }
};
template <typename T>
using com_ptr = std::unique_ptr<T, ComRelease>;

// Two-call protocol wrapper: size query, then fill.
template <typename Call>
std::vector<int32_t> query_ids(Call&& call, const char* what) {
    uint32_t count = 0;
    check(call(nullptr, 0u, &count), what);
    std::vector<int32_t> ids(count);
    if (count) check(call(ids.data(), count, &count), what);
    return ids;
}

// Reads one user turn as UTF-8. Returns false at end of input, which is the
// loop's exit condition.
//
// The two branches are not interchangeable. ReadConsoleW is what makes typed
// non-ASCII work (it hands back UTF-16 regardless of the console code page),
// but it FAILS on a redirected handle -- so `echo hi | blackwell_llm.exe` used
// to read nothing, and, since an empty line just continues, spin forever
// printing the prompt. When stdin is a pipe or a file, read it as bytes.
bool read_user_line(std::string& out) {
    out.clear();
    const HANDLE hStdin = GetStdHandle(STD_INPUT_HANDLE);

    DWORD console_mode = 0;
    if (GetConsoleMode(hStdin, &console_mode) == 0) {
        // Redirected: plain byte-oriented stdin, already UTF-8 by convention.
        std::string line;
        if (!std::getline(std::cin, line)) return false;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        // PowerShell (and several editors) prefix redirected UTF-8 with a BOM.
        // Left in place it becomes a stray U+FEFF token at the head of the very
        // first user turn.
        if (line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
        out = std::move(line);
        std::cout << out << "\n";   // echo it, so a piped transcript reads correctly
        return true;
    }

    // A long console line can span multiple reads. Convert once so that
    // splitting a surrogate pair at a read boundary cannot corrupt input.
    std::wstring line;
    for (;;) {
        wchar_t chunk[4096];
        DWORD n = 0;
        if (!ReadConsoleW(hStdin, chunk, 4096, &n, nullptr) || !n) return false;
        line.append(chunk, n);
        if (line.back() == L'\n' || line.back() == L'\r') break;
    }
    while (!line.empty() && (line.back() == L'\n' || line.back() == L'\r')) line.pop_back();
    if (line.empty()) return true;
    if (line.size() > static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::length_error("Console input too long");
    const auto convert = [&](char* dst, int size) {
        return WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, line.data(),
            static_cast<int>(line.size()), dst, size, nullptr, nullptr);
    };
    const int size = convert(nullptr, 0);
    if (!size) throw std::runtime_error("Invalid console text");
    out.resize(static_cast<size_t>(size));
    if (convert(out.data(), size) != size) throw std::runtime_error("Console UTF-8 conversion failed");
    return true;
}

std::string decode_token(IBlackwellTokenizer* tok, int32_t token_id) {
    char buf[512];
    uint32_t len = 0;
    HRESULT hr = tok->DecodeToken(token_id, FALSE, buf, sizeof(buf), &len);
    if (hr == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)) {
        std::string big(len, '\0');
        hr = tok->DecodeToken(token_id, FALSE, big.data(), len, &len);
        check(hr, "DecodeToken");
        return big;
    }
    check(hr, "DecodeToken");
    return std::string(buf, len);
}

// ---- batch ("serve") mode ---------------------------------------------------
//
// A persistent, non-interactive request/response loop. It exists because an
// evaluation harness sends multi-line prompts with independent generation
// budgets. A line-oriented chat would split a document into separate turns.
//
// Framing is length-prefixed and never delimiter-scanned, because the engine DLL
// writes its own progress lines ("[VRAM Arena] ...") to this same stdout: the
// harness must be free to skip any line it does not recognise. Request:
//
//     GEN <byte_len> <max_new> <max_input_tokens> <temp> <top_p> <chat>\n
//     <byte_len bytes of UTF-8 prompt>
//
// Response -- the generated text is escaped onto ONE line, so an interleaved DLL
// log line can never be mistaken for part of the payload:
//
//     <<<RESULT prompt_tokens=N gen_tokens=N prefill_ms=F decode_ms=F stop=S trunc=B>>>
//     TEXT <escaped>
//     <<<END>>>
//
// A per-request failure reports <<<ERROR ...>>> and the loop continues: one
// sample that faults must not cost the harness the 7.2 GiB reload. "QUIT" or EOF
// ends the loop.

struct ServeRequest {
    size_t   byte_len         = 0;
    uint32_t max_new          = 64;
    uint32_t max_input_tokens = 0;      // 0 => clamp to the context budget only
    float    temperature      = 0.0f;   // 0 => greedy argmax (sample_top_p's fast path)
    float    top_p            = 1.0f;
    bool     chat             = true;   // false => raw completion, no chat template
};

std::string escape_line(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 16);
    for (const char c : text) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

// LongBench's own truncation rule: when a prompt exceeds the budget, keep its
// head and its tail and drop the middle -- the instruction block at the front
// and the question at the back are precisely what must survive. Returns true
// when it cut anything.
bool middle_truncate(std::vector<int32_t>& ids, size_t budget) {
    if (budget == 0 || ids.size() <= budget) return false;
    const size_t head = budget / 2;
    const size_t tail = budget - head;
    std::vector<int32_t> kept;
    kept.reserve(budget);
    kept.insert(kept.end(), ids.begin(), ids.begin() + static_cast<ptrdiff_t>(head));
    kept.insert(kept.end(), ids.end() - static_cast<ptrdiff_t>(tail), ids.end());
    ids.swap(kept);
    return true;
}

std::string decode_ids(IBlackwellTokenizer* tok, const std::vector<int32_t>& ids) {
    std::string text;
    for (const int32_t id : ids) text += decode_token(tok, id);
    return text;
}

// Turns one request's prompt text into the exact token sequence to prefill.
//
// Truncation happens on the DOCUMENT, before the chat template is applied, which
// is what the official script does -- so the template's framing tokens and the
// assistant cue always survive. Because the tokenizer wraps text and not ids, a
// truncated document is decoded back to text before wrapping (the same
// round-trip the official script performs); the caller's `hard_cap` retry then
// catches the case where the template's own overhead pushes the total back over
// the budget.
std::vector<int32_t> build_prompt_ids(IBlackwellTokenizer* tok, const ServeOptions& opt,
                                      const std::string& prompt, bool chat,
                                      size_t doc_budget, bool& truncated) {
    std::vector<int32_t> doc = query_ids(
        [&](int32_t* ids, uint32_t cap, uint32_t* n) {
            return tok->Encode(prompt.c_str(), FALSE, ids, cap, n);
        },
        "Encode");

    truncated = middle_truncate(doc, doc_budget);
    const std::string text = truncated ? decode_ids(tok, doc) : prompt;

    if (!chat) {
        return query_ids(
            [&](int32_t* ids, uint32_t cap, uint32_t* n) {
                return tok->Encode(text.c_str(), TRUE, ids, cap, n);
            },
            "Encode");
    }

    std::vector<int32_t> out = query_ids(
        [&](int32_t* ids, uint32_t cap, uint32_t* n) {
            return tok->EncodeChatPrelude(opt.system_prompt.c_str(), ids, cap, n);
        },
        "EncodeChatPrelude");
    const std::vector<int32_t> turn = query_ids(
        [&](int32_t* ids, uint32_t cap, uint32_t* n) {
            return tok->EncodeChatMessage("user", text.c_str(), ids, cap, n);
        },
        "EncodeChatMessage");
    const std::vector<int32_t> cue = query_ids(
        [&](int32_t* ids, uint32_t cap, uint32_t* n) {
            return tok->EncodeGenerationPrompt(ids, cap, n);
        },
        "EncodeGenerationPrompt");
    out.insert(out.end(), turn.begin(), turn.end());
    out.insert(out.end(), cue.begin(), cue.end());
    return out;
}

void run_one_request(IBlackwellEngine* engine, IBlackwellTokenizer* tok, const ServeOptions& opt,
                     const ServeRequest& req, const std::string& prompt) {
    using clock = std::chrono::steady_clock;
    const auto elapsed_ms = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // Room for the answer plus a small margin for the template's framing tokens.
    const size_t reserved = static_cast<size_t>(req.max_new) + 8u;
    const size_t hard_cap = opt.max_context > reserved
                                ? static_cast<size_t>(opt.max_context) - reserved : 1u;
    size_t doc_budget = (req.max_input_tokens == 0 || req.max_input_tokens > hard_cap)
                            ? hard_cap : static_cast<size_t>(req.max_input_tokens);

    std::vector<int32_t> ids;
    bool truncated = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        ids = build_prompt_ids(tok, opt, prompt, req.chat, doc_budget, truncated);
        if (ids.size() <= hard_cap) break;
        const size_t excess = ids.size() - hard_cap;
        doc_budget = doc_budget > excess ? doc_budget - excess : doc_budget / 2;
        truncated = true;
    }
    // Last resort: the template alone overflows the context. Cut the ids -- a
    // mangled prompt still beats writing past the end of the KV cache.
    if (ids.size() > hard_cap) {
        middle_truncate(ids, hard_cap);
        truncated = true;
    }

    // Each request is independent: prefill restarts at position 0 (the Continuous
    // KV cache is only ever read over [0, pos], so the previous request's tail is
    // overwritten, never attended to) and any recurrent state is zeroed.
    check(engine->ResetState(0), "ResetState");

    const auto t_prefill_begin = clock::now();
    int32_t next_token = -1;
    int32_t pos = 0;
    if (opt.prefill_loop) {
        // Reference sweep: one Forward() per prompt token, each paying the lm_head
        // for logits that are then thrown away.
        for (const int32_t id : ids) {
            check(engine->Forward(id, pos, 0.0f, 1.0f, 0, &next_token), "Forward");
            ++pos;
        }
    } else {
        check(engine->PrefillTokens(ids.data(), static_cast<uint32_t>(ids.size()), 0,
                                    0.0f, 1.0f, 0, &next_token),
              "PrefillTokens");
        pos = static_cast<int32_t>(ids.size());
    }
    const auto t_decode_begin = clock::now();

    std::string text;
    uint32_t gen_tokens = 0;
    const char* stop = "limit";          // reached max_new
    while (gen_tokens < req.max_new) {
        BOOL is_stop = FALSE;
        check(tok->IsStop(next_token, &is_stop), "IsStop");
        if (is_stop) { stop = "eos"; break; }
        if (pos >= static_cast<int32_t>(opt.max_context)) { stop = "ctx"; break; }

        text += decode_token(tok, next_token);
        ++gen_tokens;
        check(engine->Forward(next_token, pos, req.temperature, req.top_p, 0, &next_token),
              "Forward");
        ++pos;
    }
    const auto t_end = clock::now();

    std::printf("<<<RESULT prompt_tokens=%zu gen_tokens=%u prefill_ms=%.1f decode_ms=%.1f "
                "stop=%s trunc=%d prefill=%s>>>\n",
                ids.size(), gen_tokens, elapsed_ms(t_prefill_begin, t_decode_begin),
                elapsed_ms(t_decode_begin, t_end), stop, truncated ? 1 : 0,
                opt.prefill_loop ? "loop" : "fast");
    std::printf("TEXT %s\n<<<END>>>\n", escape_line(text).c_str());
    std::fflush(stdout);
}

int run_serve(IBlackwellEngine* engine, IBlackwellTokenizer* tok, const ServeOptions& opt) {
    // Byte-exact framing needs binary stdin: in text mode the CRT would eat the
    // \r of any CRLF and every byte_len would come up short.
    _setmode(_fileno(stdin), _O_BINARY);

    std::printf("<<<READY ctx=%u kv=%s prefill=%s>>>\n", opt.max_context,
                opt.paged_kv ? "paged" : "continuous",
                opt.prefill_loop ? "loop" : "fast");
    std::fflush(stdout);

    std::string header;
    while (std::getline(std::cin, header)) {
        if (!header.empty() && header.back() == '\r') header.pop_back();
        if (header.empty()) continue;

        std::istringstream in(header);
        std::string verb;
        in >> verb;
        if (verb == "QUIT") break;
        if (verb != "GEN") {
            std::printf("<<<ERROR what=unknown verb %s>>>\n<<<END>>>\n", verb.c_str());
            std::fflush(stdout);
            continue;
        }

        ServeRequest req;
        int chat_flag = 1;
        in >> req.byte_len >> req.max_new >> req.max_input_tokens >> req.temperature
           >> req.top_p >> chat_flag;
        if (!in) {
            std::printf("<<<ERROR what=malformed GEN header>>>\n<<<END>>>\n");
            std::fflush(stdout);
            continue;
        }
        req.chat = (chat_flag != 0);

        std::string prompt(req.byte_len, '\0');
        if (req.byte_len != 0) {
            std::cin.read(prompt.data(), static_cast<std::streamsize>(req.byte_len));
            if (std::cin.gcount() != static_cast<std::streamsize>(req.byte_len)) break;  // EOF
        }

        try {
            run_one_request(engine, tok, opt, req, prompt);
        } catch (const std::exception& e) {
            // Per-request isolation: report and keep the loaded weights alive.
            std::printf("<<<ERROR what=%s>>>\n<<<END>>>\n", escape_line(e.what()).c_str());
            std::fflush(stdout);
        }
    }
    return 0;
}

// Windows runs the console callback on another thread. It may request
// cancellation, but only the owner thread can access the session.
std::atomic<std::shared_ptr<std::stop_source>> current_request;

BOOL WINAPI cancel_request(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
    auto stop = current_request.load();
    if (!stop) return FALSE;
    stop->request_stop();
    return TRUE;
}

struct RequestScope {
    std::shared_ptr<std::stop_source> stop = std::make_shared<std::stop_source>();
    RequestScope() { current_request.store(stop); }
    ~RequestScope() { current_request.store(nullptr); }
};

// Hold an incomplete UTF-8 suffix across token boundaries. Flush any
// remaining bytes when the turn ends, even at a length stop.
class ResponseWriter {
    std::string pending;
public:
    void write(std::string_view bytes) {
        pending.append(bytes);
        size_t end = pending.size();
        if (end) {
            size_t lead = end - 1;
            while (lead && (pending[lead] & 0xc0) == 0x80) --lead;
            const auto c = static_cast<unsigned char>(pending[lead]);
            const size_t width = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
            if (end - lead < width) end = lead;
        }
        if (end) {
            std::cout << std::string_view(pending).substr(0, end) << std::flush;
            pending.erase(0, end);
        }
    }
    void finish() { std::cout << pending << '\n'; }
};

void generate_turn(blackwell::InferenceSession& session, const std::string& user,
                   bool trace, size_t cancel_after) {
    std::cout << "Assistant > " << std::flush;
    ResponseWriter writer;
    std::vector<uint32_t> ids;
    size_t visible = 0;
    using Clock = std::chrono::steady_clock;
    const bool diagnostics = session.effective().q4 && session.effective().q4->diagnostics;
    const bool latency = trace && session.effective().q4;
    Clock::time_point previous{}, started{};
    double first_ms = 0;
    std::ofstream progress;
    if (diagnostics && trace) {
        if (const char* path=std::getenv("BW_Q4_PROGRESS"); path && *path) {
            progress.open(path,std::ios::app);
            if (!progress) throw std::runtime_error("Cannot append BW_Q4_PROGRESS");
            progress << "visible,token,elapsed_ms,interval_ms\n";
        }
    }
    std::vector<double> intervals;
    if (latency) intervals.reserve((std::min)(session.effective().max_new_tokens,
                                            session.effective().max_context_length));
    RequestScope request;
    const blackwell::TokenStream stream = [&](uint32_t token, std::string_view bytes) {
        if (diagnostics || latency) {
            auto now=Clock::now();
            if (visible) intervals.push_back(std::chrono::duration<double,std::milli>(now-previous).count());
            else first_ms = std::chrono::duration<double,std::milli>(now-started).count();
            if (progress.is_open()) {
                progress << visible+1 << ',' << token << ','
                         << std::chrono::duration<double,std::milli>(now-started).count() << ','
                         << (visible ? intervals.back() : 0.) << '\n';
                if ((visible+1)%64==0) progress.flush();
            }
            previous=now;
        }
        writer.write(bytes);
        if (trace) ids.push_back(token);
        if (++visible == cancel_after) request.stop->request_stop();
    };
    const auto stop = request.stop->get_token();
    // Include prompt formatting and tokenization. Stop at callback entry,
    // before writing the first token. Hidden EOS never enters the sample.
    started = Clock::now();
    auto result = user == "/continue" ? session.continue_generation(stream, stop)
                                      : session.generate(user, stream, stop);
    writer.finish();
    if (result.cancelled) {
        std::cout << "[cancelled] position=" << session.position() << '\n';
        return;
    }
    if (trace) {
        std::cout << "[tokens]";
        for (auto id : ids) std::cout << ' ' << id;
        std::cout << '\n';
    }
    auto sorted = intervals;
    std::sort(sorted.begin(),sorted.end());
    auto quantile=[&](size_t pct) {
        return sorted.empty() ? 0. : sorted[(sorted.size()*pct+99)/100-1];
    };
    if (latency) {
        // Emit chronological intervals after commit. Zero denotes an
        // unavailable TTFT or percentile on an empty sample.
        std::printf("[latency] ttft_ms=%.6f p95_ms=%.6f intervals_ms=",first_ms,quantile(95));
        for (size_t i=0; i<intervals.size(); ++i)
            std::printf("%s%.6f", i ? "," : "", intervals[i]);
        std::printf("\n");
    }
    if (result.physical_width || diagnostics) {
        std::printf("[residency] itl_p50=%.3f itl_p95=%.3f kv_requests=%zu kv_hits=%zu kv_faults=%zu kv_ns=%zu "
            "kv_h2d=%zu kv_d2h=%zu kv_payload=%zu predicted=%zu useful=%zu tiled=%zu "
            "kv_device=%zu expert_device=%zu changes=%zu failures=%zu expert_wait_ns=%zu\n",
            quantile(50),quantile(95),result.kv_requests,result.kv_hits,result.kv_faults,result.kv_ns,
            result.kv_h2d,result.kv_d2h,result.kv_payload,result.predicted,result.useful,result.tiled,
            result.kv_device,result.expert_device,result.changes,result.failures,result.expert_wait_ns);
        std::printf("[delivery] direct=%zu staged=%zu\n",result.direct_bytes,result.staged_bytes);
        std::printf("[prefill] physical_width=%zu ttft_ms=%.3f first_decode_ms=%.3f "
                    "prefill_hits=%zu prefill_misses=%zu prefill_saved=%zu prefill_upload=%zu "
                    "prefill_download=%zu stream_bytes=%zu stream_useful_bytes=%zu stream_wait_ns=%zu "
                    "decode_hits=%zu decode_misses=%zu decode_upload=%zu decode_download=%zu\n",
                    result.physical_width, result.ttft_ms, result.first_decode_ms,
                    result.prefill_hits, result.prefill_misses, result.prefill_saved, result.prefill_upload,
                    result.prefill_download, result.stream_bytes, result.stream_useful_bytes, result.stream_wait_ns,
                    result.decode_hits, result.decode_misses, result.decode_upload, result.decode_download);
    }
    if (session.effective().q4 && !result.eos)
        std::cout << (session.position() == session.effective().max_context_length
            ? "[stop] context full. Use /reset to start over.\n"
            : "[stop] token limit. Use /continue to resume this reply.\n");
    const auto rate = [](size_t count, double ms) {
        return ms > 0.0 ? 1000.0 * static_cast<double>(count) / ms : 0.0;
    };
    std::printf("[stats] prompt_tokens=%zu generated_tokens=%zu eos=%d position=%zu "
                "prefill_ms=%.3f decode_ms=%.3f prefill_tps=%.2f decode_tps=%.2f\n",
                result.prompt_tokens, result.generated_tokens, static_cast<int>(result.eos),
                session.position(), result.prefill_ms, result.decode_ms,
                rate(result.prompt_tokens, result.prefill_ms),
                rate(result.generated_tokens, result.decode_ms));
}

int run_chat(const Options& opt) {
    if (opt.inspect) {
        std::cout << blackwell::describe(blackwell::resolve_chat(opt.chat)) << '\n';
        return 0;
    }
    std::cout << "[System] Model: " << opt.chat.model_dir << '\n' << std::flush;
    std::cout << "[System] Loading model...\n" << std::flush;
    blackwell::InferenceSession session(opt.chat);
    std::cout << blackwell::describe(session.effective()) << '\n'
              << "Interactive chat. Ctrl+C cancels a turn, /reset clears history, exit quits.\n";
    if (session.effective().q4)
        std::cout << "Use /continue after a token limit. The reply fits the remaining context.\n";
    if (!SetConsoleCtrlHandler(cancel_request, TRUE))
        throw std::runtime_error("Cannot register the console cancellation handler");
    struct Handler {
        ~Handler() { SetConsoleCtrlHandler(cancel_request, FALSE); }
    } handler;

    size_t cancel_after = 0;
    for (;;) {
        const auto capacity = session.effective().max_context_length;
        std::cout << "\n[context] used=" << session.position() << " capacity=" << capacity
                  << " remaining=" << capacity-session.position() << '\n';
        std::string line;
        std::cout << "User > " << std::flush;
        if (!read_user_line(line) || line == "exit" || line == "quit") break;
        if (line.empty()) continue;
        if (line == "/reset") {
            session.reset();
            cancel_after = 0;
            std::cout << "[reset] position=" << session.position() << '\n';
            continue;
        }
        try {
            if (line.starts_with("/cancel-after ")) {
                cancel_after = number<uint32_t>(std::string_view(line).substr(14), "/cancel-after");
                std::cout << "[System] Cancelling next turn after " << cancel_after << " visible tokens.\n";
                continue;
            }
            generate_turn(session, line, opt.trace_tokens, std::exchange(cancel_after, size_t{0}));
        } catch (const std::exception& e) {
            std::cerr << "\n[error] " << e.what() << '\n';
        }
    }
    return 0;
}

int serve_dense(const Options& options) {
    const auto& chat = options.chat;
    if (blackwell::inspect_model(chat.model_dir).qwen4)
        throw std::invalid_argument("Qwen4 is available only in experimental local chat, not --serve");
    const auto& overrides = chat.overrides;
    const ServeOptions opt{
        chat.system_prompt.value_or("You are a helpful, smart, and concise AI assistant."),
        chat.request.max_context_length ? static_cast<uint32_t>(chat.request.max_context_length) : 16384u,
        overrides.kv_mode == BlackwellEngine::KVCacheMode::Paged,
        options.prefill_loop
    };
    IBlackwellTokenizer* tok_raw = nullptr;
    check(CreateBlackwellTokenizer(chat.model_dir.c_str(), &tok_raw), "CreateBlackwellTokenizer");
    com_ptr<IBlackwellTokenizer> tokenizer(tok_raw);

    const std::string index_path = chat.model_dir + "/model.safetensors.index.json";
    BLACKWELL_ENGINE_DESC desc{};
    desc.index_path = index_path.c_str();
    desc.max_context_length = opt.max_context;
    desc.num_gpu_layers = static_cast<uint32_t>(overrides.num_gpu_layers.value_or(BLACKWELL_ALL_LAYERS_RESIDENT));
    desc.kv_mode = opt.paged_kv ? BLACKWELL_KV_MODE_PAGED : BLACKWELL_KV_MODE_CONTINUOUS;

    IBlackwellEngine* eng_raw = nullptr;
    check(CreateBlackwellEngine(&desc, &eng_raw), "CreateBlackwellEngine");
    com_ptr<IBlackwellEngine> engine(eng_raw);
    return run_serve(engine.get(), tokenizer.get(), opt);
}

} // namespace

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    Options opt;
    try {
        if (!parse_args(argc, argv, opt)) return 0;
    } catch (const std::exception& e) {
        std::cerr << "[usage] " << e.what() << '\n';
        return 2;
    }
    try {
        return opt.serve ? serve_dense(opt) : run_chat(opt);
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << '\n';
        return 1;
    }
}
