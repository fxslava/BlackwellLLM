// Compile as C++20 with the in-process Engine. No Golden or research headers.
#include <blackwell/inference_session.h>
#include <exception>
#include <iostream>
#include <stop_token>
#include <string_view>

int main(int argc, char** argv) {
    using namespace blackwell;
    if (argc != 3 || (std::string_view(argv[2]) != "auto" &&
                      std::string_view(argv[2]) != "wide")) {
        std::cerr << "usage: session_example MODEL_DIR auto|wide\n";
        return 2;
    }
    try {
        ChatOptions options;
        options.model_dir = argv[1];
        options.request.max_context_length = 384;
        options.max_new_tokens = 8;
        options.execution = Execution::gpu;
        options.q4.diagnostics = true;
        options.q4.prefill_mode = PrefillMode::automatic;
        if (std::string_view(argv[2]) == "wide") {
            options.q4.prefill_mode = PrefillMode::wide;
            options.q4.prefill_width = 128;
            options.q4.chunk = 192;
            options.q4.residency = ExpertResidency::replicated;
            options.q4.transfer = ExpertTransfer::demand;
        }
        InferenceSession session(options);
        std::cout << describe(session.effective()) << '\n';
        std::stop_source cancel;
        for (auto user : {"Name a metal.", "What is its symbol?"}) {
            const auto turn = session.generate(user, {}, cancel.get_token());
            if (turn.cancelled) return 1;
            std::cout << turn.text << "\nwidth=" << turn.physical_width
                      << " ttft_ms=" << turn.ttft_ms
                      << " position=" << session.position() << '\n';
        }
        session.reset();
        return session.position() == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
