// =============================================================================
// Ping-pong 2-lane state machine — CPU-only logic guard (no engine, no GPU).
//
// The mode table and the role swap are the two pieces of Phase 3 that are pure
// bookkeeping, and they are exactly the pieces a later refactor is most likely
// to get subtly wrong (an inverted condition here silently costs you Mode 2, or
// worse, runs the listening lane into the generating slot's zone). They are
// static / index-only, so they are testable without a checkpoint or a device —
// unlike the streaming behaviour itself, which lives in the TTFT profiler and
// the live app.
//
// Shares the profiler's speech-stack gate: without the sandbox targets this TU
// compiles to nothing.
// =============================================================================
#ifdef BLACKWELL_HAVE_SPEECH_STACK

#include <gtest/gtest.h>
#include <string>

#include "real_engine_control.hpp"   // rt::RealEngineControl (white-box)

namespace {

using Ctl  = rt::RealEngineControl;
using Mode = Ctl::StepMode;

// The transition table from the design, asserted cell by cell:
//
//   generating | audio pending | mode
//   -----------+---------------+---------------------------------
//       no     |      no       | Idle
//      YES     |      no       | Mode 1 - DecodeOnly
//       no     |     YES       | Mode 1 - PrefillOnly
//      YES     |     YES       | Mode 2 - Dual
TEST(PingPongStateMachine, ModeTableCoversAllFourStates) {
    EXPECT_EQ(Ctl::select_mode(false, false), Mode::Idle);
    EXPECT_EQ(Ctl::select_mode(true,  false), Mode::DecodeOnly);
    EXPECT_EQ(Ctl::select_mode(false, true),  Mode::PrefillOnly);
    EXPECT_EQ(Ctl::select_mode(true,  true),  Mode::Dual);
}

// Mode 2 is entered ONLY when both lanes are live. This is the property the
// hardcoded MVP rests on: there is no third mode and no dynamic batch width.
TEST(PingPongStateMachine, DualRequiresBothLanes) {
    for (int g = 0; g < 2; ++g) {
        for (int a = 0; a < 2; ++a) {
            const bool dual = Ctl::select_mode(g != 0, a != 0) == Mode::Dual;
            EXPECT_EQ(dual, (g != 0) && (a != 0))
                << "generating=" << g << " audio_pending=" << a;
        }
    }
}

// Every mode must name itself; an unnamed mode would leave the [Step] telemetry
// and the UI readout lying about what the engine just did.
TEST(PingPongStateMachine, EveryModeHasATelemetryName) {
    for (const Mode m : {Mode::Idle, Mode::DecodeOnly, Mode::PrefillOnly, Mode::Dual}) {
        const char* name = Ctl::step_mode_name(m);
        ASSERT_NE(name, nullptr);
        EXPECT_GT(std::string(name).size(), 0u);
    }
    // The two Mode-1 variants must be distinguishable in the log.
    EXPECT_STRNE(Ctl::step_mode_name(Mode::DecodeOnly),
                 Ctl::step_mode_name(Mode::PrefillOnly));
}

// The slot geometry is hardcoded to two zones and must stay in lockstep with the
// engine's KV zone split — a divergence would let the app size a context the
// cache cannot zone.
TEST(PingPongStateMachine, SlotCountMatchesTheKvZoneSplit) {
    EXPECT_EQ(rt::kNumPingPongSlots, 2);
    EXPECT_EQ(rt::kNumPingPongSlots, blackwell::ContinuousKVManager::kMaxSlots);
}

// swap_slots() is an index exchange: roles trade places, the set of slots is
// unchanged, and two swaps are the identity. Driven on a control with no engine
// bound (nullptr) — nothing here touches CUDA, which is the point: a role handoff
// costs two int writes and never moves a KV byte.
class SwapProbe : public rt::RealEngineControl {
public:
    SwapProbe() : rt::RealEngineControl(/*engine=*/nullptr, /*tok=*/nullptr,
                                        /*max_context=*/2048) {}
    // Arm the roles the way prefill_system_prompt would on a capable engine,
    // through the same primitive, without needing one.
    void arm() { set_slot_roles(/*decode=*/0, /*listen=*/1); }
};

TEST(PingPongStateMachine, SwapIsAnInvolutionOverTheRoles) {
    SwapProbe c;
    c.arm();
    ASSERT_TRUE(c.ping_pong_active());
    const int d0 = c.decode_slot(), l0 = c.listen_slot();
    EXPECT_NE(d0, l0) << "armed ping-pong must place the roles on different slots";

    c.swap_slots();
    EXPECT_EQ(c.decode_slot(), l0) << "decode role must move to the old listen slot";
    EXPECT_EQ(c.listen_slot(), d0) << "listen role must move to the old decode slot";
    EXPECT_TRUE(c.ping_pong_active());

    c.swap_slots();
    EXPECT_EQ(c.decode_slot(), d0) << "two swaps must be the identity";
    EXPECT_EQ(c.listen_slot(), l0);
}

// A control that never armed ping-pong (single zone) must collapse to slot 0 for
// both roles, so every path is the original single-sequence behaviour.
TEST(PingPongStateMachine, UnarmedControlIsSingleSlot) {
    SwapProbe c;   // not armed
    EXPECT_FALSE(c.ping_pong_active());
    EXPECT_EQ(c.decode_slot(), 0);
    EXPECT_EQ(c.listen_slot(), 0);
}

}  // namespace

#endif  // BLACKWELL_HAVE_SPEECH_STACK
