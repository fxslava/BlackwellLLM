#pragma once
#include "blackwell/chat_template.h"

namespace blackwell {

// Translation and agent callers use the checkpoint's enable_thinking=false
// mode. Keep this option internal to the white-box adapters.
const IChatTemplate& qwen_direct_chat();

} // namespace blackwell
