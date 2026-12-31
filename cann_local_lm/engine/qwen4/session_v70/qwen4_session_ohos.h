#pragma once
#include "qwen4_session_v70.h"
#include "../decode_v70/dec70_runtime.h"
#include <functional>

namespace session70 {
#if defined(__OHOS__) && defined(__aarch64__)
Trial runOhosSeeded(dec70::ohos::Resident& resources, const Seed& seed, dec70::ohos::Tokens& tokens, Trajectory& trace,
                    bool hold, std::function<void(dec70::ohos::DecodeRuntime&)> setupRuntime = nullptr);
#endif
} // namespace session70
