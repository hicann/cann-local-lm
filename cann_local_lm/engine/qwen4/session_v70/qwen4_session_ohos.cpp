#include "qwen4_session_ohos.h"

namespace session70 {
bool seededShape(const Seed& s)
{
    const auto& d = s.descriptor;
    const bool w3 = s.toc.header.version == 6u || s.toc.header.version == 7u;
    return dec70::ohos::validShape(d.owner.C, s.toc.header.nLayers, d.L, d.maxGenTokens, w3);
}
#if defined(__OHOS__) && defined(__aarch64__)
Trial runOhosSeeded(dec70::ohos::Resident& resources, const Seed& seed, dec70::ohos::Tokens& tokens, Trajectory& trace,
                    bool hold, std::function<void(dec70::ohos::DecodeRuntime&)> setupRuntime)
{
    require(seededShape(seed) && (seed.manifest.id == Package::HybridV2 || seed.manifest.id == Package::T57));
    dec70::ohos::DecodeRuntime runtime(resources, tokens, hold);
    if (seed.planner)
        runtime.bindPlanner(*seed.planner);
    if (setupRuntime)
        setupRuntime(runtime);
    Qwen4Session session(resources.owner);
    return session.runSeeded(runtime, seed, trace, hold);
}
#endif
} // namespace session70
