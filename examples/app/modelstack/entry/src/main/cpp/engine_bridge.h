/*
 * infiniLLM推理器 - cann-local-lm engine NAPI bridge (native side).
 *
 * 只做“集成”：所有推理能力都通过 cann_local_lm 引擎的稳定 C API
 * (engine/api/c/c_api.h) 进入，不在本文件内复制或改写引擎实现。
 */

#ifndef MODELSERVICEMGR_ENGINE_BRIDGE_H
#define MODELSERVICEMGR_ENGINE_BRIDGE_H

#include "napi/native_api.h"

namespace modeldock {

// 模块初始化：注册 libcannlmcore.so 导出的全部方法。
napi_value Init(napi_env env, napi_value exports);

} // namespace modeldock

#endif // MODELSERVICEMGR_ENGINE_BRIDGE_H
