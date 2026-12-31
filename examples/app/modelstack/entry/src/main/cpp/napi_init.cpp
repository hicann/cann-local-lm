/*
 * infiniLLM推理器 - NAPI module registration.
 *
 * 模块名 cannlmcore 必须与产物 libcannlmcore.so 一致，
 * ArkTS 侧以 `import cannlmcore from 'libcannlmcore.so'` 使用。
 */

#include "napi/native_api.h"

#include "engine_bridge.h"

#include "soc.h"
#include <hilog/log.h>

static void ClearPendingException(napi_env env)
{
    bool pending = false;
    napi_value ignored;
    napi_is_exception_pending(env, &pending);
    if (pending) {
        napi_get_and_clear_last_exception(env, &ignored);
    }
}

/** 读取系统模型设备代号（K0100/K0200）；失败返回 false，调用方负责清理 NAPI 异常。 */
static bool GetModelDevice(napi_env env, char* device, size_t capacity)
{
    if (device == nullptr || capacity == 0) {
        return false;
    }
    device[0] = '\0';
    napi_value module, fn, key, value;
    size_t copied = 0;
    return napi_load_module(env, "@ohos:systemParameterEnhance", &module) == napi_ok &&
           napi_get_named_property(env, module, "getSync", &fn) == napi_ok &&
           napi_create_string_utf8(env, "const.model_foundation_service.model_device", NAPI_AUTO_LENGTH, &key) ==
               napi_ok &&
           napi_call_function(env, module, fn, 1, &key, &value) == napi_ok &&
           napi_get_value_string_utf8(env, value, device, capacity, &copied) == napi_ok;
}

static napi_value CheckSoc(napi_env env, napi_callback_info info)
{
    napi_value arg, result;
    size_t count = 1, len = 0;
    char path[4096]{}, device[128]{};
    napi_get_cb_info(env, info, &count, &arg, nullptr, nullptr);
    bool ok = false;
    if (count && GetModelDevice(env, device, sizeof(device)) &&
        napi_get_value_string_utf8(env, arg, path, sizeof(path), &len) == napi_ok && len < sizeof(path) - 1) {
        auto soc = dock::ReadSoc(path);
        ok = (std::string(device) == "K0100" && soc == "KirinX90") ||
             (std::string(device) == "K0200" && soc == "Kirin9030");
    }
    ClearPendingException(env);
    OH_LOG_Print(LOG_APP, LOG_INFO, 0xC1A, "DockSoc", "device=%{public}s match=%{public}d", device, ok);
    napi_get_boolean(env, ok, &result);
    return result;
}

static napi_value GetModelDeviceCode(napi_env env, napi_callback_info info)
{
    (void)info;
    char device[128]{};
    const bool gotDevice = GetModelDevice(env, device, sizeof(device));
    ClearPendingException(env);
    napi_value result;
    if (napi_create_string_utf8(env, gotDevice ? device : "", NAPI_AUTO_LENGTH, &result) != napi_ok) {
        napi_get_undefined(env, &result);
    }
    return result;
}

static napi_value Register(napi_env env, napi_value exports)
{
    napi_value check;
    napi_create_function(env, "checkSoc", NAPI_AUTO_LENGTH, CheckSoc, nullptr, &check);
    napi_set_named_property(env, exports, "checkSoc", check);
    napi_value deviceCode;
    napi_create_function(env, "getModelDeviceCode", NAPI_AUTO_LENGTH, GetModelDeviceCode, nullptr, &deviceCode);
    napi_set_named_property(env, exports, "getModelDeviceCode", deviceCode);
    return modeldock::Init(env, exports);
}

static napi_module g_cannlmModule = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = Register,
    .nm_modname = "cannlmcore",
    .nm_priv = nullptr,
    .reserved = {0},
};

extern "C" __attribute__((constructor)) void RegisterCannLmCoreModule(void) { napi_module_register(&g_cannlmModule); }
