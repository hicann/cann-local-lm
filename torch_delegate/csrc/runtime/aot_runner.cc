/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "torch_delegate/epair_runner.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <acl/acl_rt.h>
#include <nlohmann/json.hpp>

#include "backend/epair_archive.h"
#include "common/archive_path_utils.h"
#include "common/cann_version.h"
#include "common/epair_archive_constants.h"
#include "common/epair_archive_reader.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "runtime/dynlib.h"
#include "runtime/temp_dir.h"
#include "torch_delegate/td_runner_api.h"

namespace td {
namespace aot {
namespace {

struct CompileManifest {
  std::string backend = "ge_aot";
  std::string model_format = "om";
  std::string runner_entry = epair_spec::kRunnerEntryName;
  std::string build_id;
  std::string cann_build_version;
  std::string soc_version;
  uint64_t runtime_api_version = 0;
  uint64_t layout_version = 0;  // 缺省视为 1
  bool has_layout_version = false;
  bool has_cpu_segment = false;
  bool inherits_weights = false;
  bool has_input_count = false;
  bool has_output_count = false;
  uint64_t input_count = 0;
  uint64_t output_count = 0;
};

Status ReadOptionalString(const nlohmann::json &compile, const char *key, std::string &dst) {
  if (!compile.contains(key)) {
    return SUCCESS;
  }
  if (!compile[key].is_string()) {
    TDLOGE("LoadEpair failed: manifest.compile.%s must be a string", key);
    return INVALID_PARAM;
  }
  dst = compile[key].get<std::string>();
  return SUCCESS;
}

Status ReadOptionalUint64(const nlohmann::json &compile, const char *key, uint64_t &dst, bool *present = nullptr) {
  if (!compile.contains(key)) {
    return SUCCESS;
  }
  const auto &value = compile[key];
  if (value.is_number_unsigned()) {
    dst = value.get<uint64_t>();
  } else if (value.is_number_integer() && value.get<int64_t>() >= 0) {
    dst = static_cast<uint64_t>(value.get<int64_t>());
  } else {
    TDLOGE("LoadEpair failed: manifest.compile.%s must be a non-negative integer", key);
    return INVALID_PARAM;
  }
  if (present != nullptr) {
    *present = true;
  }
  return SUCCESS;
}

Status ReadOptionalBool(const nlohmann::json &compile, const char *key, bool &dst) {
  if (!compile.contains(key)) {
    return SUCCESS;
  }
  if (!compile[key].is_boolean()) {
    TDLOGE("LoadEpair failed: manifest.compile.%s must be a boolean", key);
    return INVALID_PARAM;
  }
  dst = compile[key].get<bool>();
  return SUCCESS;
}

constexpr uint64_t kLayoutVersionV1 = 1;

using CreateFn = int32_t (*)(const TdAotModelCreateConfig *, void **, TdAotModelInfo *);
using RunFn = int32_t (*)(void *, const TdAotModelRunConfig *, TdAotModelRunOutput *);
using DestroyFn = int32_t (*)(void *);

struct Runner {
  ~Runner() {
    ReleaseResources();
  }

  // Unload 或加载中途失败（如 io 数量校验不通过）时 Create 可能已成功：先 Destroy 再关闭库，
  // 顺序为 Destroy -> dlclose -> 删除临时目录；libtorch 探测句柄随 runner 一起释放。
  // 幂等，可由 Unload 在独占锁下同步执行，确保清理不延后到其他线程或设备复位之后。
  void ReleaseResources() {
    if (model_handle != nullptr && destroy != nullptr) {
      (void)destroy(model_handle);
      model_handle = nullptr;
    }
    library.Close();
    if (libtorch_probe != nullptr) {
      (void)dlclose(libtorch_probe);
      libtorch_probe = nullptr;
    }
    if (acl_runtime_handle != nullptr) {
      (void)dlclose(acl_runtime_handle);
      acl_runtime_handle = nullptr;
    }
    temp_dir.Reset();
  }

  internal::DynLib library;
  internal::TempDir temp_dir;
  CreateFn create = nullptr;
  RunFn run = nullptr;
  DestroyFn destroy = nullptr;
  void *model_handle = nullptr;
  void *libtorch_probe = nullptr;      // 含 CPU 段时持有的 libtorch_cpu 探测句柄
  void *acl_runtime_handle = nullptr;  // 保证 libascendcl.so 处于全局作用域的句柄
  RunnerInfo info;
  // 在 lifecycle_mutex 下由 Unload 置位，拦截获锁后已卸载的并发调用。
  bool unloaded = false;
  std::shared_mutex lifecycle_mutex;  // Run / Synchronize / GetInfo 持共享锁，Unload 持独占锁等待在途调用结束
  std::mutex run_mutex;               // 同一实例的 Run / Destroy 串行化
};

// 句柄注册表：shared_ptr 让并发 Unload 与进行中的 Run 互不踩踏——Run 持有引用期间实例不会被析构，
// Unload 只把句柄移出注册表（重复 Unload 幂等），析构推迟到最后一个引用释放。
std::mutex g_runner_mutex;
std::unordered_map<void *, std::shared_ptr<Runner>> g_live_runners;

void Register(void *handle, std::shared_ptr<Runner> runner) {
  std::lock_guard<std::mutex> lock(g_runner_mutex);
  g_live_runners.emplace(handle, std::move(runner));
}

// 取得句柄对应的实例引用；句柄未注册（含已 Unload）时返回空。
std::shared_ptr<Runner> Acquire(void *handle) {
  std::lock_guard<std::mutex> lock(g_runner_mutex);
  const auto it = g_live_runners.find(handle);
  return it == g_live_runners.end() ? nullptr : it->second;
}

std::shared_ptr<Runner> Unregister(void *handle) {
  std::lock_guard<std::mutex> lock(g_runner_mutex);
  const auto it = g_live_runners.find(handle);
  if (it == g_live_runners.end()) {
    return nullptr;
  }
  std::shared_ptr<Runner> runner = it->second;
  g_live_runners.erase(it);
  return runner;
}

Status ParseCompileManifest(const EpairArchive &archive, CompileManifest &out) {
  if (!archive.HasRecord(epair_spec::kAnnotatedManifestJson)) {
    TDLOGE("LoadEpair failed: deployable manifest is missing");
    return INVALID_PARAM;
  }
  const RecordData record = archive.ReadRecord(epair_spec::kAnnotatedManifestJson);
  if (record.Empty()) {
    return INVALID_PARAM;
  }
  try {
    const nlohmann::json manifest = nlohmann::json::parse(record.AsString());
    if (!manifest.contains("compile") || !manifest["compile"].is_object()) {
      TDLOGE("LoadEpair failed: manifest.compile is missing");
      return INVALID_PARAM;
    }
    const auto &compile = manifest["compile"];
    // 严格报错：本 layout_version 已知的字段集合之外一律视为损坏 / 不兼容的 manifest（新增字段须提升 layout_version，
    // 而更高的 layout_version 已在版本校验处被拒绝），不能被静默忽略。
    static const std::unordered_set<std::string> kKnownCompileKeys = {
        "backend",          "model_format",    "soc_version",     "precision_mode",   "cann_build_version",
        "td_build_version", "build_id",        "runner_entry",    "runtime_api",      "runtime_api_version",
        "layout_version",   "has_cpu_segment", "external_weight", "inherits_weights", "input_count",
        "output_count",     "subgraphs"};
    for (const auto &item : compile.items()) {
      if (kKnownCompileKeys.count(item.key()) == 0) {
        TDLOGE("LoadEpair failed: unknown field '%s' in manifest.compile", item.key().c_str());
        return INVALID_PARAM;
      }
    }
    TD_CHK_STATUS(ReadOptionalString(compile, "backend", out.backend));
    TD_CHK_STATUS(ReadOptionalString(compile, "model_format", out.model_format));
    TD_CHK_STATUS(ReadOptionalString(compile, "runner_entry", out.runner_entry));
    TD_CHK_STATUS(ReadOptionalString(compile, "build_id", out.build_id));
    TD_CHK_STATUS(ReadOptionalString(compile, "cann_build_version", out.cann_build_version));
    TD_CHK_STATUS(ReadOptionalString(compile, "soc_version", out.soc_version));
    TD_CHK_STATUS(ReadOptionalUint64(compile, "runtime_api_version", out.runtime_api_version));
    TD_CHK_STATUS(ReadOptionalUint64(compile, "layout_version", out.layout_version, &out.has_layout_version));
    TD_CHK_STATUS(ReadOptionalBool(compile, "has_cpu_segment", out.has_cpu_segment));
    TD_CHK_STATUS(ReadOptionalBool(compile, "inherits_weights", out.inherits_weights));
    TD_CHK_STATUS(ReadOptionalUint64(compile, "input_count", out.input_count, &out.has_input_count));
    TD_CHK_STATUS(ReadOptionalUint64(compile, "output_count", out.output_count, &out.has_output_count));
    return SUCCESS;
  } catch (const std::exception &error) {
    TDLOGE("LoadEpair failed: manifest parse error=%s", error.what());
    return INVALID_PARAM;
  }
}

bool ShouldExtract(const std::string &name, const std::string &runner_entry, bool ge_jit) {
  const std::string npu_prefix = epair_spec::kNpuDirPrefix;
  if (name == runner_entry) {
    return true;
  }
  if (name.compare(0, npu_prefix.size(), npu_prefix) == 0) {
    return true;
  }
  if (!ge_jit) {
    return false;
  }
  return name.compare(0, 7, "models/") == 0 || name.compare(0, 5, "data/") == 0 || name.compare(0, 6, "extra/") == 0;
}

Status ExtractArchive(const std::string &archive_path, const CompileManifest &manifest, const std::string &target) {
  try {
    EpairArchiveReader reader(archive_path);
    for (const std::string &name : reader.ListRecords()) {
      // Zip Slip 防护：归档来自不可信来源，条目名必须是安全的相对路径，禁止 "../" 或绝对路径写出临时目录。
      if (!internal::IsSafeRelativePath(name)) {
        TDLOGE("LoadEpair failed: unsafe record name in archive: %s", name.c_str());
        return INVALID_PARAM;
      }
      if (!ShouldExtract(name, manifest.runner_entry, manifest.inherits_weights)) {
        continue;
      }
      const RecordData record = reader.ReadRecord(name);
      const std::filesystem::path destination = std::filesystem::path(target) / name;
      std::error_code ec;
      std::filesystem::create_directories(destination.parent_path(), ec);
      if (ec) {
        TDLOGE("LoadEpair failed: create dir %s error=%s", destination.parent_path().c_str(), ec.message().c_str());
        return FAILED;
      }
      FILE *file = std::fopen(destination.c_str(), "wb");
      if (file == nullptr) {
        TDLOGE("LoadEpair failed: open %s for write failed", destination.c_str());
        return FAILED;
      }
      // 0 字节条目（空权重文件等）不能把空指针传给 fwrite。
      const size_t written = record.size == 0 ? 0 : std::fwrite(record.data.get(), 1, record.size, file);
      const int close_rc = std::fclose(file);
      if (written != record.size || close_rc != 0) {
        TDLOGE("LoadEpair failed: short write %s", destination.c_str());
        return FAILED;
      }
      // PT2 zip 不保留权限位：.so 按 0755 恢复，否则 dlopen 失败。
      if (name.size() > 3 && name.compare(name.size() - 3, 3, ".so") == 0) {
        std::filesystem::permissions(destination,
                                     std::filesystem::perms::owner_all | std::filesystem::perms::group_read |
                                         std::filesystem::perms::others_read,
                                     ec);
        if (ec) {
          TDLOGE("LoadEpair failed: chmod %s error=%s", destination.c_str(), ec.message().c_str());
          return FAILED;
        }
      }
    }
    return SUCCESS;
  } catch (const std::exception &error) {
    TDLOGE("LoadEpair failed: extract error=%s", error.what());
    return FAILED;
  }
}

// runner.so 以 DT_NEEDED 依赖 libascendcl.so；宿主进程（如 torch_npu）可能只在局部作用域加载了 ACL 运行时，
// 局部作用域的符号对 runner 不可见。dlopen 前确保 libascendcl.so 位于全局作用域（已加载则仅取句柄）。
Status EnsureAclRuntimeGlobal(void *&out_handle) {
  out_handle = dlopen("libascendcl.so", RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
  if (out_handle == nullptr) {
    out_handle = dlopen("libascendcl.so", RTLD_NOW | RTLD_GLOBAL);
  }
  if (out_handle == nullptr) {
    TDLOGE("LoadEpair failed: libascendcl.so is not loadable: %s", dlerror());
    return FAILED;
  }
  return SUCCESS;
}

// 含 CPU 段的 runner.so 依赖 libtorch：在 dlopen 前探测可加载性，给出可操作的错误而不是一串 undefined symbol。
Status ProbeLibtorch(void *&out_handle) {
  out_handle = dlopen("libtorch_cpu.so", RTLD_NOW | RTLD_GLOBAL);
  if (out_handle == nullptr) {
    TDLOGE("LoadEpair failed: deployable has CPU segments but libtorch_cpu.so is not loadable: %s", dlerror());
    return FAILED;
  }
  return SUCCESS;
}

std::string MajorVersion(const std::string &version) {
  const size_t dot = version.find('.');
  return dot == std::string::npos ? version : version.substr(0, dot);
}

// OM 为 CANN 版本敏感产物：主版本不一致只告警不阻断，由 ACL 加载失败兜底。
void WarnCannVersionMismatch(const CompileManifest &manifest) {
  // 与构建侧写 manifest 的推导同源（cann_version.h）。
  const std::string runtime_version = internal::CannVersion();
  if (manifest.cann_build_version.empty() || runtime_version.empty()) {
    return;
  }
  if (MajorVersion(manifest.cann_build_version) != MajorVersion(runtime_version)) {
    TDLOGW("LoadEpair: deployable built with CANN %s but runtime is %s; OM load may fail",
           manifest.cann_build_version.c_str(), runtime_version.c_str());
  }
}

}  // namespace

Status LoadEpair(const char *deployable_epair_path, RunnerHandle *out_runner) {
  if (deployable_epair_path == nullptr || out_runner == nullptr) {
    return INVALID_PARAM;
  }
  *out_runner = nullptr;
  std::unique_ptr<EpairArchive> archive = EpairArchive::TryCreate(deployable_epair_path);
  if (archive == nullptr) {
    return INVALID_PARAM;
  }
  if (archive->Kind() != EpairKind::kDeployable) {
    TDLOGE("LoadEpair failed: archive is not deployable, path=%s", deployable_epair_path);
    return INVALID_PARAM;
  }
  CompileManifest manifest;
  TD_CHK_STATUS(ParseCompileManifest(*archive, manifest));
  // 单向校验：只拒绝比运行侧更新的产物；老 runner.so 由 struct_size 尾部扩展机制兼容。
  if (manifest.runtime_api_version > static_cast<uint64_t>(TD_AOT_ABI_VERSION)) {
    TDLOGE("LoadEpair failed: runtime_api_version=%llu is newer than runtime %d, please upgrade torch_delegate",
           static_cast<unsigned long long>(manifest.runtime_api_version), TD_AOT_ABI_VERSION);
    return INVALID_PARAM;
  }
  const uint64_t layout_version = manifest.has_layout_version ? manifest.layout_version : kLayoutVersionV1;
  if (layout_version > static_cast<uint64_t>(epair_spec::kKnownLayoutVersion)) {
    TDLOGE("LoadEpair failed: layout_version=%llu is newer than runtime %d, please upgrade torch_delegate",
           static_cast<unsigned long long>(layout_version), epair_spec::kKnownLayoutVersion);
    return INVALID_PARAM;
  }
  WarnCannVersionMismatch(manifest);
  // runner_entry 来自不可信 manifest，直接用于拼接 dlopen 路径：必须是安全的相对文件名。
  if (!internal::IsSafeRelativePath(manifest.runner_entry)) {
    TDLOGE("LoadEpair failed: unsafe runner_entry in manifest: %s", manifest.runner_entry.c_str());
    return INVALID_PARAM;
  }

  auto runner = std::make_unique<Runner>();
  TD_CHK_STATUS(runner->temp_dir.Create("td_aot"));
  TD_CHK_STATUS(ExtractArchive(deployable_epair_path, manifest, runner->temp_dir.Path()));
  TD_CHK_STATUS(EnsureAclRuntimeGlobal(runner->acl_runtime_handle));
  if (manifest.has_cpu_segment) {
    TD_CHK_STATUS(ProbeLibtorch(runner->libtorch_probe));
  }

  const std::string runner_so = runner->temp_dir.Path() + "/" + manifest.runner_entry;
  TD_CHK_STATUS(runner->library.Open(runner_so));
  TD_CHK_STATUS(runner->library.Load("TdAotModelCreate", runner->create));
  TD_CHK_STATUS(runner->library.Load("TdAotModelRun", runner->run));
  TD_CHK_STATUS(runner->library.Load("TdAotModelDestroy", runner->destroy));

  TdAotModelCreateConfig config{};
  config.struct_size = sizeof(config);
  config.artifact_dir = runner->temp_dir.Path().c_str();
  TdAotModelInfo info{};
  info.struct_size = sizeof(info);
  // 产物一致性：runner.so 内嵌的 build_id 必须与 manifest 一致（防止归档被拼接 / 替换）。
  // 旧版本 runner 不导出该符号，无法校验时只告警。
  using BuildIdFn = const char *(*)();
  BuildIdFn runner_build_id = nullptr;
  if (runner->library.Load("TdAotBuildId", runner_build_id) != SUCCESS) {
    TDLOGW("LoadEpair: runner does not export TdAotBuildId; build_id consistency cannot be verified");
  } else {
    const char *embedded = runner_build_id();
    if (embedded == nullptr || manifest.build_id.empty() || std::string(embedded) != manifest.build_id) {
      TDLOGE("LoadEpair failed: runner build_id (%s) does not match manifest build_id (%s)",
             embedded == nullptr ? "<null>" : embedded, manifest.build_id.c_str());
      return INVALID_PARAM;
    }
  }
  const int32_t create_code = runner->create(&config, &runner->model_handle, &info);
  if (create_code != 0) {
    // OM 为 CANN 版本敏感产物：失败时附带 runner 返回码、构建侧版本与运行侧 CANN 版本，避免用户对裸 ACL 错误码猜测。
    TDLOGE(
        "LoadEpair failed: TdAotModelCreate returned %d (built with cann_build_version=%s, soc_version=%s, "
        "runtime cann version=%s)",
        create_code, manifest.cann_build_version.c_str(), manifest.soc_version.c_str(),
        internal::CannVersion().c_str());
    return FAILED;
  }
  runner->info.input_count = info.input_count;
  runner->info.output_count = info.output_count;
  if (info.backend != nullptr) {
    std::snprintf(runner->info.backend, sizeof(runner->info.backend), "%s", info.backend);
  }
  if (info.model_format != nullptr) {
    std::snprintf(runner->info.model_format, sizeof(runner->info.model_format), "%s", info.model_format);
  }
  if (manifest.has_input_count && manifest.input_count != info.input_count) {
    TDLOGE("LoadEpair failed: manifest input_count (%llu) mismatch runner (%llu)",
           static_cast<unsigned long long>(manifest.input_count), static_cast<unsigned long long>(info.input_count));
    return FAILED;
  }
  if (manifest.has_output_count && manifest.output_count != info.output_count) {
    TDLOGE("LoadEpair failed: manifest output_count (%llu) mismatch runner (%llu)",
           static_cast<unsigned long long>(manifest.output_count), static_cast<unsigned long long>(info.output_count));
    return FAILED;
  }

  std::shared_ptr<Runner> shared = std::shared_ptr<Runner>(runner.release());
  void *handle = shared.get();
  Register(handle, shared);
  *out_runner = handle;
  TDLOGI("LoadEpair success: handle=%p, inputs=%llu, outputs=%llu", handle,
         static_cast<unsigned long long>(info.input_count), static_cast<unsigned long long>(info.output_count));
  return SUCCESS;
}

Status GetInfo(RunnerHandle runner, RunnerInfo *out_info) {
  if (runner == nullptr || out_info == nullptr) {
    return INVALID_PARAM;
  }
  const std::shared_ptr<Runner> state = Acquire(runner);
  if (state == nullptr) {
    return INVALID_PARAM;
  }
  std::shared_lock<std::shared_mutex> life_lock(state->lifecycle_mutex);
  if (state->unloaded) {
    return INVALID_PARAM;
  }
  *out_info = state->info;
  return SUCCESS;
}

Status Run(RunnerHandle runner, const RunArgs &args) {
  if (runner == nullptr) {
    TDLOGE("td::aot::Run failed: invalid handle");
    return INVALID_PARAM;
  }
  // 持有引用与共享锁直到本次 Run 结束：并发 Unload 不会在本调用返回前销毁模型或卸载 runner.so。
  const std::shared_ptr<Runner> state = Acquire(runner);
  if (state == nullptr) {
    TDLOGE("td::aot::Run failed: runner is not live (already unloaded?)");
    return INVALID_PARAM;
  }
  std::shared_lock<std::shared_mutex> life_lock(state->lifecycle_mutex);
  if (state->unloaded) {
    TDLOGE("td::aot::Run failed: runner is not live (already unloaded?)");
    return INVALID_PARAM;
  }
  // 空张量 / 0 输入 / 0 输出模型：对应指针允许为空，只在数量大于 0 时校验。
  if ((args.input_num > 0 && args.inputs == nullptr) || (state->info.output_count > 0 && args.outputs == nullptr)) {
    TDLOGE("td::aot::Run failed: invalid argument");
    return INVALID_PARAM;
  }
  if (args.input_num != state->info.input_count || args.output_capacity < state->info.output_count) {
    TDLOGE("td::aot::Run failed: input/output count mismatch");
    return INVALID_PARAM;
  }
  std::lock_guard<std::mutex> run_lock(state->run_mutex);
  std::vector<gert::Tensor *> inputs(args.input_num);
  for (size_t i = 0; i < args.input_num; ++i) {
    inputs[i] = const_cast<gert::Tensor *>(&args.inputs[i]);
  }
  std::vector<gert::Tensor *> outputs(state->info.output_count);
  for (size_t i = 0; i < state->info.output_count; ++i) {
    outputs[i] = &args.outputs[i];
  }
  TdAotModelRunConfig config{};
  config.struct_size = sizeof(config);
  config.input_count = inputs.size();
  config.inputs = inputs.empty() ? nullptr : inputs.data();
  config.output_count = outputs.size();
  config.outputs = outputs.empty() ? nullptr : outputs.data();
  config.stream = args.stream;
  TdAotModelRunOutput output{};
  output.struct_size = sizeof(output);
  const int32_t code = state->run(state->model_handle, &config, &output);
  if (code != 0) {
    TDLOGE("td::aot::Run failed: runner returned %d", code);
    // runner 返回码只与 td::Status 的 0 / 2 / 3 对齐，按白名单映射而不能原样透传：旧 runner 的异常码 4
    // 会被 Python 侧误报为 NotImplementedError（td::UNIMPLEMENTED == 4），传输失败码 5 则不是任何 td::Status。
    return code == 2 ? INVALID_PARAM : INTERNAL_ERROR;
  }
  if (args.out_actual_num != nullptr) {
    *args.out_actual_num = outputs.size();
  }
  return SUCCESS;
}

Status Synchronize(RunnerHandle runner, void *stream) {
  if (runner == nullptr) {
    return INVALID_PARAM;
  }
  // 持有引用与共享锁直到流同步结束：并发 Unload 必须等待本次同步完成后才能销毁模型或卸载 runner.so。
  const std::shared_ptr<Runner> state = Acquire(runner);
  if (state == nullptr) {
    return INVALID_PARAM;
  }
  std::shared_lock<std::shared_mutex> life_lock(state->lifecycle_mutex);
  if (state->unloaded) {
    return INVALID_PARAM;
  }
  return aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) == ACL_SUCCESS ? SUCCESS : FAILED;
}

void Unload(RunnerHandle runner) {
  if (runner == nullptr) {
    return;
  }
  // 重复 Unload 幂等：句柄已不在注册表时直接返回，不会二次析构。
  const std::shared_ptr<Runner> state = Unregister(runner);
  if (state == nullptr) {
    return;
  }
  // 独占锁等待全部在途 Run / Synchronize 结束后，在 Unload 线程内同步完成 Destroy -> dlclose -> 删临时目录。
  {
    std::unique_lock<std::shared_mutex> life_lock(state->lifecycle_mutex);
    std::lock_guard<std::mutex> run_lock(state->run_mutex);
    state->unloaded = true;
    state->ReleaseResources();
  }
  TDLOGI("td::aot::Unload: handle=%p released", runner);
}

}  // namespace aot
}  // namespace td
