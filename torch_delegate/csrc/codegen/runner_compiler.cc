/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/runner_compiler.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {
namespace {

std::string GetEnvOrDefault(const char *name, const char *fallback) {
  const char *value = std::getenv(name);
  return (value == nullptr || value[0] == '\0') ? std::string(fallback) : std::string(value);
}

std::string ResolveCompiler() {
  const char *override = std::getenv("TD_RUNNER_CXX");
  if (override != nullptr && override[0] != '\0') {
    return override;
  }
  // CI 镜像可能只提供 c++ 驱动而未安装 g++；优先 g++，不可用时回退 c++。
  // 与 popen 派生的编译器一样清掉 LD_PRELOAD：ASAN 测试环境下预载的 stub 可能干扰编译器自身。
  if (std::system("env -u LD_PRELOAD g++ --version >/dev/null 2>&1") == 0) {
    return "g++";
  }
  return "c++";
}

std::vector<std::string> FindAscendclDirs(const std::string &ascend_home) {
  static const char *kCandidates[] = {"lib64", "devlib", "x86_64-linux/lib64", "aarch64-linux/lib64",
                                      "arm64-linux/lib64"};
  std::vector<std::string> dirs;
  for (const char *relative : kCandidates) {
    const std::filesystem::path dir = std::filesystem::path(ascend_home) / relative;
    std::error_code ec;
    if (std::filesystem::exists(dir / "libascendcl.so", ec) || std::filesystem::exists(dir / "libascendcl.so.1", ec)) {
      dirs.push_back(dir.string());
    }
  }
  return dirs;
}

std::string ShellQuote(const std::string &text) {
  std::string quoted = "'";
  for (const char c : text) {
    if (c == '\'') {
      quoted += "'\\''";
    } else {
      quoted += c;
    }
  }
  quoted += "'";
  return quoted;
}

}  // namespace

Status RunnerCompiler::BuildCommand(const std::string &cpp_path, const std::string &so_path, const CompileOptions &opts,
                                    bool has_cpu_segment, std::string &out_command) {
  const std::string ascend_home = GetEnvOrDefault("ASCEND_HOME_PATH", "");
  if (ascend_home.empty()) {
    TDLOGE("RunnerCompiler: ASCEND_HOME_PATH is not set");
    return FAILED;
  }
  // TD_RUNNER_CXX 允许多词（如 "ccache g++"）：按空白拆成多个参数，而不是整体加引号当成一个程序名。
  std::vector<std::string> cxx_words;
  {
    std::istringstream stream(ResolveCompiler());
    std::string word;
    while (stream >> word) {
      cxx_words.push_back(word);
    }
  }
  if (cxx_words.empty()) {
    TDLOGE("RunnerCompiler: TD_RUNNER_CXX is empty");
    return INVALID_PARAM;
  }
  // 含 CPU 段的 runner 必须包含 libtorch 头文件并链接 libtorch：路径缺失时提前报错，
  // 而不是拼出一条必然失败的编译命令。
  if (has_cpu_segment && (opts.torch_include_dir.empty() || opts.torch_lib_dir.empty())) {
    TDLOGE(
        "RunnerCompiler: CPU segment requires torch include/lib dirs "
        "(TORCH_DELEGATE_TORCH_INCLUDE_DIR / TORCH_DELEGATE_TORCH_LIB_DIR)");
    return FAILED;
  }

  // 测试进程在 ASAN 模式下导出 LD_PRELOAD=libasan.so:libascendcl.so，
  // popen 派生的编译器会继承该 preload 并启动失败；为子编译器清理 sanitizer
  // 预加载变量，保证动态编译在 ASAN 测试环境中可用。
  std::vector<std::string> parts = {"env", "-u",           "LD_PRELOAD", "-u",           "ASAN_OPTIONS",
                                    "-u",  "LSAN_OPTIONS", "-u",         "UBSAN_OPTIONS"};
  parts.insert(parts.end(), cxx_words.begin(), cxx_words.end());
  parts.insert(parts.end(), {"-std=c++17", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra"});
  parts.push_back("-I" + ascend_home + "/include");
  if (!opts.header_include_dir.empty()) {
    parts.push_back("-I" + opts.header_include_dir);
  }
  if (has_cpu_segment) {
    if (!opts.torch_include_dir.empty()) {
      parts.push_back("-I" + opts.torch_include_dir);
    }
    if (!opts.torch_lib_dir.empty()) {
      parts.push_back("-L" + opts.torch_lib_dir);
    }
  }
  const std::vector<std::string> ascendcl_dirs = FindAscendclDirs(ascend_home);
  if (ascendcl_dirs.empty()) {
    TDLOGW("RunnerCompiler: libascendcl not found under %s, leave ACL symbols to the host process",
           ascend_home.c_str());
  } else {
    for (const std::string &dir : ascendcl_dirs) {
      parts.push_back("-L" + dir);
    }
  }
  // 源文件必须排在 -l 之前：GNU ld 默认开启 --as-needed，从左向右扫描，先出现 -l 再出现源文件时
  // 依赖库会因为"当时没有未定义符号"被整体丢弃（DT_NEEDED 丢失，加载 runner.so 时报 undefined symbol）。
  parts.push_back(cpp_path);
  parts.push_back("-o");
  parts.push_back(so_path);
  if (has_cpu_segment) {
    parts.push_back("-D_GLIBCXX_USE_CXX11_ABI=" + std::to_string(opts.cxx11_abi));
    parts.push_back("-ltorch");
    parts.push_back("-ltorch_cpu");
    parts.push_back("-lc10");
  }
  if (!ascendcl_dirs.empty()) {
    parts.push_back("-lascendcl");
  }

  out_command.clear();
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i != 0) {
      out_command += " ";
    }
    out_command += ShellQuote(parts[i]);
  }
  out_command += " 2>&1";
  return SUCCESS;
}

Status RunnerCompiler::Compile(const std::string &cpp_path, const std::string &so_path, const CompileOptions &opts,
                               bool has_cpu_segment) {
  std::string command;
  TD_CHK_STATUS(BuildCommand(cpp_path, so_path, opts, has_cpu_segment, command));
  TDLOGI("RunnerCompiler: %s", command.c_str());
  std::fprintf(stderr, "[td_runner] compile command: %s\n", command.c_str());

  std::array<char, 512> buffer{};
  std::string output;
  FILE *pipe = ::popen(command.c_str(), "r");
  if (pipe == nullptr) {
    TDLOGE("RunnerCompiler: popen failed for %s", cpp_path.c_str());
    return FAILED;
  }
  while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
    output += buffer.data();
  }
  const int status = ::pclose(pipe);
  if (status != 0) {
    TDLOGE("RunnerCompiler: compile failed, status=%d", status);
    std::fprintf(stderr, "[td_runner] compiler output:\n%s\n", output.c_str());
    size_t offset = 0;
    while (offset < output.size()) {
      const size_t next = output.find('\n', offset);
      const size_t end = (next == std::string::npos) ? output.size() : next;
      TDLOGE("runner compiler: %s", output.substr(offset, end - offset).c_str());
      offset = end + 1;
    }
    std::error_code remove_ec;
    std::filesystem::remove(so_path, remove_ec);  // 不保留编译器遗留的残缺产物
    return FAILED;
  }

  std::error_code ec;
  const auto size = std::filesystem::file_size(so_path, ec);
  if (ec || size == 0) {
    TDLOGE("RunnerCompiler: output missing or empty, path=%s", so_path.c_str());
    std::filesystem::remove(so_path, ec);
    return FAILED;
  }
  return SUCCESS;
}

}  // namespace td
