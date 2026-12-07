/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 */
#pragma once

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace executorch_npu {

struct SessionCase {
  std::string name, tokens, positions, forced;
  int length = 0;
};

inline std::vector<SessionCase> ReadSessionCases(const std::string &path, size_t max_prompt_length) {
  std::ifstream manifest(path);
  if (!manifest) throw std::runtime_error("cannot open session manifest");
  std::vector<SessionCase> cases;
  std::set<std::string> names;
  std::string line;
  while (std::getline(manifest, line)) {
    if (line.empty()) continue;
    std::istringstream row(line);
    SessionCase item;
    std::string extra;
    if (!(row >> item.name >> std::quoted(item.tokens) >> std::quoted(item.positions) >> item.length >>
          std::quoted(item.forced)) ||
        (row >> extra) || item.tokens.empty() || item.positions.empty() || item.length < 1 ||
        static_cast<size_t>(item.length) > max_prompt_length || item.name == "." || item.name == ".." ||
        std::filesystem::path(item.name).filename().string() != item.name || !names.insert(item.name).second) {
      throw std::runtime_error("invalid or duplicate session manifest row");
    }
    if (item.forced == "-") item.forced.clear();
    cases.push_back(std::move(item));
  }
  if (cases.empty()) throw std::runtime_error("empty session manifest");
  return cases;
}

inline void PrintBenchmarkTrial(const SessionCase &item, int trial) {
  std::cout << "ASCEND_BENCHMARK_TRIAL case=" << item.name << " trial=" << trial << std::endl;
}

}  // namespace executorch_npu
