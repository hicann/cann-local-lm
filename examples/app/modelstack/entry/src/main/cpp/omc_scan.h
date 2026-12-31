/*
 * infiniLLM推理器 — .omc 兼容性扫描（不整文件载入内存）
 *
 * 目的：判断产物是否为 cann-local-lm 导出格式（KV 工位命名 / 权值共享属性）。
 * 旧实现把整个 .omc 读成 std::string（istreambuf_iterator 逐字节），
 * 1GB 级模型光这一步就要十几秒且占用等量内存；这里改为固定块流式扫描，
 * 找到 needle 即提前退出，并按 path+size+mtime 缓存结果。
 */

#ifndef MODELSERVICEMGR_OMC_SCAN_H
#define MODELSERVICEMGR_OMC_SCAN_H

#include <cstdint>
#include <string>

namespace modeldock {

/** 一次 .omc 扫描结果 */
struct OmcScanResult {
    /** 文件可读（打不开/读失败 → false） */
    bool readOk = false;
    /** 命中 KV 工位命名（past_key_in / past_key_values_ / kv_0） */
    bool kvSlots = false;
    /** 含权值共享属性（graphop_special_share_weight_size） */
    bool shareWeight = false;
    /** 扫描达到上限仍未命中 KV（无法断言不兼容，交由引擎判定） */
    bool truncated = false;
    /** 文件总字节数 */
    uint64_t bytes = 0;
    /** 实际扫描字节数 */
    uint64_t scanned = 0;
    /** 扫描耗时（毫秒） */
    int64_t elapsedMs = 0;

    /** 是否需要拒绝装载：可读且明确不含 KV 工位 */
    bool clearlyIncompatible() const { return readOk && !kvSlots && !truncated; }
};

/**
 * 流式扫描 .omc 兼容性。
 * @param path       产物路径
 * @param limitBytes 扫描上限（默认 512MB）；超限未命中记 truncated，不阻断装载
 */
OmcScanResult ScanOmcFile(const std::string& path, uint64_t limitBytes = 512ull * 1024ull * 1024ull);

/** 清空扫描缓存（诊断/回归测试用） */
void ClearOmcScanCache();

} // namespace modeldock

#endif // MODELSERVICEMGR_OMC_SCAN_H
