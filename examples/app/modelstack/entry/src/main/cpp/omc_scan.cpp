/*
 * infiniLLM推理器 — .omc 兼容性流式扫描实现（见 omc_scan.h）
 */

#include "omc_scan.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace modeldock {
namespace {

constexpr size_t kChunkBytes = 4u * 1024u * 1024u;
/** needle 最长长度 - 1：块之间保留的重叠字节，避免命中跨块边界 */
constexpr size_t kOverlapBytes = 63;

const char* const kKvNeedles[] = {
    "past_key_in",      // 旧导出：图输入名即语义名
    "past_key_values_", // 旧导出：图输入名 past_key_values_L_K
    "kv_0",             // PR319 graph_execution：物理输入名为 kv_N（语义名见 meta.json 的 name）
};
const char* const kShareNeedle = "graphop_special_share_weight_size";

constexpr size_t kCacheCapacity = 16;

int64_t NowMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

/** 在二进制缓冲区里找 needle（memchr 跳首字节，命中后整段比对） */
const char* FindNeedle(const char* hay, size_t hayLen, const char* needle)
{
    const size_t needleLen = std::strlen(needle);
    if (needleLen == 0 || hayLen < needleLen) {
        return nullptr;
    }
    const char first = needle[0];
    const size_t last = hayLen - needleLen;
    size_t offset = 0;
    while (offset <= last) {
        const char* hit = static_cast<const char*>(std::memchr(hay + offset, first, last - offset + 1));
        if (hit == nullptr) {
            return nullptr;
        }
        if (std::memcmp(hit, needle, needleLen) == 0) {
            return hit;
        }
        offset = static_cast<size_t>(hit - hay) + 1;
    }
    return nullptr;
}

struct CachedScan {
    uint64_t size = 0;
    int64_t mtime = 0;
    OmcScanResult result;
};

std::mutex gCacheMutex;
std::unordered_map<std::string, CachedScan> gCache;

bool StatFile(const std::string& path, uint64_t& size, int64_t& mtime)
{
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || st.st_size <= 0) {
        return false;
    }
    size = static_cast<uint64_t>(st.st_size);
    mtime = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000 + static_cast<int64_t>(st.st_mtim.tv_nsec) / 1000000;
    return true;
}

void RememberInCache(const std::string& path, uint64_t size, int64_t mtime, const OmcScanResult& result)
{
    std::lock_guard<std::mutex> guard(gCacheMutex);
    if (gCache.size() >= kCacheCapacity) {
        gCache.clear();
    }
    CachedScan entry;
    entry.size = size;
    entry.mtime = mtime;
    entry.result = result;
    gCache[path] = entry;
}

bool LookupCache(const std::string& path, uint64_t size, int64_t mtime, OmcScanResult& out)
{
    std::lock_guard<std::mutex> guard(gCacheMutex);
    const auto it = gCache.find(path);
    if (it == gCache.end() || it->second.size != size || it->second.mtime != mtime) {
        return false;
    }
    out = it->second.result;
    return true;
}

} // namespace

OmcScanResult ScanOmcFile(const std::string& path, uint64_t limitBytes)
{
    const int64_t startedMs = NowMs();
    OmcScanResult result;

    uint64_t fileSize = 0;
    int64_t mtime = 0;
    const bool statOk = StatFile(path, fileSize, mtime);
    if (statOk) {
        result.bytes = fileSize;
        OmcScanResult cached;
        if (LookupCache(path, fileSize, mtime, cached)) {
            cached.elapsedMs = NowMs() - startedMs;
            return cached;
        }
    }

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        result.elapsedMs = NowMs() - startedMs;
        return result;
    }
    if (!statOk) {
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
            result.bytes = static_cast<uint64_t>(st.st_size);
            fileSize = result.bytes;
            mtime = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000 + static_cast<int64_t>(st.st_mtim.tv_nsec) / 1000000;
        }
    }

    // 扫描上限：文件更小就只扫到文件尾
    uint64_t limit = limitBytes;
    if (result.bytes > 0) {
        limit = limitBytes == 0 ? result.bytes : std::min<uint64_t>(limitBytes, result.bytes);
    }
    std::vector<char> buffer(kChunkBytes + kOverlapBytes);
    size_t carry = 0;
    bool kv = false;
    bool share = false;
    bool failed = false;

    while (result.scanned < limit) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, limit - result.scanned));
        const ssize_t readBytes = ::read(fd, buffer.data() + carry, want);
        if (readBytes < 0) {
            if (errno == EINTR) {
                continue;
            }
            failed = true;
            break;
        }
        if (readBytes == 0) {
            break;
        }
        const size_t total = carry + static_cast<size_t>(readBytes);
        if (!kv) {
            for (const char* needle : kKvNeedles) {
                if (FindNeedle(buffer.data(), total, needle) != nullptr) {
                    kv = true;
                    break;
                }
            }
        }
        if (!share && FindNeedle(buffer.data(), total, kShareNeedle) != nullptr) {
            share = true;
        }
        result.scanned += static_cast<uint64_t>(readBytes);
        if (kv && share) {
            break;
        }
        carry = std::min(kOverlapBytes, total);
        std::memmove(buffer.data(), buffer.data() + total - carry, carry);
    }
    ::close(fd);

    result.readOk = !failed && result.bytes > 0;
    result.kvSlots = kv;
    result.shareWeight = share;
    result.truncated = result.readOk && !kv && result.scanned >= limit && result.scanned < result.bytes;
    result.elapsedMs = NowMs() - startedMs;
    if (result.readOk && !result.truncated && fileSize > 0) {
        RememberInCache(path, fileSize, mtime, result);
    }
    return result;
}

void ClearOmcScanCache()
{
    std::lock_guard<std::mutex> guard(gCacheMutex);
    gCache.clear();
}

} // namespace modeldock
