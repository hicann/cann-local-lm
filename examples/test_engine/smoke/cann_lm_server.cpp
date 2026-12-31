// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// This program is free software, you can redistribute it and/or modify it under the terms of
// CANN Open Software License Agreement Version 2.0 (the "License").

#include "api/c/c_api.h"
#include "pipeline/prompt_usage.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#if __has_include(<multimedia/image_framework/image/image_source_native.h>) && \
    __has_include(<multimedia/image_framework/image/pixelmap_native.h>)
#define CANN_LM_SERVER_HAS_OHOS_IMAGE_HEADERS 1
#include <multimedia/image_framework/image/image_source_native.h>
#include <multimedia/image_framework/image/pixelmap_native.h>
#else
#define CANN_LM_SERVER_HAS_OHOS_IMAGE_HEADERS 0
#endif

namespace {

using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

constexpr std::size_t kMaxHeaderBytes = 65536U;
constexpr std::size_t kMaxBodyBytes = 64U * 1024U * 1024U; // 64 MiB for 256K prompts & base64 images
constexpr std::size_t kMaxChunkLineBytes = 1024U;
constexpr std::size_t kMaxTrailerBytes = 16384U;
constexpr std::size_t kMaxConcurrentClients = 64U;
constexpr int kClientReadTimeoutMs = 30000;
constexpr int kClientSendTimeoutSec = 5;

std::atomic<bool> g_running{true};
std::mutex g_infer_mutex;
std::mutex g_effort_mutex;
std::string g_sticky_effort;

std::mutex g_clients_mutex;
std::condition_variable g_clients_cv;
std::size_t g_active_clients = 0;

std::atomic<uint64_t> g_next_cmpl_id{1};

void OnSignal(int /*sig*/) { g_running.store(false); }

std::string DumpJsonSafe(const Json& j) { return j.dump(-1, ' ', false, Json::error_handler_t::replace); }

double ElapsedMs(Clock::time_point t0, Clock::time_point t1)
{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool ReadFileToString(const std::string& path, std::string* out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

uint64_t FileSizeOrZero(const std::string& path)
{
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    return ec ? 0 : static_cast<uint64_t>(sz);
}

uint64_t ReadMemInfoKb(const char* key)
{
    std::ifstream in("/proc/meminfo");
    std::string line;
    const std::size_t klen = std::strlen(key);
    while (std::getline(in, line)) {
        if (line.compare(0, klen, key) == 0 && line.size() > klen && line[klen] == ':') {
            const char* p = line.c_str() + klen + 1;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            return std::strtoull(p, nullptr, 10);
        }
    }
    return 0;
}

uint64_t DirWeightBytes(const std::string& dir)
{
    uint64_t total = 0;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() >= 7 && fname.compare(fname.size() - 7, 7, ".weight") == 0) {
            total += static_cast<uint64_t>(entry.file_size(ec));
        }
    }
    return total;
}

std::string ToLower(std::string s)
{
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string TrimOws(const std::string& s)
{
    std::size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t')) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string TrimAsciiWhitespace(const std::string& s)
{
    std::size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start])) != 0) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string LStripAsciiWhitespace(const std::string& s)
{
    std::size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start])) != 0) {
        ++start;
    }
    return s.substr(start);
}

std::string RStripAsciiWhitespace(const std::string& s)
{
    std::size_t end = s.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
        --end;
    }
    return s.substr(0, end);
}

bool EndsWith(const std::string& s, const std::string& suffix)
{
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool IsValidPortSuffix(const std::string& s, std::size_t pos)
{
    if (pos == s.size()) {
        return true;
    }
    if (s[pos] != ':' || pos + 1 >= s.size()) {
        return false;
    }
    uint64_t port = 0;
    for (std::size_t i = pos + 1; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < '0' || c > '9') {
            return false;
        }
        port = port * 10U + static_cast<uint64_t>(c - '0');
        if (port > 65535U) {
            return false;
        }
    }
    return port >= 1U && port <= 65535U;
}

bool IsAllowedLoopbackOrigin(const std::string& origin)
{
    if (origin.empty()) {
        return false;
    }
    static const char* const kPrefixes[] = {
        "http://127.0.0.1",  "http://localhost",  "http://[::1]",
        "https://127.0.0.1", "https://localhost", "https://[::1]",
    };
    const std::string lower = ToLower(origin);
    for (const char* prefix : kPrefixes) {
        const std::size_t plen = std::strlen(prefix);
        if (lower.size() >= plen && lower.compare(0, plen, prefix) == 0 && IsValidPortSuffix(lower, plen)) {
            return true;
        }
    }
    return false;
}

void AppendCorsHeaders(std::ostringstream& hdr, const std::string& origin)
{
    if (IsAllowedLoopbackOrigin(origin)) {
        hdr << "Access-Control-Allow-Origin: " << origin << "\r\n"
            << "Vary: Origin\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    }
}

bool ConstantTimeEquals(const std::string& a, const std::string& b)
{
    if (a.size() != b.size()) {
        return false;
    }
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

bool CheckBearerAuth(const std::string& auth_header, const std::string& expected_token)
{
    if (expected_token.empty()) {
        return true;
    }
    const std::string trimmed = TrimOws(auth_header);
    std::size_t sep = 0;
    while (sep < trimmed.size() && trimmed[sep] != ' ' && trimmed[sep] != '\t') {
        ++sep;
    }
    if (sep == 0 || sep >= trimmed.size()) {
        return false;
    }
    if (ToLower(trimmed.substr(0, sep)) != "bearer") {
        return false;
    }
    const std::string token = TrimOws(trimmed.substr(sep));
    return ConstantTimeEquals(token, expected_token);
}

bool SendAll(int fd, const char* data, std::size_t len)
{
    std::size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        const int flags = MSG_NOSIGNAL;
#else
        const int flags = 0;
#endif
        const ssize_t n = ::send(fd, data + sent, len - sent, flags);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

bool SendAll(int fd, const std::string& s) { return SendAll(fd, s.data(), s.size()); }

void SendHttpJson(int fd, int status_code, const char* status_text, const std::string& body,
                  const std::string& origin = std::string(), const char* extra_header = nullptr)
{
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n";
    if (extra_header != nullptr && extra_header[0] != '\0') {
        hdr << extra_header << "\r\n";
    }
    AppendCorsHeaders(hdr, origin);
    hdr << "Connection: close\r\n\r\n";
    SendAll(fd, hdr.str());
    if (!body.empty()) {
        SendAll(fd, body);
    }
}

void SendCorsNoContent(int fd, const std::string& origin)
{
    std::ostringstream hdr;
    hdr << "HTTP/1.1 204 No Content\r\n";
    AppendCorsHeaders(hdr, origin);
    hdr << "Content-Length: 0\r\n"
        << "Connection: close\r\n\r\n";
    SendAll(fd, hdr.str());
}

std::size_t Utf8SeqBytes(unsigned char lead)
{
    if ((lead & 0x80U) == 0U) {
        return 1;
    }
    if ((lead & 0xE0U) == 0xC0U) {
        return 2;
    }
    if ((lead & 0xF0U) == 0xE0U) {
        return 3;
    }
    if ((lead & 0xF8U) == 0xF0U) {
        return 4;
    }
    return 1;
}

std::size_t LongestValidUtf8Prefix(const std::string& s)
{
    const std::size_t n = s.size();
    if (n == 0) {
        return 0;
    }
    std::size_t pos = n;
    while (pos > 0 && (n - pos) < 4U) {
        --pos;
        const unsigned char b = static_cast<unsigned char>(s[pos]);
        if ((b & 0xC0U) != 0x80U) {
            const std::size_t need = Utf8SeqBytes(b);
            if (pos + need > n) {
                return pos;
            }
            return n;
        }
    }
    return n;
}

// ── HTTP/1.1 Request Reader (100-continue, chunked, strict Content-Length, 16 MiB cap) ──

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string origin;
    std::string authorization;
};

enum class HttpReadStatus {
    kOk,
    kClosedOrTimeout,
    kBadRequest,
    kPayloadTooLarge,
    kHeaderTooLarge,
};

ssize_t RecvWithDeadline(int fd, char* dst, std::size_t cap, Clock::time_point deadline)
{
    for (;;) {
        if (!g_running.load()) {
            return -1;
        }
        const auto now = Clock::now();
        if (now >= deadline) {
            return -1;
        }
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int slice_ms = static_cast<int>(std::min<int64_t>(rem_ms, 500));
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, slice_ms > 0 ? slice_ms : 1);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (prc == 0) {
            continue;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
            return -1;
        }
        const ssize_t n = ::recv(fd, dst, cap, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            return -1;
        }
        return n;
    }
}

bool ParseStrictDecimalSize(const std::string& raw, std::size_t* out)
{
    const std::string s = TrimOws(raw);
    if (s.empty()) {
        return false;
    }
    std::size_t val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        const std::size_t digit = static_cast<std::size_t>(ch - '0');
        if (val > (std::numeric_limits<std::size_t>::max() - digit) / 10U) {
            return false;
        }
        val = val * 10U + digit;
    }
    *out = val;
    return true;
}

bool ParseStrictHexSize(const std::string& raw, std::size_t* out)
{
    const std::string s = TrimOws(raw);
    if (s.empty()) {
        return false;
    }
    std::size_t val = 0;
    for (char ch : s) {
        std::size_t digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<std::size_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<std::size_t>(ch - 'a' + 10);
        } else if (ch >= 'A' && ch <= 'F') {
            digit = static_cast<std::size_t>(ch - 'A' + 10);
        } else {
            return false;
        }
        if (val > (std::numeric_limits<std::size_t>::max() - digit) / 16U) {
            return false;
        }
        val = val * 16U + digit;
    }
    *out = val;
    return true;
}

bool HeaderValueHasToken(const std::string& val, const char* token_lower)
{
    const std::string lower = ToLower(val);
    std::size_t pos = 0;
    while (pos < lower.size()) {
        std::size_t comma = lower.find(',', pos);
        if (comma == std::string::npos) {
            comma = lower.size();
        }
        if (TrimOws(lower.substr(pos, comma - pos)) == token_lower) {
            return true;
        }
        pos = comma + 1;
    }
    return false;
}

HttpReadStatus ReadChunkedBody(int fd, std::string* buf, std::size_t* cursor, Clock::time_point deadline,
                               std::string* out_body, std::string* err_msg)
{
    auto ensure_available = [&](std::size_t min_bytes) -> bool {
        char tmp[4096];
        while (buf->size() - *cursor < min_bytes) {
            const ssize_t n = RecvWithDeadline(fd, tmp, sizeof(tmp), deadline);
            if (n <= 0) {
                return false;
            }
            buf->append(tmp, static_cast<std::size_t>(n));
        }
        return true;
    };

    auto read_crlf_line = [&](std::size_t max_len, std::string* line_out, bool* too_long) -> bool {
        *too_long = false;
        char tmp[4096];
        for (;;) {
            const std::size_t pos = buf->find("\r\n", *cursor);
            if (pos != std::string::npos) {
                const std::size_t line_len = pos - *cursor;
                if (line_len > max_len) {
                    *too_long = true;
                    return false;
                }
                *line_out = buf->substr(*cursor, line_len);
                *cursor = pos + 2;
                return true;
            }
            if (buf->size() - *cursor > max_len + 2U) {
                *too_long = true;
                return false;
            }
            const ssize_t n = RecvWithDeadline(fd, tmp, sizeof(tmp), deadline);
            if (n <= 0) {
                return false;
            }
            buf->append(tmp, static_cast<std::size_t>(n));
        }
    };

    out_body->clear();
    for (;;) {
        // Compact consumed prefix occasionally so buf doesn't grow unboundedly on many small chunks.
        if (*cursor > 65536U) {
            buf->erase(0, *cursor);
            *cursor = 0;
        }
        std::string size_line;
        bool too_long = false;
        if (!read_crlf_line(kMaxChunkLineBytes, &size_line, &too_long)) {
            if (too_long) {
                *err_msg = "chunk size line too long";
                return HttpReadStatus::kBadRequest;
            }
            return HttpReadStatus::kClosedOrTimeout;
        }
        const std::size_t semi = size_line.find(';');
        const std::string size_hex = (semi == std::string::npos) ? size_line : size_line.substr(0, semi);
        std::size_t chunk_size = 0;
        if (!ParseStrictHexSize(size_hex, &chunk_size)) {
            *err_msg = "invalid chunk size";
            return HttpReadStatus::kBadRequest;
        }
        if (chunk_size == 0) {
            // Read optional trailer headers until empty line ("\r\n").
            std::size_t trailer_bytes = 0;
            for (;;) {
                std::string trailer_line;
                bool tr_too_long = false;
                if (!read_crlf_line(kMaxTrailerBytes, &trailer_line, &tr_too_long)) {
                    if (tr_too_long) {
                        *err_msg = "chunk trailer too large";
                        return HttpReadStatus::kBadRequest;
                    }
                    return HttpReadStatus::kClosedOrTimeout;
                }
                if (trailer_line.empty()) {
                    return HttpReadStatus::kOk;
                }
                trailer_bytes += trailer_line.size() + 2U;
                if (trailer_bytes > kMaxTrailerBytes) {
                    *err_msg = "chunk trailer too large";
                    return HttpReadStatus::kBadRequest;
                }
            }
        }
        if (chunk_size > kMaxBodyBytes || out_body->size() > kMaxBodyBytes - chunk_size) {
            *err_msg = "request body exceeds 64 MiB limit";
            return HttpReadStatus::kPayloadTooLarge;
        }
        if (!ensure_available(chunk_size + 2U)) {
            return HttpReadStatus::kClosedOrTimeout;
        }
        if ((*buf)[*cursor + chunk_size] != '\r' || (*buf)[*cursor + chunk_size + 1] != '\n') {
            *err_msg = "malformed chunk terminator";
            return HttpReadStatus::kBadRequest;
        }
        out_body->append(*buf, *cursor, chunk_size);
        *cursor += chunk_size + 2U;
    }
}

HttpReadStatus ReadHttpRequest(int fd, HttpRequest* req, std::string* err_msg)
{
    const auto deadline = Clock::now() + std::chrono::milliseconds(kClientReadTimeoutMs);

    std::string buf;
    buf.reserve(4096);
    std::size_t header_end = std::string::npos;
    char tmp[4096];
    while (header_end == std::string::npos) {
        const ssize_t n = RecvWithDeadline(fd, tmp, sizeof(tmp), deadline);
        if (n <= 0) {
            return HttpReadStatus::kClosedOrTimeout;
        }
        buf.append(tmp, static_cast<std::size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (header_end == std::string::npos && buf.size() > kMaxHeaderBytes) {
            *err_msg = "request headers too large";
            return HttpReadStatus::kHeaderTooLarge;
        }
        if (header_end != std::string::npos && header_end > kMaxHeaderBytes) {
            *err_msg = "request headers too large";
            return HttpReadStatus::kHeaderTooLarge;
        }
    }

    const std::string header_block = buf.substr(0, header_end);
    const std::size_t first_crlf = header_block.find("\r\n");
    const std::string req_line = (first_crlf == std::string::npos) ? header_block : header_block.substr(0, first_crlf);
    std::istringstream rl(req_line);
    std::string target;
    if (!(rl >> req->method >> target) || req->method.empty() || target.empty()) {
        *err_msg = "malformed HTTP request line";
        return HttpReadStatus::kBadRequest;
    }
    const std::size_t qpos = target.find('?');
    req->path = (qpos == std::string::npos) ? target : target.substr(0, qpos);

    bool has_content_length = false;
    std::size_t content_len = 0;
    bool is_chunked = false;
    bool expect_100_continue = false;

    if (first_crlf != std::string::npos) {
        std::istringstream hs(header_block.substr(first_crlf + 2));
        std::string line;
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos) {
                *err_msg = "malformed HTTP header";
                return HttpReadStatus::kBadRequest;
            }
            const std::string name = ToLower(TrimOws(line.substr(0, colon)));
            const std::string value = TrimOws(line.substr(colon + 1));
            if (name == "origin") {
                req->origin = value;
            } else if (name == "authorization") {
                req->authorization = value;
            } else if (name == "expect") {
                if (HeaderValueHasToken(value, "100-continue")) {
                    expect_100_continue = true;
                }
            } else if (name == "transfer-encoding") {
                if (HeaderValueHasToken(value, "chunked")) {
                    is_chunked = true;
                }
            } else if (name == "content-length") {
                std::size_t parsed_len = 0;
                if (!ParseStrictDecimalSize(value, &parsed_len)) {
                    *err_msg = "invalid Content-Length header";
                    return HttpReadStatus::kBadRequest;
                }
                if (has_content_length && parsed_len != content_len) {
                    *err_msg = "conflicting Content-Length headers";
                    return HttpReadStatus::kBadRequest;
                }
                has_content_length = true;
                content_len = parsed_len;
            }
        }
    }

    if (!is_chunked && has_content_length && content_len > kMaxBodyBytes) {
        *err_msg = "request body exceeds 64 MiB limit";
        return HttpReadStatus::kPayloadTooLarge;
    }

    if (expect_100_continue) {
        if (!SendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
            return HttpReadStatus::kClosedOrTimeout;
        }
    }

    std::size_t body_cursor = header_end + 4U;
    if (is_chunked) {
        return ReadChunkedBody(fd, &buf, &body_cursor, deadline, &req->body, err_msg);
    }

    if (!has_content_length || content_len == 0) {
        req->body.clear();
        return HttpReadStatus::kOk;
    }

    req->body.assign(buf, body_cursor, std::min(content_len, buf.size() - body_cursor));
    req->body.reserve(content_len);
    while (req->body.size() < content_len) {
        const std::size_t need = std::min<std::size_t>(sizeof(tmp), content_len - req->body.size());
        const ssize_t n = RecvWithDeadline(fd, tmp, need, deadline);
        if (n <= 0) {
            return HttpReadStatus::kClosedOrTimeout;
        }
        req->body.append(tmp, static_cast<std::size_t>(n));
    }
    return HttpReadStatus::kOk;
}

// ── Type-safe JSON helpers (null -> default/unset, wrong type -> clean 400 error) ──

bool JsonGetOptionalBool(const Json& obj, const char* key, bool default_val, bool* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = default_val;
        return true;
    }
    if (obj[key].is_boolean()) {
        *out = obj[key].get<bool>();
        return true;
    }
    *err = std::string("field '") + key + "' must be a boolean";
    return false;
}

bool JsonGetOptionalDouble(const Json& obj, const char* key, double default_val, double* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = default_val;
        return true;
    }
    if (obj[key].is_number()) {
        const double v = obj[key].get<double>();
        if (std::isfinite(v)) {
            *out = v;
            return true;
        }
    }
    *err = std::string("field '") + key + "' must be a finite number";
    return false;
}

bool JsonGetOptionalInt(const Json& obj, const char* key, int default_val, int* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = default_val;
        return true;
    }
    const auto& v = obj[key];
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u <= static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            *out = static_cast<int>(u);
            return true;
        }
    } else if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        if (s >= std::numeric_limits<int>::min() && s <= std::numeric_limits<int>::max()) {
            *out = static_cast<int>(s);
            return true;
        }
    } else if (v.is_number_float()) {
        const double d = v.get<double>();
        if (std::isfinite(d) && std::trunc(d) == d && d >= static_cast<double>(std::numeric_limits<int>::min()) &&
            d <= static_cast<double>(std::numeric_limits<int>::max())) {
            *out = static_cast<int>(d);
            return true;
        }
    }
    *err = std::string("field '") + key + "' must be an integer";
    return false;
}

bool JsonGetOptionalUInt64Seed(const Json& obj, const char* key, uint64_t default_val, uint64_t* out, std::string* err)
{
    if (!obj.contains(key) || obj[key].is_null()) {
        *out = default_val;
        return true;
    }
    const auto& v = obj[key];
    if (v.is_number_unsigned()) {
        *out = v.get<uint64_t>();
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        *out = s < 0 ? 0ULL : static_cast<uint64_t>(s);
        return true;
    }
    if (v.is_number_float()) {
        const double d = v.get<double>();
        if (std::isfinite(d) && std::trunc(d) == d) {
            if (d < 0.0) {
                *out = 0ULL;
                return true;
            }
            if (d <= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
                *out = static_cast<uint64_t>(d);
                return true;
            }
        }
    }
    *err = std::string("field '") + key + "' must be an integer";
    return false;
}

enum class VisionEphemeralMode {
    kAuto,
    kResident,
    kEphemeral,
};

struct ServerOptions {
    std::string model_dir = ".";
    std::string resolved_model_dir = ".";
    std::string model_id;
    int port = 11437;
    bool shared = true;
    bool no_think = false;
    bool no_think_explicit = false;
    bool sticky_effort = false;
    double reserve_gib = 2.0;
    double min_turn_mib = 512.0;
    int oom_score_adj = 900;
    bool oom_score_adj_enabled = true;
    std::string meta_json;
    std::string tokenizer_type = "Qwen";
    std::string auth_token;
    std::string vision_dir;
    VisionEphemeralMode vision_ephemeral_mode = VisionEphemeralMode::kEphemeral;
    std::size_t vision_cache_entries = 32U;
};

// ── Qwen4 Vision Runtime, Image Decoding & Bit-Exact Preprocessing ──

constexpr std::size_t kMaxImageBytes = 32U * 1024U * 1024U; // 32 MiB decoded / file cap
constexpr int kMaxImageDim = 16384;
constexpr uint64_t kMaxImagePixels = 64ULL * 1024ULL * 1024ULL;
constexpr double kVisionEphemeralThresholdMiB = 1600.0;
constexpr int kQwen4PatchSize = 16;
constexpr std::size_t kQwen4PatchFlat = 3U * 2U * 16U * 16U;                 // 1536
constexpr std::size_t kQwen4PatchBytes = kQwen4PatchFlat * sizeof(uint16_t); // 3072
constexpr std::size_t kMiniCpmVisionInputBytes = 2775168U;                   // 6-input MiniCPM-V-4.7 ViT total bytes
constexpr int kBicubicCoeffScale = 1 << 22;
constexpr std::size_t kVisionCacheMaxBytes = 128U * 1024U * 1024U; // 128 MiB cap
constexpr int kQwen4SmartResizeFactor = 32;
[[maybe_unused]] constexpr int64_t kQwen4SmartResizeMinPixels = 65536LL;
[[maybe_unused]] constexpr int64_t kQwen4SmartResizeMaxPixels = 16777216LL;

// ── Self-Contained FIPS 180-4 SHA-256 ──

using Sha256Digest = std::array<uint8_t, 32>;

class Sha256Hasher {
public:
    Sha256Hasher() { Reset(); }

    void Reset()
    {
        state_[0] = 0x6a09e667U;
        state_[1] = 0xbb67ae85U;
        state_[2] = 0x3c6ef372U;
        state_[3] = 0xa54ff53aU;
        state_[4] = 0x510e527fU;
        state_[5] = 0x9b05688cU;
        state_[6] = 0x1f83d9abU;
        state_[7] = 0x5be0cd19U;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void Update(const void* data, std::size_t len)
    {
        const auto* bytes = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);
        std::size_t offset = 0;
        if (buf_len_ > 0) {
            const std::size_t take = std::min<std::size_t>(64U - buf_len_, len);
            std::memcpy(buf_ + buf_len_, bytes, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64U) {
                Transform(buf_);
                buf_len_ = 0;
            }
        }
        while (offset + 64U <= len) {
            Transform(bytes + offset);
            offset += 64U;
        }
        if (offset < len) {
            const std::size_t rem = len - offset;
            std::memcpy(buf_, bytes + offset, rem);
            buf_len_ = rem;
        }
    }

    void UpdateU32LE(uint32_t v)
    {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFU),
            static_cast<uint8_t>((v >> 8U) & 0xFFU),
            static_cast<uint8_t>((v >> 16U) & 0xFFU),
            static_cast<uint8_t>((v >> 24U) & 0xFFU),
        };
        Update(b, sizeof(b));
    }

    void UpdateU64LE(uint64_t v)
    {
        const uint8_t b[8] = {
            static_cast<uint8_t>(v & 0xFFU),          static_cast<uint8_t>((v >> 8U) & 0xFFU),
            static_cast<uint8_t>((v >> 16U) & 0xFFU), static_cast<uint8_t>((v >> 24U) & 0xFFU),
            static_cast<uint8_t>((v >> 32U) & 0xFFU), static_cast<uint8_t>((v >> 40U) & 0xFFU),
            static_cast<uint8_t>((v >> 48U) & 0xFFU), static_cast<uint8_t>((v >> 56U) & 0xFFU),
        };
        Update(b, sizeof(b));
    }

    Sha256Digest Final()
    {
        const uint64_t total_bits = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80U;
        if (buf_len_ > 56U) {
            std::memset(buf_ + buf_len_, 0, 64U - buf_len_);
            Transform(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56U - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> static_cast<unsigned>(56 - i * 8)) & 0xFFU);
        }
        Transform(buf_);

        Sha256Digest out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<std::size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[i] >> 24U) & 0xFFU);
            out[static_cast<std::size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[i] >> 16U) & 0xFFU);
            out[static_cast<std::size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[i] >> 8U) & 0xFFU);
            out[static_cast<std::size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[i] & 0xFFU);
        }
        return out;
    }

private:
    static uint32_t Rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

    void Transform(const uint8_t block[64])
    {
        static constexpr uint32_t kRound[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24U) | (static_cast<uint32_t>(block[i * 4 + 1]) << 16U) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8U) | static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7U) ^ Rotr(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
            const uint32_t s1 = Rotr(w[i - 2], 17U) ^ Rotr(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = Rotr(e, 6U) ^ Rotr(e, 11U) ^ Rotr(e, 25U);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kRound[i] + w[i];
            const uint32_t s0 = Rotr(a, 2U) ^ Rotr(a, 13U) ^ Rotr(a, 22U);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    std::size_t buf_len_ = 0;
};

Sha256Digest ComputeVisionCacheKey(const uint8_t* raw_image_bytes, std::size_t raw_image_size,
                                   const std::string& manifest_fingerprint, uint32_t out_hidden_size)
{
    Sha256Hasher h;
    static constexpr const char kDomain[] = "qwen4-vis-cache-v1";
    h.Update(kDomain, sizeof(kDomain));
    h.UpdateU64LE(static_cast<uint64_t>(manifest_fingerprint.size()));
    h.Update(manifest_fingerprint.data(), manifest_fingerprint.size());
    h.UpdateU32LE(out_hidden_size);
    h.UpdateU64LE(static_cast<uint64_t>(raw_image_size));
    if (raw_image_bytes != nullptr && raw_image_size > 0) {
        h.Update(raw_image_bytes, raw_image_size);
    }
    return h.Final();
}

// ── Lightweight LRU Visual Feature Cache (keyed by SHA-256 before image decode/ViT) ──

struct CachedVisionFeature {
    int grid_h = 0;
    int grid_w = 0;
    std::vector<uint16_t> features;
};

struct Sha256DigestHash {
    std::size_t operator()(const Sha256Digest& d) const noexcept
    {
        uint64_t v = 0;
        std::memcpy(&v, d.data(), sizeof(v));
        return static_cast<std::size_t>(v);
    }
};

class VisionFeatureCache {
public:
    void Configure(std::size_t max_entries, std::size_t max_bytes)
    {
        max_entries_ = max_entries;
        max_bytes_ = max_bytes;
        EvictIfNeeded();
    }

    void Clear()
    {
        lru_.clear();
        index_.clear();
        total_bytes_ = 0;
    }

    bool Get(const Sha256Digest& key, CachedVisionFeature* out)
    {
        if (max_entries_ == 0 || max_bytes_ == 0) {
            return false;
        }
        auto it = index_.find(key);
        if (it == index_.end()) {
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        if (out != nullptr) {
            *out = it->second->second;
        }
        return true;
    }

    void Put(const Sha256Digest& key, CachedVisionFeature entry)
    {
        if (max_entries_ == 0 || max_bytes_ == 0) {
            return;
        }
        const std::size_t entry_bytes = entry.features.size() * sizeof(uint16_t);
        if (entry_bytes == 0 || entry_bytes > max_bytes_) {
            return;
        }
        auto it = index_.find(key);
        if (it != index_.end()) {
            total_bytes_ -= it->second->second.features.size() * sizeof(uint16_t);
            it->second->second = std::move(entry);
            total_bytes_ += entry_bytes;
            lru_.splice(lru_.begin(), lru_, it->second);
            EvictIfNeeded();
            return;
        }
        lru_.emplace_front(key, std::move(entry));
        index_[key] = lru_.begin();
        total_bytes_ += entry_bytes;
        EvictIfNeeded();
    }

    std::size_t Size() const { return lru_.size(); }
    std::size_t TotalBytes() const { return total_bytes_; }
    std::size_t MaxEntries() const { return max_entries_; }

private:
    void EvictIfNeeded()
    {
        while (!lru_.empty() && (lru_.size() > max_entries_ || total_bytes_ > max_bytes_)) {
            const auto& victim = lru_.back();
            total_bytes_ -= victim.second.features.size() * sizeof(uint16_t);
            index_.erase(victim.first);
            lru_.pop_back();
        }
    }

    using EntryList = std::list<std::pair<Sha256Digest, CachedVisionFeature>>;
    EntryList lru_;
    std::unordered_map<Sha256Digest, EntryList::iterator, Sha256DigestHash> index_;
    std::size_t max_entries_ = 32U;
    std::size_t max_bytes_ = kVisionCacheMaxBytes;
    std::size_t total_bytes_ = 0;
};

// ── Official Qwen4-35B-A3B SmartResize & Multi-Bucket Aspect-Ratio Support ──

struct VisionBucket {
    int grid_h = 24;
    int grid_w = 24;
    uint32_t out_hidden_size = 2048;
    bool meta_loaded = false;
    std::string omc_path;
    std::string weight_dir;
};

int64_t RoundHalfToEven(double x)
{
    const double fl = std::floor(x);
    const double frac = x - fl;
    if (frac < 0.5) {
        return static_cast<int64_t>(fl);
    }
    if (frac > 0.5) {
        return static_cast<int64_t>(fl) + 1LL;
    }
    const int64_t n = static_cast<int64_t>(fl);
    return (n & 1LL) == 0 ? n : (n + 1LL);
}

// Exact match to HuggingFace Qwen2VLImageProcessor.smart_resize(height, width, factor, min_pixels, max_pixels)
bool SmartResizeQwen4(int height, int width, int factor, int64_t min_pixels, int64_t max_pixels, int* h_bar_out,
                      int* w_bar_out)
{
    if (height <= 0 || width <= 0 || factor <= 0 || min_pixels <= 0 || max_pixels < min_pixels) {
        return false;
    }
    const double hi = static_cast<double>(std::max(height, width));
    const double lo = static_cast<double>(std::min(height, width));
    if (hi / lo > 200.0) {
        return false;
    }
    const double dfactor = static_cast<double>(factor);
    int64_t h_bar = RoundHalfToEven(static_cast<double>(height) / dfactor) * static_cast<int64_t>(factor);
    int64_t w_bar = RoundHalfToEven(static_cast<double>(width) / dfactor) * static_cast<int64_t>(factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                                      static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(
            factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / dfactor)) * factor);
        w_bar = std::max<int64_t>(
            factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / dfactor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / dfactor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / dfactor)) * factor;
    }
    *h_bar_out = static_cast<int>(h_bar);
    *w_bar_out = static_cast<int>(w_bar);
    return true;
}

std::size_t SelectVisionBucket(int src_h, int src_w, const std::vector<VisionBucket>& buckets)
{
    if (buckets.size() <= 1U) {
        return 0U;
    }
    int64_t min_bucket_px = std::numeric_limits<int64_t>::max();
    int64_t max_bucket_px = 0;
    for (const auto& b : buckets) {
        const int64_t px = static_cast<int64_t>(b.grid_h) * static_cast<int64_t>(b.grid_w) * 256LL;
        min_bucket_px = std::min(min_bucket_px, px);
        max_bucket_px = std::max(max_bucket_px, px);
    }
    int th = src_h;
    int tw = src_w;
    if (!SmartResizeQwen4(src_h, src_w, kQwen4SmartResizeFactor, min_bucket_px, max_bucket_px, &th, &tw)) {
        th = std::max(1, src_h);
        tw = std::max(1, src_w);
    }
    const double target_aspect = static_cast<double>(tw) / static_cast<double>(th);
    const double target_area = static_cast<double>(tw) * static_cast<double>(th);

    std::size_t best_idx = 0U;
    double best_cost = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        const double bh = static_cast<double>(buckets[i].grid_h);
        const double bw = static_cast<double>(buckets[i].grid_w);
        const double aspect_err = std::abs(std::log((bw / bh) / target_aspect));
        const double area_err = std::abs(std::log((bw * bh * 256.0) / target_area));
        const double cost = 2.0 * aspect_err + 0.5 * area_err;
        if (cost < best_cost) {
            best_cost = cost;
            best_idx = i;
        }
    }
    return best_idx;
}

struct VisionRuntime {
    bool enabled = false;
    bool ephemeral = false;
    std::string vision_dir;
    std::string omc_path;
    std::string weight_dir;
    std::atomic<int> grid_h{24};
    std::atomic<int> grid_w{24};
    uint32_t out_hidden_size = 2048;
    bool meta_loaded = false;
    std::size_t expected_input_bytes = 24U * 24U * kQwen4PatchBytes;
    std::vector<VisionBucket> buckets;
    int primary_bucket_idx = 0;
    std::string manifest_fingerprint;
    CANN_LMEngine_Vision* resident_vision = nullptr;
    int resident_bucket_idx = -1;
    VisionFeatureCache feature_cache;
    std::atomic<std::size_t> cache_entries{0};
    std::atomic<std::size_t> cache_bytes{0};
    std::size_t cache_max_entries = 32U;
    std::mutex meta_mutex;
};

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // width * height * 3 (R, G, B)
};

bool ParseVisionEphemeralMode(const std::string& val, VisionEphemeralMode* out)
{
    const std::string lower = ToLower(val);
    if (lower == "auto") {
        *out = VisionEphemeralMode::kAuto;
        return true;
    }
    if (lower == "0" || lower == "false" || lower == "no" || lower == "resident") {
        *out = VisionEphemeralMode::kResident;
        return true;
    }
    if (lower == "1" || lower == "true" || lower == "yes" || lower == "ephemeral") {
        *out = VisionEphemeralMode::kEphemeral;
        return true;
    }
    std::fprintf(stderr, "Invalid --vision-ephemeral value: %s (expected auto, 0, or 1)\n", val.c_str());
    return false;
}

uint16_t ReadU16LE(const uint8_t* p)
{
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

uint32_t ReadU32LE(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) | (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

int32_t ReadI32LE(const uint8_t* p)
{
    const uint32_t u = ReadU32LE(p);
    int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

int HexDigitValue(char ch)
{
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    if (ch >= 'A' && ch <= 'F') {
        return ch - 'A' + 10;
    }
    return -1;
}

std::string PercentDecodePath(const std::string& raw)
{
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '%' && i + 2 < raw.size()) {
            const int hi = HexDigitValue(raw[i + 1]);
            const int lo = HexDigitValue(raw[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(raw[i]);
    }
    return out;
}

bool DecodeBase64(const std::string& input, std::size_t max_decoded, std::vector<uint8_t>* out, std::string* err)
{
    static const int8_t kDec[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, 62, -1, 63, 52, 53, 54, 55,
        56, 57, 58, 59, 60, 61, -1, -1, -1, -1, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, 63, -1, 26, 27, 28, 29, 30, 31, 32,
        33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    };

    out->clear();
    out->reserve(std::min<std::size_t>(max_decoded, (input.size() / 4U) * 3U + 3U));

    uint32_t acc = 0;
    int bits = 0;
    std::size_t data_chars = 0;
    bool saw_pad = false;
    for (char ch : input) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc == ' ' || uc == '\t' || uc == '\r' || uc == '\n') {
            continue;
        }
        if (uc == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            *err = "invalid base64 data after padding";
            return false;
        }
        const int8_t val = kDec[uc];
        if (val < 0) {
            *err = "invalid base64 character in image data URI";
            return false;
        }
        ++data_chars;
        acc = (acc << 6U) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out->size() >= max_decoded) {
                *err = "decoded base64 image exceeds 32 MiB limit";
                return false;
            }
            out->push_back(static_cast<uint8_t>((acc >> static_cast<uint32_t>(bits)) & 0xFFU));
        }
    }
    if ((data_chars % 4U) == 1U) {
        *err = "truncated base64 image payload";
        return false;
    }
    if (out->empty()) {
        *err = "empty base64 image payload";
        return false;
    }
    return true;
}

bool ReadBinaryFileCapped(const std::string& path, std::size_t max_bytes, std::vector<uint8_t>* out, std::string* err)
{
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        *err = "image file not found or not regular file: " + path;
        return false;
    }
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize == 0) {
        *err = "failed to stat or empty image file: " + path;
        return false;
    }
    if (fsize > max_bytes) {
        *err = "image file exceeds 32 MiB limit: " + path;
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        *err = "failed to open image file: " + path;
        return false;
    }
    out->resize(static_cast<std::size_t>(fsize));
    in.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(fsize));
    if (!in || static_cast<std::size_t>(in.gcount()) != static_cast<std::size_t>(fsize)) {
        *err = "failed to read image file: " + path;
        return false;
    }
    return true;
}

bool LoadImageBytesFromUrl(const std::string& raw_url, std::vector<uint8_t>* out, std::string* err)
{
    const std::string url = TrimOws(raw_url);
    if (url.empty()) {
        *err = "empty image URL";
        return false;
    }
    const std::string lower_prefix = ToLower(url.substr(0, std::min<std::size_t>(url.size(), 16U)));
    if (lower_prefix.compare(0, 5, "data:") == 0) {
        const std::size_t comma = url.find(',');
        if (comma == std::string::npos) {
            *err = "malformed data: URI (missing comma)";
            return false;
        }
        const std::string header = ToLower(url.substr(5, comma - 5));
        if (header.find(";base64") == std::string::npos) {
            *err = "unsupported data: URI encoding (expected ;base64)";
            return false;
        }
        return DecodeBase64(url.substr(comma + 1), kMaxImageBytes, out, err);
    }
    if (lower_prefix.compare(0, 7, "file://") == 0) {
        std::string file_path = url.substr(7);
        if (ToLower(file_path.substr(0, std::min<std::size_t>(file_path.size(), 10U))) == "localhost/") {
            file_path = file_path.substr(9);
        }
        file_path = PercentDecodePath(file_path);
        return ReadBinaryFileCapped(file_path, kMaxImageBytes, out, err);
    }
    if (url[0] == '/') {
        return ReadBinaryFileCapped(url, kMaxImageBytes, out, err);
    }
    *err = "unsupported image URL scheme (expected data:image/...;base64,..., file:///..., or /abs/path)";
    return false;
}

bool ValidateImageDimensions(int width, int height, std::string* err)
{
    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        *err = "invalid image dimensions";
        return false;
    }
    if (static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kMaxImagePixels) {
        *err = "image pixel count exceeds 64M limit";
        return false;
    }
    return true;
}

bool DecodePpmP6(const uint8_t* data, std::size_t size, RgbImage* out, std::string* err)
{
    if (size < 7 || data[0] != 'P' || data[1] != '6') {
        return false;
    }
    std::size_t pos = 2;
    auto is_ws = [](uint8_t c) -> bool {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    auto read_uint_token = [&](int* val_out) -> bool {
        while (pos < size) {
            if (is_ws(data[pos])) {
                ++pos;
            } else if (data[pos] == '#') {
                while (pos < size && data[pos] != '\n') {
                    ++pos;
                }
            } else {
                break;
            }
        }
        if (pos >= size || data[pos] < '0' || data[pos] > '9') {
            return false;
        }
        uint64_t v = 0;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10ULL + static_cast<uint64_t>(data[pos] - '0');
            if (v > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                return false;
            }
            ++pos;
        }
        *val_out = static_cast<int>(v);
        return true;
    };

    int width = 0;
    int height = 0;
    int maxval = 0;
    if (!read_uint_token(&width) || !read_uint_token(&height) || !read_uint_token(&maxval)) {
        *err = "invalid PPM P6 header";
        return false;
    }
    if (!ValidateImageDimensions(width, height, err)) {
        return false;
    }
    if (maxval <= 0 || maxval > 255) {
        *err = "unsupported PPM P6 maxval (expected 1..255)";
        return false;
    }
    while (pos < size && data[pos] == '#') {
        while (pos < size && data[pos] != '\n') {
            ++pos;
        }
    }
    if (pos >= size || !is_ws(data[pos])) {
        *err = "malformed PPM P6 header separator";
        return false;
    }
    if (data[pos] == '\r' && pos + 1 < size && data[pos + 1] == '\n') {
        const std::size_t need = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U;
        if (size - (pos + 2) == need) {
            pos += 2;
        } else {
            pos += 1;
        }
    } else {
        pos += 1;
    }

    const std::size_t need = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U;
    if (size - pos < need) {
        *err = "truncated PPM P6 pixel data";
        return false;
    }
    out->width = width;
    out->height = height;
    out->rgb.resize(need);
    if (maxval == 255) {
        std::memcpy(out->rgb.data(), data + pos, need);
    } else {
        for (std::size_t i = 0; i < need; ++i) {
            out->rgb[i] = static_cast<uint8_t>((static_cast<int>(data[pos + i]) * 255 + maxval / 2) / maxval);
        }
    }
    return true;
}

bool DecodeBmp(const uint8_t* data, std::size_t size, RgbImage* out, std::string* err)
{
    if (size < 54 || data[0] != 'B' || data[1] != 'M') {
        return false;
    }
    const uint32_t pixel_offset = ReadU32LE(data + 10);
    const uint32_t dib_size = ReadU32LE(data + 14);
    if (dib_size < 40U || 14U + dib_size > size) {
        *err = "unsupported or truncated BMP DIB header";
        return false;
    }
    const int32_t raw_w = ReadI32LE(data + 18);
    const int32_t raw_h = ReadI32LE(data + 22);
    const uint16_t planes = ReadU16LE(data + 26);
    const uint16_t bpp = ReadU16LE(data + 28);
    const uint32_t compression = ReadU32LE(data + 30);

    if (planes != 1U || (bpp != 24U && bpp != 32U)) {
        *err = "unsupported BMP format (expected uncompressed 24-bit or 32-bit)";
        return false;
    }
    if (compression != 0U && !(compression == 3U && bpp == 32U)) {
        *err = "unsupported compressed BMP";
        return false;
    }
    const int64_t width64 = static_cast<int64_t>(raw_w);
    const bool top_down = (raw_h < 0);
    const int64_t height64 = top_down ? -static_cast<int64_t>(raw_h) : static_cast<int64_t>(raw_h);
    if (width64 <= 0 || height64 <= 0 || width64 > kMaxImageDim || height64 > kMaxImageDim) {
        *err = "invalid BMP dimensions";
        return false;
    }
    const int width = static_cast<int>(width64);
    const int height = static_cast<int>(height64);
    if (!ValidateImageDimensions(width, height, err)) {
        return false;
    }

    int r_idx = 2;
    int g_idx = 1;
    int b_idx = 0;
    if (compression == 3U && bpp == 32U) {
        const std::size_t mask_off = (dib_size >= 52U) ? 54U : (14U + dib_size);
        if (mask_off + 12U > size) {
            *err = "truncated BMP BI_BITFIELDS masks";
            return false;
        }
        const uint32_t r_mask = ReadU32LE(data + mask_off);
        const uint32_t g_mask = ReadU32LE(data + mask_off + 4U);
        const uint32_t b_mask = ReadU32LE(data + mask_off + 8U);
        auto mask_byte = [](uint32_t m) -> int {
            if (m == 0x000000FFU)
                return 0;
            if (m == 0x0000FF00U)
                return 1;
            if (m == 0x00FF0000U)
                return 2;
            if (m == 0xFF000000U)
                return 3;
            return -1;
        };
        r_idx = mask_byte(r_mask);
        g_idx = mask_byte(g_mask);
        b_idx = mask_byte(b_mask);
        if (r_idx < 0 || g_idx < 0 || b_idx < 0) {
            *err = "unsupported BMP BI_BITFIELDS channel masks";
            return false;
        }
    }

    const uint64_t bpp_bytes = static_cast<uint64_t>(bpp / 8U);
    const uint64_t row_stride = (static_cast<uint64_t>(width) * bpp_bytes + 3ULL) & ~3ULL;
    const uint64_t total_pixel_bytes = row_stride * static_cast<uint64_t>(height);
    if (pixel_offset > size || total_pixel_bytes > static_cast<uint64_t>(size - pixel_offset)) {
        *err = "truncated BMP pixel data";
        return false;
    }

    out->width = width;
    out->height = height;
    out->rgb.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U);
    for (int y = 0; y < height; ++y) {
        const int src_y = top_down ? y : (height - 1 - y);
        const uint8_t* src_row = data + pixel_offset +
                                 static_cast<std::size_t>(src_y) * static_cast<std::size_t>(row_stride);
        uint8_t* dst_row = out->rgb.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) * 3U;
        if (bpp == 24U) {
            for (int x = 0; x < width; ++x) {
                dst_row[x * 3 + 0] = src_row[x * 3 + 2];
                dst_row[x * 3 + 1] = src_row[x * 3 + 1];
                dst_row[x * 3 + 2] = src_row[x * 3 + 0];
            }
        } else {
            for (int x = 0; x < width; ++x) {
                dst_row[x * 3 + 0] = src_row[x * 4 + r_idx];
                dst_row[x * 3 + 1] = src_row[x * 4 + g_idx];
                dst_row[x * 3 + 2] = src_row[x * 4 + b_idx];
            }
        }
    }
    return true;
}

#if !CANN_LM_SERVER_HAS_OHOS_IMAGE_HEADERS
struct OH_ImageSourceNative;
struct OH_DecodingOptions;
struct OH_PixelmapNative;
struct OH_Pixelmap_ImageInfo;
using Image_ErrorCode = int32_t;
constexpr Image_ErrorCode IMAGE_SUCCESS = 0;
constexpr int32_t PIXEL_FORMAT_RGBA_8888 = 3;
constexpr int32_t PIXEL_FORMAT_BGRA_8888 = 4;
constexpr int32_t PIXEL_FORMAT_RGB_888 = 5;
#endif

struct OhosImageApi {
    void* source_lib = nullptr;
    void* pixel_lib = nullptr;
    Image_ErrorCode (*create_from_data)(uint8_t*, size_t, OH_ImageSourceNative**) = nullptr;
    Image_ErrorCode (*create_pixelmap)(OH_ImageSourceNative*, OH_DecodingOptions*, OH_PixelmapNative**) = nullptr;
    Image_ErrorCode (*source_release)(OH_ImageSourceNative*) = nullptr;
    Image_ErrorCode (*options_create)(OH_DecodingOptions**) = nullptr;
    Image_ErrorCode (*options_set_pixel_format)(OH_DecodingOptions*, int32_t) = nullptr;
    Image_ErrorCode (*options_release)(OH_DecodingOptions*) = nullptr;
    Image_ErrorCode (*get_image_info)(OH_PixelmapNative*, OH_Pixelmap_ImageInfo*) = nullptr;
    Image_ErrorCode (*access_pixels)(OH_PixelmapNative*, void**) = nullptr;
    Image_ErrorCode (*unaccess_pixels)(OH_PixelmapNative*) = nullptr;
    Image_ErrorCode (*read_pixels)(OH_PixelmapNative*, uint8_t*, size_t*) = nullptr;
    Image_ErrorCode (*pixelmap_release)(OH_PixelmapNative*) = nullptr;
    Image_ErrorCode (*info_create)(OH_Pixelmap_ImageInfo**) = nullptr;
    Image_ErrorCode (*info_get_width)(OH_Pixelmap_ImageInfo*, uint32_t*) = nullptr;
    Image_ErrorCode (*info_get_height)(OH_Pixelmap_ImageInfo*, uint32_t*) = nullptr;
    Image_ErrorCode (*info_get_row_stride)(OH_Pixelmap_ImageInfo*, uint32_t*) = nullptr;
    Image_ErrorCode (*info_get_pixel_format)(OH_Pixelmap_ImageInfo*, int32_t*) = nullptr;
    Image_ErrorCode (*info_release)(OH_Pixelmap_ImageInfo*) = nullptr;
    bool ok = false;
};

template <typename Fn>
bool ResolveOhosSym(void* lib_a, void* lib_b, const char* name, Fn* out)
{
    void* sym = nullptr;
    if (lib_a != nullptr) {
        sym = ::dlsym(lib_a, name);
    }
    if (sym == nullptr && lib_b != nullptr) {
        sym = ::dlsym(lib_b, name);
    }
    if (sym == nullptr) {
        return false;
    }
    static_assert(sizeof(Fn) == sizeof(void*), "function pointer size mismatch");
    std::memcpy(out, &sym, sizeof(Fn));
    return true;
}

const OhosImageApi& GetOhosImageApi()
{
    static const OhosImageApi api = []() {
        OhosImageApi v{};
        static const char* const kSourceLibs[] = {
            "libimage_source.so",
            "libimage_source.z.so",
            "/system/lib64/libimage_source.so",
            "/system/lib64/ndk/libimage_source.so",
            "/system/lib64/platformsdk/libimage_source.so",
        };
        static const char* const kPixelLibs[] = {
            "libpixelmap.so",
            "libpixelmap.z.so",
            "/system/lib64/libpixelmap.so",
            "/system/lib64/ndk/libpixelmap.so",
            "/system/lib64/platformsdk/libpixelmap.so",
        };
        for (const char* name : kSourceLibs) {
            v.source_lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (v.source_lib != nullptr) {
                break;
            }
        }
        for (const char* name : kPixelLibs) {
            v.pixel_lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (v.pixel_lib != nullptr) {
                break;
            }
        }
        if (v.source_lib == nullptr && v.pixel_lib == nullptr) {
            return v;
        }
        bool ok = true;
        ok = ok &&
             ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_ImageSourceNative_CreateFromData", &v.create_from_data);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_ImageSourceNative_CreatePixelmap", &v.create_pixelmap);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_ImageSourceNative_Release", &v.source_release);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_DecodingOptions_Create", &v.options_create);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_DecodingOptions_SetPixelFormat",
                                  &v.options_set_pixel_format);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_DecodingOptions_Release", &v.options_release);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapNative_GetImageInfo", &v.get_image_info);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapNative_Release", &v.pixelmap_release);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapImageInfo_Create", &v.info_create);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapImageInfo_GetWidth", &v.info_get_width);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapImageInfo_GetHeight", &v.info_get_height);
        ok = ok &&
             ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapImageInfo_GetRowStride", &v.info_get_row_stride);
        ok = ok &&
             ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapImageInfo_GetPixelFormat", &v.info_get_pixel_format);
        ok = ok && ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapImageInfo_Release", &v.info_release);
        const bool has_access = ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapNative_AccessPixels",
                                               &v.access_pixels) &&
                                ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapNative_UnaccessPixels",
                                               &v.unaccess_pixels);
        const bool has_read = ResolveOhosSym(v.source_lib, v.pixel_lib, "OH_PixelmapNative_ReadPixels", &v.read_pixels);
        v.ok = ok && (has_access || has_read);
        return v;
    }();
    return api;
}

void CopyDecodedPixelsToRgb(const uint8_t* raw, uint32_t width, uint32_t height, std::size_t row_stride, int32_t format,
                            RgbImage* out)
{
    out->width = static_cast<int>(width);
    out->height = static_cast<int>(height);
    out->rgb.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3U);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src = raw + static_cast<std::size_t>(y) * row_stride;
        uint8_t* dst = out->rgb.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) * 3U;
        if (format == PIXEL_FORMAT_RGB_888) {
            std::memcpy(dst, src, static_cast<std::size_t>(width) * 3U);
        } else if (format == PIXEL_FORMAT_BGRA_8888) {
            for (uint32_t x = 0; x < width; ++x) {
                dst[x * 3 + 0] = src[x * 4 + 2];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 0];
            }
        } else {
            for (uint32_t x = 0; x < width; ++x) {
                dst[x * 3 + 0] = src[x * 4 + 0];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 2];
            }
        }
    }
}

bool DecodeOhosImage(const uint8_t* data, std::size_t size, RgbImage* out, std::string* err)
{
    const OhosImageApi& api = GetOhosImageApi();
    if (!api.ok) {
        *err = "unsupported image format (only PPM P6 and 24/32-bit BMP available without OHOS libimage_source.so)";
        return false;
    }
    std::vector<uint8_t> mutable_copy(data, data + size);
    OH_ImageSourceNative* source = nullptr;
    Image_ErrorCode st = api.create_from_data(mutable_copy.data(), mutable_copy.size(), &source);
    if (st != IMAGE_SUCCESS || source == nullptr) {
        *err = "OH_ImageSourceNative_CreateFromData failed (code=" + std::to_string(st) + ")";
        return false;
    }
    OH_DecodingOptions* opts = nullptr;
    api.options_create(&opts);
    if (opts != nullptr) {
        api.options_set_pixel_format(opts, PIXEL_FORMAT_RGBA_8888);
    }
    OH_PixelmapNative* pixelmap = nullptr;
    st = api.create_pixelmap(source, opts, &pixelmap);
    if (opts != nullptr) {
        api.options_release(opts);
    }
    api.source_release(source);
    if (st != IMAGE_SUCCESS || pixelmap == nullptr) {
        *err = "OH_ImageSourceNative_CreatePixelmap failed (code=" + std::to_string(st) + ")";
        return false;
    }

    OH_Pixelmap_ImageInfo* info = nullptr;
    if (api.info_create(&info) != IMAGE_SUCCESS || info == nullptr) {
        api.pixelmap_release(pixelmap);
        *err = "OH_PixelmapImageInfo_Create failed";
        return false;
    }
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    int32_t format = 0;
    const Image_ErrorCode info_st = api.get_image_info(pixelmap, info);
    if (info_st == IMAGE_SUCCESS) {
        api.info_get_width(info, &width);
        api.info_get_height(info, &height);
        api.info_get_row_stride(info, &stride);
        api.info_get_pixel_format(info, &format);
    }
    api.info_release(info);

    if (info_st != IMAGE_SUCCESS || !ValidateImageDimensions(static_cast<int>(width), static_cast<int>(height), err)) {
        api.pixelmap_release(pixelmap);
        if (err->empty()) {
            *err = "OH_PixelmapNative_GetImageInfo failed";
        }
        return false;
    }
    const uint32_t bpp = (format == PIXEL_FORMAT_RGB_888) ?
                             3U :
                             ((format == PIXEL_FORMAT_RGBA_8888 || format == PIXEL_FORMAT_BGRA_8888) ? 4U : 0U);
    if (bpp == 0U) {
        api.pixelmap_release(pixelmap);
        *err = "unsupported OHOS pixel format: " + std::to_string(format);
        return false;
    }
    const std::size_t min_stride = static_cast<std::size_t>(width) * bpp;
    const std::size_t row_stride = (stride >= min_stride) ? static_cast<std::size_t>(stride) : min_stride;

    bool decoded_ok = false;
    if (api.access_pixels != nullptr && api.unaccess_pixels != nullptr) {
        void* addr = nullptr;
        if (api.access_pixels(pixelmap, &addr) == IMAGE_SUCCESS && addr != nullptr) {
            CopyDecodedPixelsToRgb(static_cast<const uint8_t*>(addr), width, height, row_stride, format, out);
            api.unaccess_pixels(pixelmap);
            decoded_ok = true;
        }
    }
    if (!decoded_ok && api.read_pixels != nullptr) {
        std::vector<uint8_t> raw(row_stride * static_cast<std::size_t>(height) + 64U);
        std::size_t buf_size = raw.size();
        if (api.read_pixels(pixelmap, raw.data(), &buf_size) == IMAGE_SUCCESS) {
            CopyDecodedPixelsToRgb(raw.data(), width, height, row_stride, format, out);
            decoded_ok = true;
        }
    }
    api.pixelmap_release(pixelmap);
    if (!decoded_ok) {
        *err = "OHOS pixelmap pixel extraction failed";
        return false;
    }
    return true;
}

bool DecodeImageBytes(const uint8_t* data, std::size_t size, RgbImage* out, std::string* err)
{
    if (data == nullptr || size < 2) {
        *err = "empty or truncated image buffer";
        return false;
    }
    if (data[0] == 'P' && data[1] == '6') {
        return DecodePpmP6(data, size, out, err);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return DecodeBmp(data, size, out, err);
    }
    return DecodeOhosImage(data, size, out, err);
}

// ── Exact separable Catmull-Rom bicubic (bit-exact to PIL Image.Resampling.BICUBIC) ──

double CatmullRomWeight(double distance)
{
    const double x = std::abs(distance);
    if (x < 1.0) {
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    }
    if (x < 2.0) {
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    }
    return 0.0;
}

struct BicubicFilter {
    int first = 0;
    std::vector<int64_t> weights;
};

BicubicFilter MakeBicubicFilter(int input_size, int output_size, int pos)
{
    const double scale = static_cast<double>(input_size) / static_cast<double>(output_size);
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double center = (static_cast<double>(pos) + 0.5) * scale;
    const int first = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(input_size, static_cast<int>(center + support + 0.5));

    std::vector<double> ws;
    ws.reserve(static_cast<std::size_t>(std::max(0, end - first)));
    double sum = 0.0;
    for (int px = first; px < end; ++px) {
        const double w = CatmullRomWeight((static_cast<double>(px) - center + 0.5) / filter_scale);
        ws.push_back(w);
        sum += w;
    }
    BicubicFilter filt{};
    filt.first = first;
    filt.weights.reserve(ws.size());
    if (sum == 0.0) {
        filt.weights.push_back(kBicubicCoeffScale);
        return filt;
    }
    for (double w : ws) {
        filt.weights.push_back(static_cast<int64_t>(std::llround((w / sum) * static_cast<double>(kBicubicCoeffScale))));
    }
    return filt;
}

RgbImage ResizeRgbAxis(const RgbImage& src, int output_size, bool horizontal)
{
    const int input_size = horizontal ? src.width : src.height;
    if (input_size == output_size) {
        return src;
    }
    const int lines = horizontal ? src.height : src.width;
    const std::size_t in_step = horizontal ? 3U : static_cast<std::size_t>(src.width) * 3U;
    const std::size_t out_step = horizontal ? 3U : static_cast<std::size_t>(src.width) * 3U;
    const std::size_t in_line = horizontal ? static_cast<std::size_t>(src.width) * 3U : 3U;
    const std::size_t out_line = horizontal ? static_cast<std::size_t>(output_size) * 3U : 3U;

    RgbImage dst{};
    dst.width = horizontal ? output_size : src.width;
    dst.height = horizontal ? src.height : output_size;
    dst.rgb.resize(static_cast<std::size_t>(dst.width) * static_cast<std::size_t>(dst.height) * 3U);

    for (int pos = 0; pos < output_size; ++pos) {
        const BicubicFilter filt = MakeBicubicFilter(input_size, output_size, pos);
        const std::size_t taps = filt.weights.size();
        for (int line = 0; line < lines; ++line) {
            const uint8_t* src_base = src.rgb.data() + static_cast<std::size_t>(line) * in_line;
            uint8_t* dst_px = dst.rgb.data() + static_cast<std::size_t>(line) * out_line +
                              static_cast<std::size_t>(pos) * out_step;
            for (std::size_t c = 0; c < 3U; ++c) {
                int64_t acc = kBicubicCoeffScale / 2;
                for (std::size_t k = 0; k < taps; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(filt.first + static_cast<int>(k));
                    acc += filt.weights[k] * static_cast<int64_t>(src_base[idx * in_step + c]);
                }
                const int64_t shifted = acc >> 22;
                dst_px[c] = static_cast<uint8_t>(std::clamp<int64_t>(shifted, 0, 255));
            }
        }
    }
    return dst;
}

RgbImage ResizeRgbBicubic(const RgbImage& src, int dst_w, int dst_h)
{
    return ResizeRgbAxis(ResizeRgbAxis(src, dst_w, true), dst_h, false);
}

// IEEE-754 FP32 -> FP16 round-to-nearest-even
uint16_t Fp32ToFp16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const int32_t exponent = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127;
    const uint32_t mantissa = bits & 0x7FFFFFU;

    if (exponent == 128) {
        return (mantissa != 0U) ? static_cast<uint16_t>(sign | 0x7E00U) : static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent > 15) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent < -14) {
        if (exponent < -25) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t m = mantissa | 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(-1 - exponent);
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1U << shift) - 1U);
        const uint32_t halfway = 1U << (shift - 1U);
        if (rem > halfway || (rem == halfway && (half & 1U) != 0U)) {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(exponent + 15) << 10U) | (mantissa >> 13U);
    const uint32_t rem = mantissa & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0U)) {
        ++half;
    }
    return static_cast<uint16_t>(sign | half);
}

// Exact Qwen4 patch packing: [grid_h/2, grid_w/2, 2, 2, C=3, T=2, 16, 16] -> [grid_h*grid_w, 1536] FP16
bool PackQwen4Patches(const RgbImage& src, int grid_h, int grid_w, std::vector<uint16_t>* out_fp16, std::string* err)
{
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        *err = "invalid Qwen4 vision grid (must be positive even integers)";
        return false;
    }
    if (src.width <= 0 || src.height <= 0 ||
        src.rgb.size() != static_cast<std::size_t>(src.width) * static_cast<std::size_t>(src.height) * 3U) {
        *err = "invalid decoded RGB image buffer";
        return false;
    }
    const int dst_w = grid_w * kQwen4PatchSize;
    const int dst_h = grid_h * kQwen4PatchSize;
    const RgbImage resized = ResizeRgbBicubic(src, dst_w, dst_h);

    static const std::array<uint16_t, 256> kNormFp16Lut = []() {
        std::array<uint16_t, 256> lut{};
        for (int v = 0; v < 256; ++v) {
            const float norm = static_cast<float>(v) * (1.0f / 127.5f) - 1.0f;
            lut[static_cast<std::size_t>(v)] = Fp32ToFp16(norm);
        }
        return lut;
    }();

    const std::size_t num_patches = static_cast<std::size_t>(grid_h) * static_cast<std::size_t>(grid_w);
    out_fp16->resize(num_patches * kQwen4PatchFlat);

    std::size_t patch_idx = 0;
    const int merge_h = grid_h / 2;
    const int merge_w = grid_w / 2;
    for (int mh = 0; mh < merge_h; ++mh) {
        for (int mw = 0; mw < merge_w; ++mw) {
            for (int bh = 0; bh < 2; ++bh) {
                for (int bw = 0; bw < 2; ++bw) {
                    const int py = mh * 2 + bh;
                    const int px = mw * 2 + bw;
                    uint16_t* patch_dst = out_fp16->data() + patch_idx * kQwen4PatchFlat;
                    for (int c = 0; c < 3; ++c) {
                        uint16_t* t0_dst = patch_dst + static_cast<std::size_t>(c) * 2U * 256U;
                        uint16_t* t1_dst = t0_dst + 256U;
                        for (int ph = 0; ph < 16; ++ph) {
                            const std::size_t row_off = (static_cast<std::size_t>(py * 16 + ph) *
                                                             static_cast<std::size_t>(dst_w) +
                                                         static_cast<std::size_t>(px * 16)) *
                                                            3U +
                                                        static_cast<std::size_t>(c);
                            uint16_t* row_dst = t0_dst + static_cast<std::size_t>(ph) * 16U;
                            for (int pw = 0; pw < 16; ++pw) {
                                row_dst[pw] = kNormFp16Lut[resized.rgb[row_off + static_cast<std::size_t>(pw) * 3U]];
                            }
                        }
                        std::memcpy(t1_dst, t0_dst, 256U * sizeof(uint16_t));
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return true;
}

bool ParseVisionMetaJson(const std::string& meta_path, int* grid_h, int* grid_w, uint32_t* out_hidden)
{
    std::string text;
    if (!ReadFileToString(meta_path, &text)) {
        return false;
    }
    try {
        const Json meta = Json::parse(text);
        if (!meta.is_object()) {
            return false;
        }
        bool loaded_grid = false;
        if (meta.contains("grid_h") && meta["grid_h"].is_number_integer() && meta.contains("grid_w") &&
            meta["grid_w"].is_number_integer()) {
            const int gh = meta["grid_h"].get<int>();
            const int gw = meta["grid_w"].get<int>();
            if (gh > 0 && gw > 0 && (gh % 2) == 0 && (gw % 2) == 0) {
                *grid_h = gh;
                *grid_w = gw;
                loaded_grid = true;
            }
        }
        if (meta.contains("out_hidden_size") && meta["out_hidden_size"].is_number_integer()) {
            const int hs = meta["out_hidden_size"].get<int>();
            if (hs > 0) {
                *out_hidden = static_cast<uint32_t>(hs);
            }
        } else if (meta.contains("output_shape") && meta["output_shape"].is_array() &&
                   meta["output_shape"].size() >= 2 && meta["output_shape"][1].is_number_integer()) {
            const int hs = meta["output_shape"][1].get<int>();
            if (hs > 0) {
                *out_hidden = static_cast<uint32_t>(hs);
            }
        }
        return loaded_grid;
    } catch (const std::exception&) {
        return false;
    }
}

bool ResolveGridFromInputBytes(std::size_t in_bytes, bool meta_loaded, int* grid_h, int* grid_w, std::string* err)
{
    if (in_bytes == 0 || in_bytes == kMiniCpmVisionInputBytes || (in_bytes % kQwen4PatchBytes) != 0) {
        *err = "unsupported ViT input_bytes=" + std::to_string(in_bytes) +
               " (expected Qwen4 1-input FP16 patches multiple of 3072)";
        return false;
    }
    const std::size_t num_patches = in_bytes / kQwen4PatchBytes;
    if (meta_loaded && *grid_h > 0 && *grid_w > 0 && (*grid_h % 2) == 0 && (*grid_w % 2) == 0 &&
        static_cast<std::size_t>(*grid_h) * static_cast<std::size_t>(*grid_w) == num_patches) {
        return true;
    }
    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(num_patches))));
    if (side <= 0 || (side % 2) != 0 ||
        static_cast<std::size_t>(side) * static_cast<std::size_t>(side) != num_patches) {
        *err = "cannot infer even square grid from ViT num_patches=" + std::to_string(num_patches) +
               " (provide vision_meta.json with grid_h/grid_w)";
        return false;
    }
    *grid_h = side;
    *grid_w = side;
    return true;
}

std::string ResolveVisionWeightDir(const std::string& vision_dir)
{
    std::error_code ec;
    const std::string candidates[] = {
        vision_dir + "/weight",
        vision_dir + "/vision_weight",
        vision_dir + "/vision-weight",
        vision_dir + "/vision/weight",
        vision_dir,
    };
    for (const std::string& cand : candidates) {
        if (std::filesystem::is_directory(cand, ec)) {
            if (DirWeightBytes(cand) > 0 || cand == vision_dir) {
                return cand;
            }
        }
    }
    return vision_dir;
}

bool ParseSiblingBucketFilename(const std::string& filename, int* grid_h_out, int* grid_w_out)
{
    static constexpr const char kPrefix[] = "vision_";
    static constexpr const char kSuffix[] = ".omc";
    static constexpr std::size_t kPrefLen = sizeof(kPrefix) - 1;
    static constexpr std::size_t kSuffLen = sizeof(kSuffix) - 1;
    if (filename.size() <= kPrefLen + kSuffLen + 2U) {
        return false;
    }
    if (filename.compare(0, kPrefLen, kPrefix) != 0 ||
        filename.compare(filename.size() - kSuffLen, kSuffLen, kSuffix) != 0) {
        return false;
    }
    const std::string mid = filename.substr(kPrefLen, filename.size() - kPrefLen - kSuffLen);
    const std::size_t xpos = mid.find('x');
    if (xpos == std::string::npos || xpos == 0 || xpos + 1 >= mid.size() ||
        mid.find('x', xpos + 1) != std::string::npos) {
        return false;
    }
    std::size_t gh_u = 0;
    std::size_t gw_u = 0;
    if (!ParseStrictDecimalSize(mid.substr(0, xpos), &gh_u) || !ParseStrictDecimalSize(mid.substr(xpos + 1), &gw_u)) {
        return false;
    }
    if (gh_u == 0 || gw_u == 0 || gh_u > 1024U || gw_u > 1024U) {
        return false;
    }
    const int gh = static_cast<int>(gh_u);
    const int gw = static_cast<int>(gw_u);
    if ((gh % 2) != 0 || (gw % 2) != 0 || ((gh * gw) % 64) != 0) {
        return false;
    }
    *grid_h_out = gh;
    *grid_w_out = gw;
    return true;
}

std::string ResolveBucketWeightDir(const std::string& vision_dir, int grid_h, int grid_w,
                                   const std::string& shared_weight_dir)
{
    std::error_code ec;
    const std::string tag = std::to_string(grid_h) + "x" + std::to_string(grid_w);
    const std::string cand = vision_dir + "/weight_" + tag;
    if (std::filesystem::is_directory(cand, ec)) {
        return cand;
    }
    return shared_weight_dir;
}

std::string BuildVisionManifestFingerprint(const std::string& vision_dir, const std::vector<VisionBucket>& buckets)
{
    std::ostringstream ss;
    std::error_code ec;
    const auto canon_dir = std::filesystem::weakly_canonical(vision_dir, ec);
    ss << "dir=" << ((ec || canon_dir.empty()) ? vision_dir : canon_dir.string()) << ";";
    for (const auto& b : buckets) {
        const uint64_t sz = FileSizeOrZero(b.omc_path);
        int64_t mtime_ns = 0;
        const auto ftime = std::filesystem::last_write_time(b.omc_path, ec);
        if (!ec) {
            mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(ftime.time_since_epoch()).count();
        }
        ss << "b=" << b.grid_h << "x" << b.grid_w << ":" << b.omc_path << ":" << sz << ":" << mtime_ns << ":"
           << b.weight_dir << ":" << b.out_hidden_size << ";";
    }
    return ss.str();
}

void DiscoverVisionBuckets(const std::string& vis_dir, const std::string& primary_omc,
                           const std::string& shared_weight_dir, int primary_gh, int primary_gw,
                           uint32_t primary_hidden, bool primary_meta_loaded, std::vector<VisionBucket>* buckets_out,
                           int* primary_idx_out)
{
    buckets_out->clear();
    VisionBucket primary{};
    primary.grid_h = primary_gh;
    primary.grid_w = primary_gw;
    primary.out_hidden_size = primary_hidden;
    primary.meta_loaded = primary_meta_loaded;
    primary.omc_path = primary_omc;
    primary.weight_dir = shared_weight_dir;
    buckets_out->push_back(primary);

    std::error_code ec;
    if (std::filesystem::is_directory(vis_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(vis_dir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::string fname = entry.path().filename().string();
            int sgh = 0;
            int sgw = 0;
            if (!ParseSiblingBucketFilename(fname, &sgh, &sgw)) {
                continue;
            }
            bool dup = false;
            for (const auto& existing : *buckets_out) {
                if (existing.grid_h == sgh && existing.grid_w == sgw) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            VisionBucket b{};
            b.grid_h = sgh;
            b.grid_w = sgw;
            b.out_hidden_size = primary_hidden;
            b.omc_path = entry.path().string();
            b.weight_dir = ResolveBucketWeightDir(vis_dir, sgh, sgw, shared_weight_dir);
            const std::string bucket_meta = vis_dir + "/vision_" + std::to_string(sgh) + "x" + std::to_string(sgw) +
                                            "_meta.json";
            int meta_gh = sgh;
            int meta_gw = sgw;
            if (ParseVisionMetaJson(bucket_meta, &meta_gh, &meta_gw, &b.out_hidden_size)) {
                b.grid_h = meta_gh;
                b.grid_w = meta_gw;
                b.meta_loaded = true;
            } else {
                b.meta_loaded = true; // explicit HxW in filename
            }
            buckets_out->push_back(std::move(b));
        }
    }

    std::sort(buckets_out->begin(), buckets_out->end(), [](const VisionBucket& a, const VisionBucket& b) {
        const int area_a = a.grid_h * a.grid_w;
        const int area_b = b.grid_h * b.grid_w;
        if (area_a != area_b) {
            return area_a < area_b;
        }
        if (a.grid_h != b.grid_h) {
            return a.grid_h < b.grid_h;
        }
        return a.grid_w < b.grid_w;
    });

    *primary_idx_out = 0;
    for (std::size_t i = 0; i < buckets_out->size(); ++i) {
        if ((*buckets_out)[i].omc_path == primary_omc) {
            *primary_idx_out = static_cast<int>(i);
            break;
        }
    }
}

void InitServerVision(const ServerOptions& opts, VisionRuntime* rt)
{
    rt->enabled = false;
    rt->ephemeral = false;
    rt->vision_dir.clear();
    rt->omc_path.clear();
    rt->weight_dir.clear();
    rt->grid_h.store(24, std::memory_order_relaxed);
    rt->grid_w.store(24, std::memory_order_relaxed);
    rt->out_hidden_size = 2048;
    rt->meta_loaded = false;
    rt->expected_input_bytes = 24U * 24U * kQwen4PatchBytes;
    rt->buckets.clear();
    rt->primary_bucket_idx = 0;
    rt->manifest_fingerprint.clear();
    rt->resident_vision = nullptr;
    rt->resident_bucket_idx = -1;
    rt->feature_cache.Clear();
    rt->cache_max_entries = opts.vision_cache_entries;
    rt->feature_cache.Configure(opts.vision_cache_entries, kVisionCacheMaxBytes);
    rt->cache_entries.store(0, std::memory_order_relaxed);
    rt->cache_bytes.store(0, std::memory_order_relaxed);

    std::error_code ec;
    std::string vis_dir = opts.vision_dir;
    std::string omc_path;

    if (!vis_dir.empty()) {
        if (std::filesystem::is_regular_file(vis_dir, ec)) {
            omc_path = vis_dir;
            vis_dir = std::filesystem::path(vis_dir).parent_path().string();
            if (vis_dir.empty()) {
                vis_dir = ".";
            }
        } else {
            const std::string cand = vis_dir + "/vision.omc";
            if (FileSizeOrZero(cand) > 0) {
                omc_path = cand;
            } else if (FileSizeOrZero(vis_dir + "/model.omc") > 0) {
                omc_path = vis_dir + "/model.omc";
            }
        }
        if (omc_path.empty()) {
            std::fprintf(stderr, "WARN: --vision-dir=%s has no vision.omc; vision disabled\n", opts.vision_dir.c_str());
            return;
        }
    } else {
        const std::string auto_dir = opts.model_dir + "/vision";
        const std::string auto_omc = auto_dir + "/vision.omc";
        if (FileSizeOrZero(auto_omc) > 0) {
            vis_dir = auto_dir;
            omc_path = auto_omc;
        } else if (FileSizeOrZero(opts.model_dir + "/vision.omc") > 0 &&
                   (FileSizeOrZero(opts.model_dir + "/vision_meta.json") > 0 ||
                    std::filesystem::is_directory(opts.model_dir + "/vision_weight", ec) ||
                    std::filesystem::is_directory(opts.model_dir + "/vision-weight", ec))) {
            vis_dir = opts.model_dir;
            omc_path = opts.model_dir + "/vision.omc";
        } else {
            return;
        }
    }

    rt->vision_dir = vis_dir;
    rt->omc_path = omc_path;
    rt->weight_dir = ResolveVisionWeightDir(vis_dir);
    int init_gh = 24;
    int init_gw = 24;
    rt->meta_loaded = ParseVisionMetaJson(vis_dir + "/vision_meta.json", &init_gh, &init_gw, &rt->out_hidden_size);
    rt->grid_h.store(init_gh, std::memory_order_relaxed);
    rt->grid_w.store(init_gw, std::memory_order_relaxed);
    rt->expected_input_bytes = static_cast<std::size_t>(init_gh) * static_cast<std::size_t>(init_gw) * kQwen4PatchBytes;

    DiscoverVisionBuckets(vis_dir, omc_path, rt->weight_dir, init_gh, init_gw, rt->out_hidden_size, rt->meta_loaded,
                          &rt->buckets, &rt->primary_bucket_idx);

    const uint64_t avail_kb = ReadMemInfoKb("MemAvailable");
    const double avail_mib = static_cast<double>(avail_kb) / 1024.0;
    if (opts.vision_ephemeral_mode == VisionEphemeralMode::kEphemeral) {
        rt->ephemeral = true;
    } else if (opts.vision_ephemeral_mode == VisionEphemeralMode::kResident) {
        rt->ephemeral = false;
    } else {
        rt->ephemeral = (avail_kb > 0 && avail_mib < kVisionEphemeralThresholdMiB);
    }

    if (!rt->ephemeral) {
        const auto t0 = Clock::now();
        const CANN_LMEngine_VisionArtifact vart{rt->omc_path.c_str(), rt->weight_dir.c_str()};
        CANN_LMEngine_Vision* vis = nullptr;
        CANN_LMEngine_Status st = CANN_LMEngine_VisionCreate(&vart, &vis);
        if (st == CANN_LM_ENGINE_SUCCESS && vis != nullptr) {
            std::size_t in_bytes = 0;
            std::string grid_err;
            st = CANN_LMEngine_VisionGetInputBytes(vis, &in_bytes);
            if (st == CANN_LM_ENGINE_SUCCESS &&
                ResolveGridFromInputBytes(in_bytes, rt->meta_loaded, &init_gh, &init_gw, &grid_err)) {
                rt->grid_h.store(init_gh, std::memory_order_relaxed);
                rt->grid_w.store(init_gw, std::memory_order_relaxed);
                if (rt->primary_bucket_idx >= 0 &&
                    static_cast<std::size_t>(rt->primary_bucket_idx) < rt->buckets.size()) {
                    rt->buckets[static_cast<std::size_t>(rt->primary_bucket_idx)].grid_h = init_gh;
                    rt->buckets[static_cast<std::size_t>(rt->primary_bucket_idx)].grid_w = init_gw;
                }
                rt->manifest_fingerprint = BuildVisionManifestFingerprint(vis_dir, rt->buckets);
                rt->resident_vision = vis;
                rt->resident_bucket_idx = rt->primary_bucket_idx;
                rt->expected_input_bytes = in_bytes;
                rt->enabled = true;
                std::printf("VISION mode=resident grid=%dx%d tokens=%d hidden=%u buckets=%zu cache_max=%zu "
                            "avail_mib=%.1f load_ms=%.1f omc=%s\n",
                            init_gh, init_gw, (init_gh / 2) * (init_gw / 2), rt->out_hidden_size, rt->buckets.size(),
                            rt->cache_max_entries, avail_mib, ElapsedMs(t0, Clock::now()), rt->omc_path.c_str());
                std::fflush(stdout);
                return;
            }
            CANN_LMEngine_VisionDestroy(vis);
            std::fprintf(stderr, "WARN: resident vision probe failed (%s, status=%d); vision disabled\n",
                         grid_err.c_str(), st);
            return;
        }
        if (opts.vision_ephemeral_mode == VisionEphemeralMode::kAuto) {
            std::fprintf(stderr, "WARN: resident VisionCreate failed (status=%d); falling back to ephemeral mode\n",
                         st);
            rt->ephemeral = true;
        } else {
            std::fprintf(stderr, "ERROR: resident VisionCreate failed (status=%d); vision disabled\n", st);
            return;
        }
    }

    rt->manifest_fingerprint = BuildVisionManifestFingerprint(vis_dir, rt->buckets);
    rt->enabled = true;
    std::printf("VISION mode=ephemeral grid=%dx%d tokens=%d hidden=%u buckets=%zu cache_max=%zu "
                "meta=%d avail_mib=%.1f omc=%s\n",
                init_gh, init_gw, (init_gh / 2) * (init_gw / 2), rt->out_hidden_size, rt->buckets.size(),
                rt->cache_max_entries, rt->meta_loaded ? 1 : 0, avail_mib, rt->omc_path.c_str());
    std::fflush(stdout);
}

// ── Qwen4 Official Chat Protocol Renderer (aligned with checkpoint/encoding_qwen4.py) ──

struct Qwen4Segment {
    std::string text;
    bool allow_special = false;
    bool is_image_slot = false;
};

bool IsSupportedEffort(const std::string& effort)
{
    return effort == "xhigh" || effort == "high" || effort == "low" || effort == "off";
}

bool NormalizeQwen4ThinkingControls(std::optional<bool> enable_thinking,
                                    const std::optional<std::string>& reasoning_effort, std::string* out_effort,
                                    std::string* err)
{
    if (reasoning_effort.has_value() && !IsSupportedEffort(*reasoning_effort)) {
        *err = "unsupported reasoning_effort value: '" + *reasoning_effort + "', expected one of xhigh, high, low, off";
        return false;
    }
    if (!enable_thinking.has_value()) {
        *out_effort = reasoning_effort.value_or("high");
        return true;
    }
    if (!(*enable_thinking)) {
        if (!reasoning_effort.has_value() || *reasoning_effort == "off") {
            *out_effort = "off";
            return true;
        }
        *err = "conflict thinking settings: enable_thinking=false reasoning_effort=" + *reasoning_effort;
        return false;
    }
    if (!reasoning_effort.has_value()) {
        *out_effort = "high";
        return true;
    }
    if (*reasoning_effort == "off") {
        *err = "conflict thinking settings: enable_thinking=true reasoning_effort=off";
        return false;
    }
    *out_effort = *reasoning_effort;
    return true;
}

std::string JsonValueAsText(const Json& v)
{
    if (v.is_string()) {
        return v.get<std::string>();
    }
    return DumpJsonSafe(v);
}

bool ExtractImageUrlFromPart(const Json& part, const std::string& ptype, std::string* url_out, std::string* err)
{
    if (ptype == "image_url") {
        if (part.contains("image_url") && !part["image_url"].is_null()) {
            const auto& iu = part["image_url"];
            if (iu.is_object()) {
                if (iu.contains("url") && iu["url"].is_string()) {
                    *url_out = iu["url"].get<std::string>();
                    return true;
                }
                *err = "image_url object missing string 'url'";
                return false;
            }
            if (iu.is_string()) {
                *url_out = iu.get<std::string>();
                return true;
            }
            *err = "field 'image_url' must be an object or string";
            return false;
        }
        if (part.contains("url") && part["url"].is_string()) {
            *url_out = part["url"].get<std::string>();
            return true;
        }
        *err = "image_url content part missing 'image_url'";
        return false;
    }
    if (part.contains("image") && part["image"].is_string()) {
        *url_out = part["image"].get<std::string>();
        return true;
    }
    if (part.contains("image_url") && !part["image_url"].is_null()) {
        const auto& iu = part["image_url"];
        if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
            *url_out = iu["url"].get<std::string>();
            return true;
        }
        if (iu.is_string()) {
            *url_out = iu.get<std::string>();
            return true;
        }
    }
    if (part.contains("url") && part["url"].is_string()) {
        *url_out = part["url"].get<std::string>();
        return true;
    }
    *err = "image content part missing string 'image' or 'url'";
    return false;
}

bool RenderQwen4ContentSegments(const Json& content, std::vector<Qwen4Segment>* segs,
                                std::vector<std::string>* image_urls_out, std::string* err)
{
    if (content.is_null()) {
        return true;
    }
    if (content.is_string()) {
        const std::string s = content.get<std::string>();
        if (!s.empty()) {
            segs->push_back(Qwen4Segment{s, false});
        }
        return true;
    }
    if (content.is_array()) {
        for (const auto& part : content) {
            if (part.is_string()) {
                const std::string s = part.get<std::string>();
                if (!s.empty()) {
                    segs->push_back(Qwen4Segment{s, false});
                }
                continue;
            }
            if (!part.is_object()) {
                *err = "content array part must be a string or object";
                return false;
            }
            std::string ptype;
            if (part.contains("type") && !part["type"].is_null()) {
                if (!part["type"].is_string()) {
                    *err = "content part 'type' must be a string";
                    return false;
                }
                ptype = part["type"].get<std::string>();
            }
            if (ptype == "text") {
                if (part.contains("text") && !part["text"].is_null()) {
                    if (!part["text"].is_string()) {
                        *err = "text content part 'text' must be a string";
                        return false;
                    }
                    const std::string s = part["text"].get<std::string>();
                    if (!s.empty()) {
                        segs->push_back(Qwen4Segment{s, false});
                    }
                }
            } else if (ptype == "image" || ptype == "image_url") {
                if (image_urls_out != nullptr) {
                    std::string img_url;
                    if (!ExtractImageUrlFromPart(part, ptype, &img_url, err)) {
                        return false;
                    }
                    image_urls_out->push_back(std::move(img_url));
                    segs->push_back(Qwen4Segment{"<|vision_start|><|image_pad|><|vision_end|>", true, true});
                } else {
                    segs->push_back(Qwen4Segment{"<|vision_start|><|image_pad|><|vision_end|>", true, false});
                }
            } else if (ptype == "video" || ptype == "video_url") {
                segs->push_back(Qwen4Segment{"<|vision_start|><|video_pad|><|vision_end|>", true});
            } else if (ptype == "audio" || ptype == "audio_url") {
                segs->push_back(Qwen4Segment{"<|audio_start|><|audio_pad|><|audio_end|>", true});
            } else {
                *err = "unsupported content part type: '" + ptype + "'";
                return false;
            }
        }
        return true;
    }
    const std::string fallback = JsonValueAsText(content);
    if (!fallback.empty()) {
        segs->push_back(Qwen4Segment{fallback, false});
    }
    return true;
}

std::string Qwen4ReasoningToText(const Json& reasoning)
{
    if (reasoning.is_null()) {
        return std::string();
    }
    if (reasoning.is_string()) {
        return reasoning.get<std::string>();
    }
    if (reasoning.is_array()) {
        std::string out;
        for (const auto& part : reasoning) {
            if (part.is_string()) {
                out += part.get<std::string>();
            } else if (part.is_object() && (!part.contains("type") || part["type"].is_null() ||
                                            (part["type"].is_string() && part["type"].get<std::string>() == "text"))) {
                if (part.contains("text") && part["text"].is_string()) {
                    out += part["text"].get<std::string>();
                }
            } else {
                out += JsonValueAsText(part);
            }
        }
        return out;
    }
    return JsonValueAsText(reasoning);
}

bool RenderQwen4ToolCalls(const Json& tool_calls, std::string* out, std::string* err)
{
    if (tool_calls.is_null()) {
        return true;
    }
    if (!tool_calls.is_array()) {
        *err = "assistant 'tool_calls' must be an array";
        return false;
    }
    for (const auto& tc : tool_calls) {
        if (!tc.is_object()) {
            *err = "tool_call entry must be an object";
            return false;
        }
        std::string name;
        const Json* args_ptr = nullptr;
        if (tc.contains("function") && tc["function"].is_object()) {
            const auto& fn = tc["function"];
            if (fn.contains("name") && fn["name"].is_string()) {
                name = fn["name"].get<std::string>();
            }
            if (fn.contains("arguments")) {
                args_ptr = &fn["arguments"];
            }
        } else {
            if (tc.contains("name") && tc["name"].is_string()) {
                name = tc["name"].get<std::string>();
            }
            if (tc.contains("arguments")) {
                args_ptr = &tc["arguments"];
            }
        }

        std::vector<std::pair<std::string, Json>> pairs;
        if (args_ptr != nullptr && !args_ptr->is_null()) {
            Json parsed_args;
            const Json* effective = args_ptr;
            if (args_ptr->is_string()) {
                const std::string trimmed = TrimAsciiWhitespace(args_ptr->get<std::string>());
                if (!trimmed.empty()) {
                    try {
                        parsed_args = Json::parse(trimmed);
                    } catch (const std::exception&) {
                        *err = "tool arguments not valid JSON";
                        return false;
                    }
                    effective = &parsed_args;
                } else {
                    effective = nullptr;
                }
            }
            if (effective != nullptr) {
                if (effective->is_object()) {
                    for (auto it = effective->begin(); it != effective->end(); ++it) {
                        pairs.emplace_back(it.key(), it.value());
                    }
                } else if (effective->is_array()) {
                    for (const auto& item : *effective) {
                        if (!item.is_object()) {
                            *err = "list argument element must be dict";
                            return false;
                        }
                        for (auto it = item.begin(); it != item.end(); ++it) {
                            pairs.emplace_back(it.key(), it.value());
                        }
                    }
                } else {
                    *err = "unsupported tool arguments type";
                    return false;
                }
            }
        }

        *out += "<tool_call>\n<function=" + name + ">\n";
        for (const auto& kv : pairs) {
            *out += "<parameter=" + kv.first + ">\n" + JsonValueAsText(kv.second) + "\n</parameter>\n";
        }
        *out += "</function>\n</tool_call>";
    }
    return true;
}

bool ExtractOptionalThinkingFromObj(const Json& obj, std::optional<bool>* enable_thinking,
                                    std::optional<std::string>* reasoning_effort,
                                    std::optional<bool>* preserve_thinking, std::string* err)
{
    if (!enable_thinking->has_value() && obj.contains("enable_thinking") && !obj["enable_thinking"].is_null()) {
        if (!obj["enable_thinking"].is_boolean()) {
            *err = "unsupported enable_thinking value: expected boolean or null";
            return false;
        }
        *enable_thinking = obj["enable_thinking"].get<bool>();
    }
    if (!reasoning_effort->has_value() && obj.contains("reasoning_effort") && !obj["reasoning_effort"].is_null()) {
        if (!obj["reasoning_effort"].is_string()) {
            *err = "unsupported reasoning_effort value: expected string or null";
            return false;
        }
        *reasoning_effort = obj["reasoning_effort"].get<std::string>();
    }
    if (!preserve_thinking->has_value() && obj.contains("preserve_thinking") && !obj["preserve_thinking"].is_null()) {
        if (!obj["preserve_thinking"].is_boolean()) {
            *err = "unsupported preserve_thinking value: expected boolean or null";
            return false;
        }
        *preserve_thinking = obj["preserve_thinking"].get<bool>();
    }
    return true;
}

using ToolParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct Qwen4PromptMeta {
    bool structured_chat = false;
    bool prefilled_think = false;
    ToolParamTypeMap tool_param_types;
};

bool ParseToolChoice(const Json& body, std::string* mode_out, std::string* forced_name_out, std::string* err_out)
{
    *mode_out = "auto";
    forced_name_out->clear();
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) {
        return true;
    }
    const auto& tc = body["tool_choice"];
    if (tc.is_string()) {
        const std::string v = tc.get<std::string>();
        if (v == "auto" || v == "none" || v == "required") {
            *mode_out = v;
            return true;
        }
        *err_out = "unsupported tool_choice value: '" + v + "' (expected auto, none, required, or function object)";
        return false;
    }
    if (tc.is_object()) {
        if (tc.contains("type") && tc["type"].is_string() && tc["type"].get<std::string>() == "function" &&
            tc.contains("function") && tc["function"].is_object() && tc["function"].contains("name") &&
            tc["function"]["name"].is_string()) {
            const std::string name = TrimAsciiWhitespace(tc["function"]["name"].get<std::string>());
            if (!name.empty()) {
                *mode_out = "function";
                *forced_name_out = name;
                return true;
            }
        }
        *err_out = "unsupported tool_choice object: expected {type:'function', function:{name}}";
        return false;
    }
    *err_out = "unsupported tool_choice type";
    return false;
}

ToolParamTypeMap ExtractToolParamTypes(const std::vector<Json>& tools_norm)
{
    ToolParamTypeMap out;
    for (const auto& t : tools_norm) {
        if (!t.contains("function") || !t["function"].is_object()) {
            continue;
        }
        const auto& fn = t["function"];
        if (!fn.contains("name") || !fn["name"].is_string() || !fn.contains("parameters") ||
            !fn["parameters"].is_object()) {
            continue;
        }
        const std::string fname = fn["name"].get<std::string>();
        const auto& params = fn["parameters"];
        if (!params.contains("properties") || !params["properties"].is_object()) {
            continue;
        }
        std::unordered_map<std::string, std::string> pmap;
        for (auto it = params["properties"].begin(); it != params["properties"].end(); ++it) {
            if (it.value().is_object() && it.value().contains("type") && it.value()["type"].is_string()) {
                pmap[it.key()] = it.value()["type"].get<std::string>();
            }
        }
        if (!pmap.empty()) {
            out[fname] = std::move(pmap);
        }
    }
    return out;
}

struct QwenPromptOutput {
    std::string* prompt = nullptr;
    Qwen4PromptMeta* meta = nullptr;
    std::vector<std::string>* image_urls = nullptr;
    std::vector<std::size_t>* image_slot_offsets = nullptr;
};

struct NormalizedPromptMsg {
    std::string role;
    const Json* content = nullptr;
    const Json* reasoning = nullptr;
    const Json* tool_calls = nullptr;
    bool clear_reasoning = false;
};

struct PromptControlSpec {
    std::string effective_effort;
    bool preserve_thinking = true;
    std::string tool_choice_mode;
    std::string forced_tool_name;
    std::vector<Json> tools_norm;
};

bool BuildRawPromptFromBody(const Json& body, const ServerOptions& opts, std::string* prompt_out, std::string* err_out)
{
    if (!body.contains("prompt") || body["prompt"].is_null()) {
        *err_out = "missing messages or prompt";
        return false;
    }
    if (!body["prompt"].is_string()) {
        *err_out = "field 'prompt' must be a string";
        return false;
    }
    std::string out = body["prompt"].get<std::string>();
    if (out.empty()) {
        *err_out = "missing messages or prompt";
        return false;
    }
    if (opts.no_think && opts.no_think_explicit) {
        const std::string open_think = "<|im_start|>assistant\n<think>";
        if (EndsWith(out, open_think)) {
            out += "</think>";
        } else if (EndsWith(out, "<|im_start|>assistant\n")) {
            out += "<think></think>";
        }
    }
    *prompt_out = std::move(out);
    return true;
}

bool NormalizeToolsArray(const Json& body, const std::string& tool_choice_mode, std::vector<Json>* tools_norm,
                         std::string* err_out)
{
    if (!body.contains("tools") || body["tools"].is_null()) {
        return true;
    }
    if (!body["tools"].is_array()) {
        *err_out = "field 'tools' must be an array";
        return false;
    }
    if (tool_choice_mode == "none") {
        return true;
    }
    for (const auto& t : body["tools"]) {
        if (!t.is_object()) {
            *err_out = "unsupported tool spec: expected object";
            return false;
        }
        if (t.contains("type") && t["type"].is_string() && t["type"].get<std::string>() == "function" &&
            t.contains("function")) {
            tools_norm->push_back(t);
        } else if (t.contains("function")) {
            tools_norm->push_back(Json{{"type", "function"}, {"function", t["function"]}});
        } else {
            tools_norm->push_back(Json{{"type", "function"}, {"function", t}});
        }
    }
    return true;
}

bool ExtractPromptControls(const Json& body, const ServerOptions& opts, PromptControlSpec* spec, std::string* err_out)
{
    std::optional<bool> enable_thinking;
    std::optional<std::string> reasoning_effort;
    std::optional<bool> preserve_thinking_opt;
    if (!ExtractOptionalThinkingFromObj(body, &enable_thinking, &reasoning_effort, &preserve_thinking_opt, err_out)) {
        return false;
    }
    if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
        if (!body["chat_template_kwargs"].is_object()) {
            *err_out = "field 'chat_template_kwargs' must be an object";
            return false;
        }
        if (!ExtractOptionalThinkingFromObj(body["chat_template_kwargs"], &enable_thinking, &reasoning_effort,
                                            &preserve_thinking_opt, err_out)) {
            return false;
        }
    }
    if (!enable_thinking.has_value() && !reasoning_effort.has_value() && opts.no_think) {
        enable_thinking = false;
    }
    if (!NormalizeQwen4ThinkingControls(enable_thinking, reasoning_effort, &spec->effective_effort, err_out)) {
        return false;
    }
    spec->preserve_thinking = preserve_thinking_opt.value_or(true);
    if (!ParseToolChoice(body, &spec->tool_choice_mode, &spec->forced_tool_name, err_out)) {
        return false;
    }
    return NormalizeToolsArray(body, spec->tool_choice_mode, &spec->tools_norm, err_out);
}

bool NormalizeSinglePromptMsg(const Json& m, NormalizedPromptMsg* nm, std::string* err_out)
{
    if (!m.is_object()) {
        *err_out = "each message must be an object";
        return false;
    }
    if (!m.contains("role") || !m["role"].is_string()) {
        *err_out = "message missing string 'role'";
        return false;
    }
    std::string role = m["role"].get<std::string>();
    if (role == "developer") {
        role = "system";
    }
    if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
        *err_out = "unsupported message role: '" + role + "'";
        return false;
    }
    nm->role = std::move(role);
    nm->content = m.contains("content") ? &m["content"] : nullptr;
    nm->reasoning = m.contains("reasoning_content") ? &m["reasoning_content"] :
                                                      (m.contains("reasoning") ? &m["reasoning"] : nullptr);
    nm->tool_calls = m.contains("tool_calls") ? &m["tool_calls"] : nullptr;
    return true;
}

bool NormalizePromptMessages(const Json& msg_array, bool preserve_thinking, std::vector<NormalizedPromptMsg>* msgs,
                             bool* has_history, std::string* err_out)
{
    msgs->reserve(msg_array.size());
    int64_t last_user_idx = -1;
    *has_history = false;
    for (std::size_t i = 0; i < msg_array.size(); ++i) {
        NormalizedPromptMsg nm;
        if (!NormalizeSinglePromptMsg(msg_array[i], &nm, err_out)) {
            return false;
        }
        if (nm.role == "user") {
            last_user_idx = static_cast<int64_t>(i);
        } else if (nm.role == "assistant" || nm.role == "tool") {
            *has_history = true;
        }
        msgs->push_back(nm);
    }
    if (!preserve_thinking) {
        for (std::size_t i = 0; i < msgs->size(); ++i) {
            if (static_cast<int64_t>(i) < last_user_idx && (*msgs)[i].role == "assistant") {
                (*msgs)[i].clear_reasoning = true;
            }
        }
    }
    return true;
}

std::string ResolvePos0ReasoningEffort(const ServerOptions& opts, const std::string& effective_effort, bool has_history)
{
    if (!opts.sticky_effort) {
        return effective_effort;
    }
    std::lock_guard<std::mutex> effort_lk(g_effort_mutex);
    if (!has_history || g_sticky_effort.empty()) {
        g_sticky_effort = (effective_effort == "off") ? "high" : effective_effort;
    }
    return g_sticky_effort;
}

void AppendLeadingSystemBlock(const PromptControlSpec& spec, const std::string& pos0_effort, std::string* out)
{
    *out += "<|im_start|>system\nReasoning effort is set to " + pos0_effort + ".";
    if (!spec.tools_norm.empty()) {
        *out += "\n\n# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n";
        for (const auto& t : spec.tools_norm) {
            *out += DumpJsonSafe(t);
            *out += "\n";
        }
        *out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n"
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>";
        if (spec.tool_choice_mode == "required") {
            *out += "\n\nYou MUST call at least one of the provided functions.";
        } else if (spec.tool_choice_mode == "function" && !spec.forced_tool_name.empty()) {
            *out += "\n\nYou MUST call the function '" + spec.forced_tool_name + "'.";
        }
    }
    *out += "<|im_end|>\n";
}

void TrimAssistantDataOuterWhitespace(std::vector<Qwen4Segment>* content_segs)
{
    for (auto& seg : *content_segs) {
        if (seg.text.empty()) {
            continue;
        }
        if (seg.allow_special) {
            break;
        }
        seg.text = LStripAsciiWhitespace(seg.text);
        if (!seg.text.empty()) {
            break;
        }
    }
    for (auto it = content_segs->rbegin(); it != content_segs->rend(); ++it) {
        if (it->text.empty()) {
            continue;
        }
        if (it->allow_special) {
            break;
        }
        it->text = RStripAsciiWhitespace(it->text);
        if (!it->text.empty()) {
            break;
        }
    }
}

void AppendQwen4Segments(const std::vector<Qwen4Segment>& segs, QwenPromptOutput* out)
{
    for (const auto& seg : segs) {
        if (seg.is_image_slot && out->image_slot_offsets != nullptr) {
            out->image_slot_offsets->push_back(out->prompt->size());
        } else {
            *out->prompt += seg.text;
        }
    }
}

bool AppendSingleRenderedMessage(const NormalizedPromptMsg& m, QwenPromptOutput* out, std::string* err_out)
{
    static const Json kNullJson = nullptr;
    const Json& content_ref = (m.content != nullptr) ? *m.content : kNullJson;
    std::vector<Qwen4Segment> segs;
    if (!RenderQwen4ContentSegments(content_ref, &segs, out->image_urls, err_out)) {
        return false;
    }
    if (m.role == "system" || m.role == "user") {
        *out->prompt += "<|im_start|>" + m.role + "\n";
        AppendQwen4Segments(segs, out);
        *out->prompt += "<|im_end|>\n";
        return true;
    }
    if (m.role == "tool") {
        *out->prompt += "<|im_start|>tool\n";
        AppendQwen4Segments(segs, out);
        *out->prompt += "\n<|im_end|>\n";
        return true;
    }
    TrimAssistantDataOuterWhitespace(&segs);
    std::string reasoning_text;
    if (!m.clear_reasoning && m.reasoning != nullptr) {
        reasoning_text = TrimAsciiWhitespace(Qwen4ReasoningToText(*m.reasoning));
    }
    *out->prompt += "<|im_start|>assistant\n<think>" + reasoning_text + "</think>";
    AppendQwen4Segments(segs, out);
    if (m.tool_calls != nullptr && !RenderQwen4ToolCalls(*m.tool_calls, out->prompt, err_out)) {
        return false;
    }
    *out->prompt += "<|im_end|>\n";
    return true;
}

void ResetQwenPromptOutput(QwenPromptOutput* out)
{
    out->prompt->clear();
    if (out->meta != nullptr) {
        *out->meta = Qwen4PromptMeta{};
    }
    if (out->image_urls != nullptr) {
        out->image_urls->clear();
    }
    if (out->image_slot_offsets != nullptr) {
        out->image_slot_offsets->clear();
    }
}

bool BuildQwenPromptFromJson(const Json& body, const ServerOptions& opts, QwenPromptOutput* out, std::string* err_out)
{
    try {
        ResetQwenPromptOutput(out);
        const bool has_messages = body.contains("messages") && !body["messages"].is_null();
        if (has_messages && !body["messages"].is_array()) {
            *err_out = "field 'messages' must be an array";
            return false;
        }
        if (!has_messages || body["messages"].empty()) {
            return BuildRawPromptFromBody(body, opts, out->prompt, err_out);
        }
        PromptControlSpec spec;
        std::vector<NormalizedPromptMsg> msgs;
        bool has_history = false;
        if (!ExtractPromptControls(body, opts, &spec, err_out) ||
            !NormalizePromptMessages(body["messages"], spec.preserve_thinking, &msgs, &has_history, err_out)) {
            return false;
        }
        const std::string pos0_effort = ResolvePos0ReasoningEffort(opts, spec.effective_effort, has_history);
        if (out->meta != nullptr) {
            out->meta->structured_chat = true;
            out->meta->prefilled_think = (spec.effective_effort != "off");
            out->meta->tool_param_types = ExtractToolParamTypes(spec.tools_norm);
        }
        out->prompt->reserve(1024);
        AppendLeadingSystemBlock(spec, pos0_effort, out->prompt);
        for (const auto& m : msgs) {
            if (!AppendSingleRenderedMessage(m, out, err_out)) {
                return false;
            }
        }
        if (opts.sticky_effort && spec.effective_effort != "off" && spec.effective_effort != pos0_effort) {
            *out->prompt += "<|im_start|>system\nReasoning effort is set to " + spec.effective_effort + ".<|im_end|>\n";
        }
        *out->prompt += (spec.effective_effort == "off") ? "<|im_start|>assistant\n<think></think>" :
                                                           "<|im_start|>assistant\n<think>";
        return true;
    } catch (const std::exception& e) {
        *err_out = std::string("prompt build error: ") + e.what();
        return false;
    }
}

const char* FinishReasonToStr(CANN_LMEngine_Status status, CANN_LMEngine_FinishReason r)
{
    if (status == CANN_LM_ENGINE_CANCELED) {
        return "canceled";
    }
    if (status != CANN_LM_ENGINE_SUCCESS) {
        return "error";
    }
    switch (r) {
        case CANN_LM_ENGINE_FINISH_MAX_TOKENS:
            return "length";
        case CANN_LM_ENGINE_FINISH_STOP_TOKEN:
        case CANN_LM_ENGINE_FINISH_STOP_STRING:
            return "stop";
        case CANN_LM_ENGINE_FINISH_CANCELED:
            return "canceled";
        case CANN_LM_ENGINE_FINISH_ERROR:
            return "error";
        default:
            return "stop";
    }
}

// ── Streaming Stop-String Holdback Buffer (SRV-09) ──

struct StopHoldbackFilter {
    std::vector<std::string> stop_strings;
    std::size_t max_stop_len = 0;
    std::string holdback;
    bool triggered = false;

    void Init(const std::vector<std::string>& stops)
    {
        stop_strings.clear();
        max_stop_len = 0;
        holdback.clear();
        triggered = false;
        for (const auto& s : stops) {
            if (!s.empty()) {
                stop_strings.push_back(s);
                if (s.size() > max_stop_len) {
                    max_stop_len = s.size();
                }
            }
        }
    }

    std::string Push(const std::string& piece)
    {
        if (stop_strings.empty()) {
            return piece;
        }
        if (triggered || piece.empty()) {
            return std::string();
        }
        holdback.append(piece);

        std::size_t earliest = std::string::npos;
        for (const auto& s : stop_strings) {
            const std::size_t pos = holdback.find(s);
            if (pos != std::string::npos && pos < earliest) {
                earliest = pos;
            }
        }
        if (earliest != std::string::npos) {
            std::string out = holdback.substr(0, earliest);
            holdback.clear();
            triggered = true;
            return out;
        }

        std::size_t hold = 0;
        const std::size_t max_check = std::min(holdback.size(), max_stop_len > 0 ? max_stop_len - 1U : 0U);
        for (std::size_t len = max_check; len > 0; --len) {
            const std::size_t start = holdback.size() - len;
            bool is_prefix = false;
            for (const auto& s : stop_strings) {
                if (len < s.size() && holdback.compare(start, len, s, 0, len) == 0) {
                    is_prefix = true;
                    break;
                }
            }
            if (is_prefix) {
                hold = len;
                break;
            }
        }

        std::size_t safe_len = holdback.size() - hold;
        while (safe_len > 0 && (static_cast<unsigned char>(holdback[safe_len]) & 0xC0U) == 0x80U) {
            --safe_len;
        }
        if (safe_len == 0) {
            return std::string();
        }
        std::string out = holdback.substr(0, safe_len);
        holdback.erase(0, safe_len);
        return out;
    }
};

// â”€â”€ Structured Qwen4 <think> & <tool_call> Parser (OpenAI Chat Completions) â”€â”€

struct ThinkSplitView {
    std::string reasoning;
    std::string text;
};

std::size_t PartialTagTailLen(const std::string& s, const std::string& tag)
{
    if (tag.size() <= 1U || s.empty()) {
        return 0U;
    }
    const std::size_t max_len = std::min(tag.size() - 1U, s.size());
    for (std::size_t len = max_len; len >= 1U; --len) {
        if (s.compare(s.size() - len, len, tag, 0U, len) == 0) {
            return len;
        }
    }
    return 0U;
}

ThinkSplitView SplitQwen4ThinkStream(const std::string& raw, bool prefilled_think, bool finalized)
{
    static const std::string kThinkOpen = "<think>";
    static const std::string kThinkClose = "</think>";
    static const std::string kImEnd = "<|im_end|>";

    std::string work = raw;
    if (finalized && EndsWith(work, kImEnd)) {
        work.resize(work.size() - kImEnd.size());
    }
    if (!prefilled_think) {
        return ThinkSplitView{"", work};
    }

    const std::string ltrimmed = LStripAsciiWhitespace(work);
    const std::string effective = (ltrimmed.compare(0U, kThinkOpen.size(), kThinkOpen) == 0) ? ltrimmed :
                                                                                               (kThinkOpen + work);
    const std::size_t close_pos = effective.find(kThinkClose, kThinkOpen.size());
    if (close_pos == std::string::npos) {
        std::string r = effective.substr(kThinkOpen.size());
        if (!finalized) {
            const std::size_t hold = PartialTagTailLen(r, kThinkClose);
            if (hold > 0U) {
                r.resize(r.size() - hold);
            }
        }
        return ThinkSplitView{std::move(r), ""};
    }
    const std::string reasoning = effective.substr(kThinkOpen.size(), close_pos - kThinkOpen.size());
    const std::string answer = LStripAsciiWhitespace(effective.substr(close_pos + kThinkClose.size()));
    return ThinkSplitView{reasoning, answer};
}

Json CoerceToolParamValue(const std::string& raw_val, const std::string& schema_type)
{
    if (schema_type == "string") {
        return raw_val;
    }
    const bool want_json = (schema_type == "integer" || schema_type == "number" || schema_type == "boolean" ||
                            schema_type == "object" || schema_type == "array");
    const bool looks_json = (raw_val == "true" || raw_val == "false" || raw_val == "null" ||
                             (!raw_val.empty() && (raw_val[0] == '{' || raw_val[0] == '[')));
    if (want_json || looks_json) {
        try {
            return Json::parse(raw_val);
        } catch (...) {
            return raw_val;
        }
    }
    return raw_val;
}

struct ToolCallParseView {
    std::string content;
    std::vector<Json> tool_calls;
    bool in_tool_call = false;
};

ToolCallParseView ParseQwen4ToolCalls(const std::string& visible_text, const std::string& id_prefix, bool finalized,
                                      const ToolParamTypeMap& param_types)
{
    static const std::string kOpen = "<tool_call>";
    static const std::string kClose = "</tool_call>";
    static const std::string kFnOpen = "<function=";
    static const std::string kFnClose = "</function>";
    static const std::string kParamOpen = "<parameter=";
    static const std::string kParamClose = "</parameter>";

    ToolCallParseView out{};
    if (visible_text.empty()) {
        return out;
    }

    std::size_t cursor = 0U;
    while (cursor < visible_text.size()) {
        const std::size_t open_pos = visible_text.find(kOpen, cursor);
        if (open_pos == std::string::npos) {
            std::string tail = visible_text.substr(cursor);
            if (!finalized) {
                const std::size_t hold = PartialTagTailLen(tail, kOpen);
                if (hold > 0U) {
                    tail.resize(tail.size() - hold);
                }
            }
            out.content += tail;
            break;
        }

        out.content += visible_text.substr(cursor, open_pos - cursor);
        const std::size_t body_start = open_pos + kOpen.size();
        const std::size_t close_pos = visible_text.find(kClose, body_start);
        if (close_pos == std::string::npos) {
            if (!finalized) {
                out.in_tool_call = true;
            } else {
                out.content += visible_text.substr(open_pos);
            }
            break;
        }

        const std::string block = TrimAsciiWhitespace(visible_text.substr(body_start, close_pos - body_start));
        cursor = close_pos + kClose.size();

        bool parsed_any = false;
        std::size_t fcur = 0U;
        while (fcur < block.size()) {
            const std::size_t fstart = block.find(kFnOpen, fcur);
            if (fstart == std::string::npos) {
                break;
            }
            const std::size_t fname_end = block.find('>', fstart + kFnOpen.size());
            if (fname_end == std::string::npos) {
                break;
            }
            const std::size_t fend = block.find(kFnClose, fname_end + 1U);
            if (fend == std::string::npos) {
                break;
            }
            const std::string fname = TrimAsciiWhitespace(
                block.substr(fstart + kFnOpen.size(), fname_end - (fstart + kFnOpen.size())));
            const std::string fbody = block.substr(fname_end + 1U, fend - (fname_end + 1U));
            fcur = fend + kFnClose.size();
            if (fname.empty()) {
                continue;
            }

            const auto pt_it = param_types.find(fname);
            Json args = Json::object();
            std::size_t pcur = 0U;
            while (pcur < fbody.size()) {
                const std::size_t pstart = fbody.find(kParamOpen, pcur);
                if (pstart == std::string::npos) {
                    break;
                }
                const std::size_t pname_end = fbody.find('>', pstart + kParamOpen.size());
                if (pname_end == std::string::npos) {
                    break;
                }
                const std::size_t pend = fbody.find(kParamClose, pname_end + 1U);
                if (pend == std::string::npos) {
                    break;
                }
                const std::string pname = TrimAsciiWhitespace(
                    fbody.substr(pstart + kParamOpen.size(), pname_end - (pstart + kParamOpen.size())));
                const std::string pval = TrimAsciiWhitespace(fbody.substr(pname_end + 1U, pend - (pname_end + 1U)));
                pcur = pend + kParamClose.size();
                if (!pname.empty()) {
                    std::string stype;
                    if (pt_it != param_types.end()) {
                        const auto st_it = pt_it->second.find(pname);
                        if (st_it != pt_it->second.end()) {
                            stype = st_it->second;
                        }
                    }
                    args[pname] = CoerceToolParamValue(pval, stype);
                }
            }

            const std::size_t idx = out.tool_calls.size();
            out.tool_calls.push_back(Json{
                {"index", idx},
                {"id", id_prefix + "_" + std::to_string(idx)},
                {"type", "function"},
                {"function", {{"name", fname}, {"arguments", DumpJsonSafe(args)}}},
            });
            parsed_any = true;
        }

        // JSON fallback: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
        if (!parsed_any && !block.empty() && block[0] == '{') {
            try {
                const Json obj = Json::parse(block);
                if (obj.is_object() && obj.contains("name") && obj["name"].is_string()) {
                    const std::string fname = TrimAsciiWhitespace(obj["name"].get<std::string>());
                    if (!fname.empty()) {
                        std::string args_str = "{}";
                        if (obj.contains("arguments") && !obj["arguments"].is_null()) {
                            args_str = obj["arguments"].is_string() ? obj["arguments"].get<std::string>() :
                                                                      DumpJsonSafe(obj["arguments"]);
                        }
                        const std::size_t idx = out.tool_calls.size();
                        out.tool_calls.push_back(Json{
                            {"index", idx},
                            {"id", id_prefix + "_" + std::to_string(idx)},
                            {"type", "function"},
                            {"function", {{"name", fname}, {"arguments", args_str}}},
                        });
                        parsed_any = true;
                    }
                }
            } catch (...) {
            }
        }

        if (!parsed_any) {
            out.content += visible_text.substr(open_pos, close_pos + kClose.size() - open_pos);
        }
    }
    return out;
}

struct StreamState {
    int client_fd = -1;
    std::string origin;
    std::string model_id;
    std::string cmpl_id;
    bool structured_chat = false;
    bool prefilled_think = false;
    ToolParamTypeMap tool_param_types;
    std::mutex send_mutex;
    bool headers_sent = false;
    std::atomic<bool> disconnected{false};
    Clock::time_point submit_time;
    Clock::time_point first_cb_time;
    std::size_t callbacks = 0;
    std::string pending_utf8;
    StopHoldbackFilter stop_filter;
    std::size_t emitted_bytes = 0;
    std::string raw_acc;
    std::size_t sent_reasoning_len = 0;
    std::size_t sent_content_len = 0;
    std::size_t sent_tool_calls = 0;
};

bool SendHttpChunk(int fd, const std::string& payload)
{
    if (payload.empty()) {
        return true;
    }
    std::ostringstream frame;
    frame << std::hex << payload.size() << "\r\n" << payload << "\r\n";
    return SendAll(fd, frame.str());
}

bool SendSseHeaderLocked(StreamState* st)
{
    if (st->headers_sent) {
        return true;
    }
    std::ostringstream sse_hdr;
    sse_hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Transfer-Encoding: chunked\r\n"
            << "X-Accel-Buffering: no\r\n";
    AppendCorsHeaders(sse_hdr, st->origin);
    sse_hdr << "Connection: close\r\n\r\n";
    if (!SendAll(st->client_fd, sse_hdr.str())) {
        st->disconnected.store(true);
        return false;
    }
    st->headers_sent = true;
    return true;
}

bool SendSseDeltaObjLocked(StreamState* st, const Json& delta)
{
    if (!delta.is_object() || delta.empty()) {
        return true;
    }
    if (!SendSseHeaderLocked(st)) {
        return false;
    }
    Json chunk = {
        {"id", st->cmpl_id},
        {"object", "chat.completion.chunk"},
        {"model", st->model_id},
        {"choices", Json::array({Json{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})},
    };
    const std::string line = "data: " + DumpJsonSafe(chunk) + "\n\n";
    if (!SendHttpChunk(st->client_fd, line)) {
        st->disconnected.store(true);
        return false;
    }
    return true;
}

bool SendSseDeltaLocked(StreamState* st, const std::string& content)
{
    if (content.empty()) {
        return true;
    }
    if (!SendSseDeltaObjLocked(st, Json{{"content", content}})) {
        return false;
    }
    st->emitted_bytes += content.size();
    return true;
}

bool EmitStructuredStreamDeltasLocked(StreamState* st, bool finalized)
{
    const ThinkSplitView think = SplitQwen4ThinkStream(st->raw_acc, st->prefilled_think, finalized);
    std::string reasoning_delta;
    if (think.reasoning.size() > st->sent_reasoning_len) {
        reasoning_delta = think.reasoning.substr(st->sent_reasoning_len);
        st->sent_reasoning_len = think.reasoning.size();
    }

    const ToolCallParseView tc = ParseQwen4ToolCalls(think.text, "call_" + st->cmpl_id, finalized,
                                                     st->tool_param_types);
    std::string content_delta;
    if (tc.content.size() > st->sent_content_len) {
        content_delta = tc.content.substr(st->sent_content_len);
        st->sent_content_len = tc.content.size();
    }

    if (!reasoning_delta.empty() || !content_delta.empty()) {
        Json delta = Json::object();
        if (!reasoning_delta.empty()) {
            delta["reasoning_content"] = reasoning_delta;
        }
        if (!content_delta.empty()) {
            delta["content"] = content_delta;
        }
        if (!SendSseDeltaObjLocked(st, delta)) {
            return false;
        }
    }

    while (st->sent_tool_calls < tc.tool_calls.size()) {
        Json delta = Json{{"tool_calls", Json::array({tc.tool_calls[st->sent_tool_calls]})}};
        if (!SendSseDeltaObjLocked(st, delta)) {
            return false;
        }
        ++st->sent_tool_calls;
    }
    return true;
}

void OnTokenStreamCallback(CANN_LMEngine_TokenId /*token*/, const char* text, size_t text_len, void* user_data)
{
    auto* st = static_cast<StreamState*>(user_data);
    const auto now = Clock::now();
    if (st->callbacks == 0) {
        st->first_cb_time = now;
    }
    ++st->callbacks;

    if (st->client_fd < 0 || st->disconnected.load() || text == nullptr || text_len == 0) {
        return;
    }
    st->pending_utf8.append(text, text_len);
    const std::size_t valid_len = LongestValidUtf8Prefix(st->pending_utf8);
    if (valid_len == 0) {
        return;
    }
    const std::string utf8_piece = st->pending_utf8.substr(0, valid_len);
    st->pending_utf8.erase(0, valid_len);

    const std::string safe_piece = st->stop_filter.Push(utf8_piece);
    if (safe_piece.empty()) {
        return;
    }
    std::lock_guard<std::mutex> send_lk(st->send_mutex);
    if (st->disconnected.load()) {
        return;
    }
    if (!st->structured_chat) {
        SendSseDeltaLocked(st, safe_piece);
    } else {
        st->raw_acc.append(safe_piece);
        st->emitted_bytes += safe_piece.size();
        EmitStructuredStreamDeltasLocked(st, false);
    }
}

bool ClientDisconnected(int fd)
{
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    int rc = 0;
    do {
        rc = ::poll(&pfd, 1, 20);
    } while (rc < 0 && errno == EINTR);
    if (rc <= 0) {
        return false;
    }
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        return true;
    }
    if ((pfd.revents & POLLIN) != 0) {
        char peek_buf = 0;
        const ssize_t r = ::recv(fd, &peek_buf, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
            return true;
        }
    }
    return false;
}

bool ParseOomScoreAdj(const std::string& val, int* score_out, bool* enabled_out)
{
    if (ToLower(val) == "disable") {
        *score_out = 0;
        *enabled_out = false;
        return true;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(val.c_str(), &end, 10);
    if (val.empty() || end == nullptr || *end != '\0' || errno != 0 || parsed < -1000L || parsed > 1000L) {
        std::fprintf(stderr, "Invalid --oom-score-adj value: %s (expected -1000..1000 or disable)\n", val.c_str());
        return false;
    }
    *score_out = static_cast<int>(parsed);
    *enabled_out = (parsed != 0L);
    return true;
}

void ApplyOomScoreAdj(int score, bool enabled)
{
    if (!enabled) {
        std::printf("OOM_SCORE_ADJ=skipped\n");
        std::fflush(stdout);
        return;
    }
    errno = 0;
    bool write_ok = false;
    {
        std::ofstream ofs("/proc/self/oom_score_adj");
        if (ofs) {
            ofs << score << '\n';
            ofs.flush();
            write_ok = !ofs.fail();
        }
    }
    const int write_errno = errno;
    std::string actual;
    std::ifstream ifs("/proc/self/oom_score_adj");
    if (ifs) {
        ifs >> actual;
    }
    const bool ok = write_ok && (actual == std::to_string(score));
    std::printf("OOM_SCORE_ADJ=%d (ok=%d)\n", score, ok ? 1 : 0);
    std::fflush(stdout);
    if (!ok) {
        std::fprintf(stderr, "WARN: /proc/self/oom_score_adj=%d verify failed (actual=%s err=%s)\n", score,
                     actual.empty() ? "<unreadable>" : actual.c_str(), std::strerror(write_errno));
    }
}

struct ParsedCompletionRequest {
    std::string prompt;
    Qwen4PromptMeta prompt_meta;
    std::vector<std::string> image_urls;
    std::vector<std::size_t> image_slot_offsets;
    bool stream = true;
    int max_tokens = 512;
    CANN_LMEngine_SamplingParams sp{};
    std::vector<std::string> stop_strings;
    std::vector<const char*> stop_ptrs;
    std::vector<CANN_LMEngine_TokenId> stop_token_ids;
    CANN_LMEngine_RequestOptions ro{};
};

bool CollectStopStrings(const Json& req_json, std::vector<std::string>* out, std::string* err)
{
    if (!req_json.contains("stop") || req_json["stop"].is_null()) {
        return true;
    }
    if (req_json["stop"].is_string()) {
        const std::string s = req_json["stop"].get<std::string>();
        if (!s.empty()) {
            out->push_back(s);
        }
        return true;
    }
    if (!req_json["stop"].is_array()) {
        *err = "field 'stop' must be a string, array of strings, or null";
        return false;
    }
    for (const auto& item : req_json["stop"]) {
        if (item.is_null()) {
            continue;
        }
        if (!item.is_string()) {
            *err = "field 'stop' elements must be strings";
            return false;
        }
        const std::string s = item.get<std::string>();
        if (!s.empty()) {
            out->push_back(s);
        }
    }
    return true;
}

bool CollectStopTokenIds(const Json& req_json, std::vector<CANN_LMEngine_TokenId>* out, std::string* err)
{
    if (!req_json.contains("stop_token_ids") || req_json["stop_token_ids"].is_null()) {
        return true;
    }
    if (!req_json["stop_token_ids"].is_array()) {
        *err = "field 'stop_token_ids' must be an array of integers or null";
        return false;
    }
    for (const auto& item : req_json["stop_token_ids"]) {
        if (item.is_null()) {
            continue;
        }
        if (item.is_number_unsigned()) {
            const uint64_t v = item.get<uint64_t>();
            if (v > std::numeric_limits<CANN_LMEngine_TokenId>::max()) {
                *err = "stop_token_ids element out of uint32 range";
                return false;
            }
            out->push_back(static_cast<CANN_LMEngine_TokenId>(v));
        } else if (item.is_number_integer()) {
            const int64_t v = item.get<int64_t>();
            if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<CANN_LMEngine_TokenId>::max())) {
                *err = "stop_token_ids element must be a non-negative uint32";
                return false;
            }
            out->push_back(static_cast<CANN_LMEngine_TokenId>(v));
        } else {
            *err = "field 'stop_token_ids' elements must be integers";
            return false;
        }
    }
    return true;
}

bool PopulateSamplingAndStopOptions(const Json& req_json, ParsedCompletionRequest* parsed, std::string* err)
{
    double temperature = 0.0;
    double top_p = 1.0;
    double repetition_penalty = 1.0;
    if (!JsonGetOptionalBool(req_json, "stream", true, &parsed->stream, err) ||
        !JsonGetOptionalInt(req_json, "max_tokens", 512, &parsed->max_tokens, err) ||
        !JsonGetOptionalDouble(req_json, "temperature", 0.0, &temperature, err) ||
        !JsonGetOptionalInt(req_json, "top_k", 0, &parsed->sp.top_k, err) ||
        !JsonGetOptionalDouble(req_json, "top_p", 1.0, &top_p, err) ||
        !JsonGetOptionalUInt64Seed(req_json, "seed", 0, &parsed->sp.seed, err) ||
        !JsonGetOptionalDouble(req_json, "repetition_penalty", 1.0, &repetition_penalty, err) ||
        !CollectStopStrings(req_json, &parsed->stop_strings, err) ||
        !CollectStopTokenIds(req_json, &parsed->stop_token_ids, err)) {
        return false;
    }
    if (parsed->max_tokens <= 0) {
        parsed->max_tokens = 512;
    }
    parsed->sp.temperature = static_cast<float>(temperature);
    parsed->sp.top_p = static_cast<float>(top_p);
    parsed->sp.repetition_penalty = static_cast<float>(repetition_penalty);
    parsed->stop_ptrs.reserve(parsed->stop_strings.size());
    for (const auto& s : parsed->stop_strings) {
        parsed->stop_ptrs.push_back(s.c_str());
    }
    parsed->ro.max_tokens = parsed->max_tokens;
    parsed->ro.stop_token_ids = parsed->stop_token_ids.empty() ? nullptr : parsed->stop_token_ids.data();
    parsed->ro.stop_token_ids_count = parsed->stop_token_ids.size();
    parsed->ro.stop_strings = parsed->stop_ptrs.empty() ? nullptr : parsed->stop_ptrs.data();
    parsed->ro.stop_strings_count = parsed->stop_ptrs.size();
    return true;
}

bool ParseCompletionRequest(int fd, const ServerOptions& opts, const std::string& raw_body, const std::string& origin,
                            ParsedCompletionRequest* parsed)
{
    try {
        const Json req_json = Json::parse(raw_body);
        if (!req_json.is_object()) {
            SendHttpJson(fd, 400, "Bad Request", R"({"error":{"message":"expected json object"}})", origin);
            return false;
        }
        std::string err;
        QwenPromptOutput prompt_out{&parsed->prompt, &parsed->prompt_meta, &parsed->image_urls,
                                    &parsed->image_slot_offsets};
        if (!BuildQwenPromptFromJson(req_json, opts, &prompt_out, &err) ||
            !PopulateSamplingAndStopOptions(req_json, parsed, &err)) {
            SendHttpJson(fd, 400, "Bad Request", DumpJsonSafe(Json{{"error", {{"message", err}}}}), origin);
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        SendHttpJson(fd, 400, "Bad Request",
                     DumpJsonSafe(Json{{"error", {{"message", std::string("invalid request: ") + e.what()}}}}), origin);
        return false;
    }
}

bool CheckTurnRamGate(int fd, const ServerOptions& opts, std::size_t prompt_bytes, const std::string& origin)
{
    const uint64_t avail_kb = ReadMemInfoKb("MemAvailable");
    const double avail_mib = static_cast<double>(avail_kb) / 1024.0;
    if (opts.min_turn_mib > 0.0 && avail_kb > 0 && avail_mib < opts.min_turn_mib) {
        std::printf("TURN_RAM_GATE=DENY avail_mib=%.1f min_turn_mib=%.1f prompt_bytes=%zu\n", avail_mib,
                    opts.min_turn_mib, prompt_bytes);
        std::fflush(stdout);
        std::ostringstream msg;
        msg << "系统剩余内存不足（当前 " << static_cast<long>(avail_mib) << " MiB < 安全阈值 "
            << static_cast<long>(opts.min_turn_mib) << " MiB），请关闭部分后台应用后重试";
        SendHttpJson(fd, 503, "Service Unavailable", DumpJsonSafe(Json{{"error", {{"message", msg.str()}}}}), origin);
        return false;
    }
    std::printf("TURN_START avail_mib=%.1f prompt_bytes=%zu\n", avail_mib, prompt_bytes);
    std::fflush(stdout);
    return true;
}

using cann_local_lm::engine::internal::PromptUsage;
using cann_local_lm::engine::internal::PromptUsageScope;

Json CompletionUsage(const PromptUsage& counts, size_t generated)
{
    Json usage = {{"completion_tokens", generated}};
    if (counts.available) {
        usage["prompt_tokens"] = counts.prompt;
        usage["total_tokens"] = counts.prompt + generated;
        usage["prompt_tokens_details"] = {{"cached_tokens", counts.cached}};
    }
    return usage;
}

void SendStreamCompletionTail(StreamState* st, CANN_LMEngine_Status status, const CANN_LMEngine_Result& res,
                              const PromptUsage& counts)
{
    std::lock_guard<std::mutex> send_lk(st->send_mutex);
    if (st->disconnected.load()) {
        return;
    }

    const bool failed = (status != CANN_LM_ENGINE_SUCCESS && status != CANN_LM_ENGINE_CANCELED);
    if (failed && !st->headers_sent) {
        SendHttpJson(
            st->client_fd, 500, "Internal Server Error",
            DumpJsonSafe(Json{
                {"error", {{"message", std::string("RequestWait failed (status=") + std::to_string(status) + ")"}}}}),
            st->origin);
        return;
    }
    if (!SendSseHeaderLocked(st)) {
        return;
    }

    if (status == CANN_LM_ENGINE_SUCCESS) {
        if (!st->structured_chat) {
            if (res.text != nullptr) {
                const std::string final_text(res.text);
                if (final_text.size() > st->emitted_bytes) {
                    SendSseDeltaLocked(st, final_text.substr(st->emitted_bytes));
                }
            } else if (!st->stop_filter.triggered) {
                if (!st->stop_filter.holdback.empty()) {
                    SendSseDeltaLocked(st, st->stop_filter.holdback);
                }
                if (!st->pending_utf8.empty()) {
                    SendSseDeltaLocked(st, st->pending_utf8);
                }
            }
        } else {
            if (res.text != nullptr) {
                const std::string final_text(res.text);
                if (final_text.size() > st->emitted_bytes) {
                    st->raw_acc.append(final_text.substr(st->emitted_bytes));
                    st->emitted_bytes = final_text.size();
                }
            } else if (!st->stop_filter.triggered) {
                if (!st->stop_filter.holdback.empty()) {
                    st->raw_acc.append(st->stop_filter.holdback);
                }
                if (!st->pending_utf8.empty()) {
                    st->raw_acc.append(st->pending_utf8);
                }
            }
            EmitStructuredStreamDeltasLocked(st, true);
        }
    }
    st->stop_filter.holdback.clear();
    st->pending_utf8.clear();

    if (failed) {
        const Json err_payload = {
            {"error", {{"message", std::string("generation failed (status=") + std::to_string(status) + ")"}}},
        };
        SendHttpChunk(st->client_fd, "data: " + DumpJsonSafe(err_payload) + "\n\n");
    }

    std::string finish_str = FinishReasonToStr(status, res.finish_reason);
    if (st->structured_chat && st->sent_tool_calls > 0U && finish_str == "stop") {
        finish_str = "tool_calls";
    }
    Json end_chunk = {
        {"id", st->cmpl_id},
        {"object", "chat.completion.chunk"},
        {"model", st->model_id},
        {"choices", Json::array({Json{
                        {"index", 0},
                        {"delta", Json::object()},
                        {"finish_reason", finish_str},
                    }})},
        {"usage", CompletionUsage(counts, status == CANN_LM_ENGINE_SUCCESS ? res.token_ids_count : 0)},
    };
    SendHttpChunk(st->client_fd, "data: " + DumpJsonSafe(end_chunk) + "\n\n");
    SendHttpChunk(st->client_fd, "data: [DONE]\n\n");
    SendAll(st->client_fd, "0\r\n\r\n");
}

void SendNonStreamCompletion(int fd, const ServerOptions& opts, const std::string& cmpl_id, const std::string& origin,
                             const ParsedCompletionRequest& parsed, CANN_LMEngine_Status status,
                             const CANN_LMEngine_Result& res, const PromptUsage& counts)
{
    if (status == CANN_LM_ENGINE_CANCELED) {
        SendHttpJson(fd, 503, "Service Unavailable", R"({"error":{"message":"request canceled"}})", origin);
        return;
    }
    if (status != CANN_LM_ENGINE_SUCCESS) {
        SendHttpJson(
            fd, 500, "Internal Server Error",
            DumpJsonSafe(Json{
                {"error", {{"message", std::string("RequestWait failed (status=") + std::to_string(status) + ")"}}}}),
            origin);
        return;
    }
    const std::string reply_text = (res.text != nullptr) ? std::string(res.text) : std::string();
    std::string finish_str = FinishReasonToStr(status, res.finish_reason);
    Json message;
    if (!parsed.prompt_meta.structured_chat) {
        message = Json{{"role", "assistant"}, {"content", reply_text}};
    } else {
        const ThinkSplitView think = SplitQwen4ThinkStream(reply_text, parsed.prompt_meta.prefilled_think, true);
        const ToolCallParseView tc = ParseQwen4ToolCalls(think.text, "call_" + cmpl_id, true,
                                                         parsed.prompt_meta.tool_param_types);
        const std::string clean_content = TrimAsciiWhitespace(tc.content);
        const std::string clean_reasoning = TrimAsciiWhitespace(think.reasoning);
        message = Json{{"role", "assistant"}};
        if (clean_content.empty() && !tc.tool_calls.empty()) {
            message["content"] = nullptr;
        } else {
            message["content"] = clean_content;
        }
        if (!clean_reasoning.empty()) {
            message["reasoning_content"] = clean_reasoning;
        }
        if (!tc.tool_calls.empty()) {
            message["tool_calls"] = tc.tool_calls;
            if (finish_str == "stop") {
                finish_str = "tool_calls";
            }
        }
    }
    Json resp = {
        {"id", cmpl_id},
        {"object", "chat.completion"},
        {"model", opts.model_id},
        {"choices", Json::array({Json{
                        {"index", 0},
                        {"message", message},
                        {"finish_reason", finish_str},
                    }})},
        {"usage", CompletionUsage(counts, res.token_ids_count)},
    };
    SendHttpJson(fd, 200, "OK", DumpJsonSafe(resp), origin);
}

void ExecuteAndRespondCompletion(int fd, CANN_LMEngine_Executor* exec, const ServerOptions& opts,
                                 const std::string& origin, const ParsedCompletionRequest& parsed)
{
    const std::string cmpl_id = "chatcmpl-" + std::to_string(g_next_cmpl_id.fetch_add(1, std::memory_order_relaxed));

    StreamState st{};
    st.client_fd = parsed.stream ? fd : -1;
    st.origin = origin;
    st.model_id = opts.model_id;
    st.cmpl_id = cmpl_id;
    st.structured_chat = parsed.prompt_meta.structured_chat;
    st.prefilled_think = parsed.prompt_meta.prefilled_think;
    st.tool_param_types = parsed.prompt_meta.tool_param_types;
    st.submit_time = Clock::now();
    st.stop_filter.Init(parsed.stop_strings);

    CANN_LMEngine_Request* req = nullptr;
    CANN_LMEngine_Status status = CANN_LMEngine_ExecutorGenerateAsync(exec, parsed.prompt.c_str(), &parsed.sp,
                                                                      &parsed.ro, &req, OnTokenStreamCallback, &st);
    if (status != CANN_LM_ENGINE_SUCCESS || req == nullptr) {
        std::fprintf(stderr, "ERROR: ExecutorGenerateAsync failed (status=%d)\n", status);
        const std::string msg = std::string("ExecutorGenerateAsync failed (status=") + std::to_string(status) + ")";
        std::lock_guard<std::mutex> send_lk(st.send_mutex);
        if (!parsed.stream || !st.headers_sent) {
            SendHttpJson(fd, 500, "Internal Server Error", DumpJsonSafe(Json{{"error", {{"message", msg}}}}), origin);
        } else {
            SendHttpChunk(fd, "data: " + DumpJsonSafe(Json{{"error", {{"message", msg}}}}) + "\n\n");
            SendHttpChunk(fd, "data: [DONE]\n\n");
            SendAll(fd, "0\r\n\r\n");
        }
        return;
    }

    if (parsed.stream) {
        std::lock_guard<std::mutex> send_lk(st.send_mutex);
        if (!st.disconnected.load()) {
            SendSseHeaderLocked(&st);
        }
    }

    while (CANN_LMEngine_RequestIsDone(req) == 0) {
        if (!g_running.load()) {
            CANN_LMEngine_RequestCancel(req);
            break;
        }
        if (st.disconnected.load() || ClientDisconnected(fd)) {
            st.disconnected.store(true);
            CANN_LMEngine_RequestCancel(req);
            break;
        }
    }
    CANN_LMEngine_Result res{};
    PromptUsageScope usageScope;
    status = CANN_LMEngine_RequestWait(req, &res);
    const auto done_time = Clock::now();
    CANN_LMEngine_RequestDestroy(req);

    const double total_ms = ElapsedMs(st.submit_time, done_time);
    const double ttft_ms = (st.callbacks > 0) ? ElapsedMs(st.submit_time, st.first_cb_time) : total_ms;
    const double decode_ms = (st.callbacks > 0) ? ElapsedMs(st.first_cb_time, done_time) : 0.0;
    const std::size_t decode_steps = (res.token_ids_count > 1) ? (res.token_ids_count - 1) : 0;
    const double tps = (decode_ms > 0.0 && decode_steps > 0) ?
                           (static_cast<double>(decode_steps) * 1000.0 / decode_ms) :
                           0.0;
    std::printf("REQ_DONE id=%s stream=%d ttft_ms=%.1f decode_ms=%.1f tokens=%zu tps=%.2f finish=%s status=%d\n",
                cmpl_id.c_str(), parsed.stream ? 1 : 0, ttft_ms, decode_ms, res.token_ids_count, tps,
                FinishReasonToStr(status, res.finish_reason), status);
    std::fflush(stdout);
    if (parsed.stream) {
        SendStreamCompletionTail(&st, status, res, usageScope.counts);
    } else {
        SendNonStreamCompletion(fd, opts, cmpl_id, origin, parsed, status, res, usageScope.counts);
    }
    CANN_LMEngine_ResultDestroy(&res);
}

std::string AssembleQwen4MultiModalPrompt(const std::string& prompt_template,
                                          const std::vector<std::size_t>& slot_offsets,
                                          const std::vector<int>& merged_tokens_per_image)
{
    std::size_t extra_bytes = 0;
    for (int tok : merged_tokens_per_image) {
        extra_bytes += 32U + static_cast<std::size_t>(std::max(0, tok)) * 13U;
    }
    std::string out;
    out.reserve(prompt_template.size() + extra_bytes);
    std::size_t cursor = 0;
    for (std::size_t idx = 0; idx < slot_offsets.size(); ++idx) {
        const std::size_t clamped = std::min(slot_offsets[idx], prompt_template.size());
        if (clamped > cursor) {
            out.append(prompt_template, cursor, clamped - cursor);
        }
        const int merged_tok = (idx < merged_tokens_per_image.size()) ? merged_tokens_per_image[idx] : 0;
        out += "<|vision_start|>";
        for (int t = 0; t < merged_tok; ++t) {
            out += "<|image_pad|>";
        }
        out += "<|vision_end|>";
        cursor = clamped;
    }
    if (cursor < prompt_template.size()) {
        out.append(prompt_template, cursor, prompt_template.size() - cursor);
    }
    return out;
}

// Both callers hold g_infer_mutex. Publish only validated FP16 features, never the vision handle.
struct VisionBatch {
    std::vector<CachedVisionFeature> features;
    std::size_t hits = 0;
    std::size_t misses = 0;
    double load_ms = 0;
    double encode_ms = 0;
    int error_code = 0;
    std::string error_body;
};

struct VisionMissedImage {
    std::size_t slot_idx = 0;
    std::size_t bucket_idx = 0;
    RgbImage rgb;
};

struct EphemeralVisionGuard {
    CANN_LMEngine_Vision** ptr;
    bool* owned;

    EphemeralVisionGuard(CANN_LMEngine_Vision** p, bool* own) : ptr(p), owned(own) {}
    EphemeralVisionGuard(const EphemeralVisionGuard&) = delete;
    EphemeralVisionGuard& operator=(const EphemeralVisionGuard&) = delete;
    EphemeralVisionGuard(EphemeralVisionGuard&&) = delete;
    EphemeralVisionGuard& operator=(EphemeralVisionGuard&&) = delete;
    ~EphemeralVisionGuard()
    {
        if (*owned && *ptr != nullptr) {
            CANN_LMEngine_VisionDestroy(*ptr);
            *ptr = nullptr;
        }
    }
};

bool FailVisionBatch(VisionBatch& batch, int code, const std::string& body)
{
    batch.error_code = code;
    batch.error_body = body;
    return false;
}

std::string MakeErrorJsonBody(const std::string& message)
{
    return DumpJsonSafe(Json{{"error", {{"message", message}}}});
}

struct VisionProbeState {
    std::vector<Sha256Digest> slot_keys;
    std::vector<std::pair<std::size_t, std::size_t>> duplicates;
    std::vector<VisionMissedImage> misses;
};

struct VisionBucketEncodeSpec {
    CANN_LMEngine_Vision* vis = nullptr;
    std::size_t in_bytes = 0;
    int grid_h = 0;
    int grid_w = 0;
    uint32_t bucket_hidden = 0;
};

bool ProbeVisionBatchCache(VisionRuntime* vision_rt, const std::vector<std::string>& urls, VisionBatch& batch,
                           VisionProbeState& state)
{
    const auto num_images = urls.size();
    const uint32_t out_hidden = vision_rt->out_hidden_size;
    batch.features.resize(num_images);
    state.slot_keys.resize(num_images);

    for (std::size_t i = 0; i < num_images; ++i) {
        std::vector<uint8_t> raw_bytes;
        std::string err;
        if (!LoadImageBytesFromUrl(urls[i], &raw_bytes, &err)) {
            return FailVisionBatch(batch, 400, MakeErrorJsonBody("image[" + std::to_string(i) + "]: " + err));
        }
        state.slot_keys[i] = ComputeVisionCacheKey(raw_bytes.data(), raw_bytes.size(), vision_rt->manifest_fingerprint,
                                                   out_hidden);
        if (vision_rt->feature_cache.Get(state.slot_keys[i], &batch.features[i])) {
            ++batch.hits;
            continue;
        }
        auto prev = std::find(state.slot_keys.begin(), state.slot_keys.begin() + i, state.slot_keys[i]);
        if (prev != state.slot_keys.begin() + i) {
            state.duplicates.emplace_back(i, static_cast<std::size_t>(prev - state.slot_keys.begin()));
            continue;
        }
        ++batch.misses;
        RgbImage rgb{};
        if (!DecodeImageBytes(raw_bytes.data(), raw_bytes.size(), &rgb, &err)) {
            return FailVisionBatch(batch, 400, MakeErrorJsonBody("image[" + std::to_string(i) + "]: " + err));
        }
        const std::size_t b_idx = SelectVisionBucket(rgb.height, rgb.width, vision_rt->buckets);
        state.misses.push_back(VisionMissedImage{i, b_idx, std::move(rgb)});
    }
    return true;
}

bool AcquireBucketVisionHandle(VisionRuntime* vision_rt, std::size_t b_idx, VisionBatch& batch,
                               CANN_LMEngine_Vision** vis_out, bool* owns_ephemeral)
{
    VisionBucket& bucket = vision_rt->buckets[b_idx];
    const CANN_LMEngine_VisionArtifact vart{bucket.omc_path.c_str(), bucket.weight_dir.c_str()};
    if (!vision_rt->ephemeral) {
        if (vision_rt->resident_vision != nullptr && vision_rt->resident_bucket_idx != static_cast<int>(b_idx)) {
            CANN_LMEngine_VisionDestroy(vision_rt->resident_vision);
            vision_rt->resident_vision = nullptr;
            vision_rt->resident_bucket_idx = -1;
        }
        if (vision_rt->resident_vision == nullptr) {
            const auto t0 = Clock::now();
            const CANN_LMEngine_Status st = CANN_LMEngine_VisionCreate(&vart, &vision_rt->resident_vision);
            batch.load_ms += ElapsedMs(t0, Clock::now());
            if (st != CANN_LM_ENGINE_SUCCESS || vision_rt->resident_vision == nullptr) {
                const std::string msg = "VisionCreate failed (status=" + std::to_string(st) + ")";
                return FailVisionBatch(batch, 500, MakeErrorJsonBody(msg));
            }
            vision_rt->resident_bucket_idx = static_cast<int>(b_idx);
        }
        *vis_out = vision_rt->resident_vision;
        return true;
    }
    const auto t0 = Clock::now();
    const CANN_LMEngine_Status st = CANN_LMEngine_VisionCreate(&vart, vis_out);
    batch.load_ms += ElapsedMs(t0, Clock::now());
    if (st != CANN_LM_ENGINE_SUCCESS || *vis_out == nullptr) {
        const std::string msg = "VisionCreate failed (status=" + std::to_string(st) + ")";
        return FailVisionBatch(batch, 500, MakeErrorJsonBody(msg));
    }
    *owns_ephemeral = true;
    return true;
}

bool ResolveBucketGrid(VisionRuntime* vision_rt, std::size_t b_idx, VisionBatch& batch, VisionBucketEncodeSpec& spec)
{
    VisionBucket& bucket = vision_rt->buckets[b_idx];
    std::size_t in_bytes = 0;
    const CANN_LMEngine_Status ib_st = CANN_LMEngine_VisionGetInputBytes(spec.vis, &in_bytes);
    int grid_h = bucket.grid_h;
    int grid_w = bucket.grid_w;
    std::string grid_err;
    if (ib_st != CANN_LM_ENGINE_SUCCESS ||
        !ResolveGridFromInputBytes(in_bytes, bucket.meta_loaded, &grid_h, &grid_w, &grid_err)) {
        const std::string msg = grid_err.empty() ? "VisionGetInputBytes failed" : grid_err;
        return FailVisionBatch(batch, 500, MakeErrorJsonBody(msg));
    }
    {
        std::lock_guard<std::mutex> meta_lk(vision_rt->meta_mutex);
        bucket.grid_h = grid_h;
        bucket.grid_w = grid_w;
    }
    if (static_cast<int>(b_idx) == vision_rt->primary_bucket_idx) {
        vision_rt->grid_h.store(grid_h, std::memory_order_relaxed);
        vision_rt->grid_w.store(grid_w, std::memory_order_relaxed);
        vision_rt->expected_input_bytes = in_bytes;
    }
    spec.in_bytes = in_bytes;
    spec.grid_h = grid_h;
    spec.grid_w = grid_w;
    spec.bucket_hidden = bucket.out_hidden_size > 0 ? bucket.out_hidden_size : vision_rt->out_hidden_size;
    return true;
}

bool EncodeSingleVisionMiss(const VisionBucketEncodeSpec& spec, const RgbImage& rgb, CachedVisionFeature& feat,
                            VisionBatch& batch)
{
    std::vector<uint16_t> packed_fp16;
    std::string pack_err;
    if (!PackQwen4Patches(rgb, spec.grid_h, spec.grid_w, &packed_fp16, &pack_err)) {
        return FailVisionBatch(batch, 500, MakeErrorJsonBody(pack_err));
    }
    if (packed_fp16.size() * sizeof(uint16_t) != spec.in_bytes) {
        return FailVisionBatch(batch, 500, R"({"error":{"message":"packed vision patch bytes mismatch"}})");
    }
    const std::size_t merged = static_cast<std::size_t>(spec.grid_h / 2) * static_cast<std::size_t>(spec.grid_w / 2);
    const std::size_t elems = merged * static_cast<std::size_t>(spec.bucket_hidden);
    feat.grid_h = spec.grid_h;
    feat.grid_w = spec.grid_w;
    feat.features.resize(elems);
    const CANN_LMEngine_VisionCrop crop{
        CANN_LMEngine_Buffer{packed_fp16.data(), packed_fp16.size() * sizeof(uint16_t)},
        static_cast<uint32_t>(merged),
    };
    const CANN_LMEngine_Status enc_st = CANN_LMEngine_VisionEncode(spec.vis, &crop, feat.features.data(),
                                                                   elems * sizeof(uint16_t));
    if (enc_st != CANN_LM_ENGINE_SUCCESS) {
        const std::string msg = "VisionEncode failed (status=" + std::to_string(enc_st) + ")";
        return FailVisionBatch(batch, 500, MakeErrorJsonBody(msg));
    }
    for (uint16_t val : feat.features) {
        if ((val & 0x7C00U) == 0x7C00U) {
            return FailVisionBatch(batch, 500, R"({"error":{"message":"nonfinite vision embedding output"}})");
        }
    }
    return true;
}

bool EncodeVisionBucketGroup(VisionRuntime* vision_rt, const std::vector<VisionMissedImage>& misses,
                             const std::vector<Sha256Digest>& slot_keys, std::pair<std::size_t, std::size_t> range,
                             VisionBatch& batch)
{
    const std::size_t b_idx = misses[range.first].bucket_idx;
    CANN_LMEngine_Vision* vis = nullptr;
    bool owns_ephemeral = false;
    EphemeralVisionGuard vis_guard(&vis, &owns_ephemeral);
    if (!AcquireBucketVisionHandle(vision_rt, b_idx, batch, &vis, &owns_ephemeral)) {
        return false;
    }
    VisionBucketEncodeSpec spec{};
    spec.vis = vis;
    if (!ResolveBucketGrid(vision_rt, b_idx, batch, spec)) {
        return false;
    }

    const auto t_venc0 = Clock::now();
    for (std::size_t mi = range.first; mi < range.second; ++mi) {
        CachedVisionFeature feat{};
        if (!EncodeSingleVisionMiss(spec, misses[mi].rgb, feat, batch)) {
            return false;
        }
        const std::size_t slot_idx = misses[mi].slot_idx;
        batch.features[slot_idx] = feat;
        vision_rt->feature_cache.Put(slot_keys[slot_idx], std::move(feat));
    }
    batch.encode_ms += ElapsedMs(t_venc0, Clock::now());
    return true;
}

bool PrepareVisionBatch(int fd, VisionRuntime* vision_rt, const std::vector<std::string>& urls, VisionBatch& batch)
{
    VisionProbeState state;
    if (!ProbeVisionBatchCache(vision_rt, urls, batch, state)) {
        return false;
    }
    if (!g_running.load() || (fd >= 0 && ClientDisconnected(fd))) {
        return false;
    }
    if (!state.misses.empty()) {
        std::stable_sort(
            state.misses.begin(), state.misses.end(),
            [](const VisionMissedImage& a, const VisionMissedImage& b) { return a.bucket_idx < b.bucket_idx; });
        std::size_t m_pos = 0;
        while (m_pos < state.misses.size()) {
            const std::size_t b_idx = state.misses[m_pos].bucket_idx;
            std::size_t m_end = m_pos + 1;
            while (m_end < state.misses.size() && state.misses[m_end].bucket_idx == b_idx) {
                ++m_end;
            }
            if (!EncodeVisionBucketGroup(vision_rt, state.misses, state.slot_keys, {m_pos, m_end}, batch)) {
                return false;
            }
            m_pos = m_end;
        }
        vision_rt->cache_entries.store(vision_rt->feature_cache.Size(), std::memory_order_relaxed);
        vision_rt->cache_bytes.store(vision_rt->feature_cache.TotalBytes(), std::memory_order_relaxed);
    }
    for (const auto& item : state.duplicates) {
        batch.features[item.first] = batch.features[item.second];
    }
    return true;
}

struct MultiModalRequestCtx {
    int fd = -1;
    CANN_LMEngine_Executor* exec = nullptr;
    const ServerOptions* opts = nullptr;
    VisionRuntime* vision_rt = nullptr;
    const std::string* origin = nullptr;
    const ParsedCompletionRequest* parsed = nullptr;
};

struct MultiModalResponseData {
    std::string cmpl_id;
    std::string reply_text;
    CANN_LMEngine_Status status = CANN_LM_ENGINE_SUCCESS;
    const CANN_LMEngine_Result* res = nullptr;
    Json usage;
    Json timings;
};

void AssembleMultiModalFeatures(const std::vector<CachedVisionFeature>& slot_results,
                                std::vector<uint16_t>& all_features, std::vector<int>& merged_tokens_per_image,
                                std::vector<int32_t>& grid_thw)
{
    const std::size_t num_images = slot_results.size();
    std::size_t total_elems = 0;
    merged_tokens_per_image.reserve(num_images);
    grid_thw.reserve(num_images * 3U);
    for (std::size_t i = 0; i < num_images; ++i) {
        const auto& sr = slot_results[i];
        total_elems += sr.features.size();
        merged_tokens_per_image.push_back((sr.grid_h / 2) * (sr.grid_w / 2));
        grid_thw.push_back(1);
        grid_thw.push_back(sr.grid_h);
        grid_thw.push_back(sr.grid_w);
    }
    all_features.reserve(total_elems);
    for (std::size_t i = 0; i < num_images; ++i) {
        all_features.insert(all_features.end(), slot_results[i].features.begin(), slot_results[i].features.end());
    }
}

void SendMultiModalNonStream(const MultiModalRequestCtx& ctx, const MultiModalResponseData& data)
{
    const ParsedCompletionRequest& parsed = *ctx.parsed;
    std::string finish_str = FinishReasonToStr(data.status, data.res->finish_reason);
    Json message;
    if (!parsed.prompt_meta.structured_chat) {
        message = Json{{"role", "assistant"}, {"content", data.reply_text}};
    } else {
        const ThinkSplitView think = SplitQwen4ThinkStream(data.reply_text, parsed.prompt_meta.prefilled_think, true);
        const ToolCallParseView tc = ParseQwen4ToolCalls(think.text, "call_" + data.cmpl_id, true,
                                                         parsed.prompt_meta.tool_param_types);
        const std::string clean_content = TrimAsciiWhitespace(tc.content);
        const std::string clean_reasoning = TrimAsciiWhitespace(think.reasoning);
        message = Json{{"role", "assistant"}};
        message["content"] = (clean_content.empty() && !tc.tool_calls.empty()) ? Json(nullptr) : Json(clean_content);
        if (!clean_reasoning.empty()) {
            message["reasoning_content"] = clean_reasoning;
        }
        if (!tc.tool_calls.empty()) {
            message["tool_calls"] = tc.tool_calls;
            if (finish_str == "stop") {
                finish_str = "tool_calls";
            }
        }
    }
    Json resp = {
        {"id", data.cmpl_id},
        {"object", "chat.completion"},
        {"model", ctx.opts->model_id},
        {"choices", Json::array({Json{{"index", 0}, {"message", message}, {"finish_reason", finish_str}}})},
        {"usage", data.usage},
        {"timings", data.timings},
    };
    SendHttpJson(ctx.fd, 200, "OK", DumpJsonSafe(resp), *ctx.origin);
}

void SendMultiModalStream(const MultiModalRequestCtx& ctx, const MultiModalResponseData& data)
{
    const ParsedCompletionRequest& parsed = *ctx.parsed;
    StreamState st{};
    st.client_fd = ctx.fd;
    st.origin = *ctx.origin;
    st.model_id = ctx.opts->model_id;
    st.cmpl_id = data.cmpl_id;
    st.structured_chat = parsed.prompt_meta.structured_chat;
    st.prefilled_think = parsed.prompt_meta.prefilled_think;
    st.tool_param_types = parsed.prompt_meta.tool_param_types;
    std::lock_guard<std::mutex> send_lk(st.send_mutex);
    if (!SendSseHeaderLocked(&st)) {
        return;
    }
    if (!data.reply_text.empty()) {
        if (!st.structured_chat) {
            SendSseDeltaLocked(&st, data.reply_text);
        } else {
            st.raw_acc = data.reply_text;
            st.emitted_bytes = data.reply_text.size();
            EmitStructuredStreamDeltasLocked(&st, true);
        }
    }
    if (st.disconnected.load()) {
        return;
    }
    std::string finish_str = FinishReasonToStr(data.status, data.res->finish_reason);
    if (st.structured_chat && st.sent_tool_calls > 0U && finish_str == "stop") {
        finish_str = "tool_calls";
    }
    Json end_chunk = {
        {"id", data.cmpl_id},
        {"object", "chat.completion.chunk"},
        {"model", ctx.opts->model_id},
        {"choices", Json::array({Json{{"index", 0}, {"delta", Json::object()}, {"finish_reason", finish_str}}})},
        {"usage", data.usage},
        {"timings", data.timings},
    };
    SendHttpChunk(ctx.fd, "data: " + DumpJsonSafe(end_chunk) + "\n\n");
    SendHttpChunk(ctx.fd, "data: [DONE]\n\n");
    SendAll(ctx.fd, "0\r\n\r\n");
}

bool ValidateMultiModalPreconditions(const MultiModalRequestCtx& ctx)
{
    if (ctx.vision_rt == nullptr || !ctx.vision_rt->enabled || ctx.vision_rt->buckets.empty()) {
        const char*
            msg = R"json({"error":{"message":"vision model not loaded (pass --vision-dir or place vision.omc)"}})json";
        SendHttpJson(ctx.fd, 400, "Bad Request", msg, *ctx.origin);
        return false;
    }
    if (ctx.parsed->image_urls.size() != ctx.parsed->image_slot_offsets.size()) {
        SendHttpJson(ctx.fd, 400, "Bad Request", R"({"error":{"message":"internal image slot count mismatch"}})",
                     *ctx.origin);
        return false;
    }
    return true;
}

struct MultiModalExecInputs {
    std::string cmpl_id;
    const VisionBatch* batch = nullptr;
    Clock::time_point req_t0{};
    std::string expanded_prompt;
    std::vector<uint16_t> all_features;
    std::vector<int32_t> grid_thw;
};

struct MultiModalRunOutcome {
    CANN_LMEngine_Status status = CANN_LM_ENGINE_SUCCESS;
    const CANN_LMEngine_Result* res = nullptr;
    Json usage;
    double llm_ms = 0.0;
    double total_ms = 0.0;
};

void FinalizeMultiModalResponse(const MultiModalRequestCtx& ctx, const MultiModalExecInputs& in,
                                const MultiModalRunOutcome& outcome)
{
    if (outcome.status == CANN_LM_ENGINE_CANCELED) {
        SendHttpJson(ctx.fd, 503, "Service Unavailable", R"({"error":{"message":"request canceled"}})", *ctx.origin);
        return;
    }
    if (outcome.status != CANN_LM_ENGINE_SUCCESS) {
        const std::string msg = "ExecutorGenerateMultiModal failed (status=" + std::to_string(outcome.status) + ")";
        SendHttpJson(ctx.fd, 500, "Internal Server Error", MakeErrorJsonBody(msg), *ctx.origin);
        return;
    }
    std::string reply_text = (outcome.res->text != nullptr) ? std::string(outcome.res->text) : std::string();
    reply_text.resize(LongestValidUtf8Prefix(reply_text));
    const Json timings = {
        {"vision_load_ms", in.batch->load_ms},
        {"vision_ms", in.batch->encode_ms},
        {"vision_cache_hits", in.batch->hits},
        {"vision_cache_misses", in.batch->misses},
        {"llm_ms", outcome.llm_ms},
        {"total_ms", outcome.total_ms},
    };
    const MultiModalResponseData data{in.cmpl_id,  std::move(reply_text), outcome.status,
                                      outcome.res, outcome.usage,         timings};
    if (!ctx.parsed->stream) {
        SendMultiModalNonStream(ctx, data);
    } else {
        SendMultiModalStream(ctx, data);
    }
}

void DispatchMultiModalResult(const MultiModalRequestCtx& ctx, MultiModalExecInputs& in)
{
    const ParsedCompletionRequest& parsed = *ctx.parsed;
    int32_t grid_dims[2] = {static_cast<int32_t>(parsed.image_urls.size()), 3};
    CANN_LMEngine_Tensor control{};
    control.name = "mrope_grid_thw";
    control.dtype = CANN_LM_ENGINE_TENSOR_INT32;
    control.dimensions = grid_dims;
    control.rank = 2;
    control.data = CANN_LMEngine_Buffer{in.grid_thw.data(), in.grid_thw.size() * sizeof(int32_t)};
    CANN_LMEngine_ModalityEmbedding embedding{};
    embedding.tag = CANN_LM_ENGINE_MODALITY_IMAGE;
    embedding.dtype = CANN_LM_ENGINE_EMBEDDING_FP16;
    embedding.embedding = CANN_LMEngine_Buffer{in.all_features.data(), in.all_features.size() * sizeof(uint16_t)};
    CANN_LMEngine_Prompt mm_prompt{};
    mm_prompt.text = in.expanded_prompt.c_str();
    mm_prompt.embeddings = &embedding;
    mm_prompt.embeddings_count = 1;
    mm_prompt.graph_inputs = &control;
    mm_prompt.graph_inputs_count = 1;

    CANN_LMEngine_Result res{};
    PromptUsageScope usageScope;
    const auto llm_t0 = Clock::now();
    const CANN_LMEngine_Status status = CANN_LMEngine_ExecutorGenerateMultiModal(ctx.exec, &mm_prompt, &parsed.sp,
                                                                                 &parsed.ro, &res);
    const auto done_time = Clock::now();
    const double llm_ms = ElapsedMs(llm_t0, done_time);
    const double total_ms = ElapsedMs(in.req_t0, done_time);
    std::printf("REQ_DONE id=%s stream=%d images=%zu vision_cache_hits=%zu vision_cache_misses=%zu "
                "vision_load_ms=%.1f vision_ms=%.1f llm_ms=%.1f total_ms=%.1f tokens=%zu finish=%s status=%d\n",
                in.cmpl_id.c_str(), parsed.stream ? 1 : 0, parsed.image_urls.size(), in.batch->hits, in.batch->misses,
                in.batch->load_ms, in.batch->encode_ms, llm_ms, total_ms, res.token_ids_count,
                FinishReasonToStr(status, res.finish_reason), status);
    std::fflush(stdout);
    const MultiModalRunOutcome outcome{status, &res, CompletionUsage(usageScope.counts, res.token_ids_count), llm_ms,
                                       total_ms};
    FinalizeMultiModalResponse(ctx, in, outcome);
    CANN_LMEngine_ResultDestroy(&res);
}

void ExecuteAndRespondMultiModal(const MultiModalRequestCtx& ctx)
{
    const auto req_t0 = Clock::now();
    const std::string cmpl_id = "chatcmpl-" + std::to_string(g_next_cmpl_id.fetch_add(1, std::memory_order_relaxed));
    if (!ValidateMultiModalPreconditions(ctx)) {
        return;
    }
    const ParsedCompletionRequest& parsed = *ctx.parsed;
    VisionBatch batch;
    if (!PrepareVisionBatch(ctx.fd, ctx.vision_rt, parsed.image_urls, batch)) {
        if (batch.error_code) {
            const char* reason = batch.error_code == 400 ? "Bad Request" : "Internal Server Error";
            SendHttpJson(ctx.fd, batch.error_code, reason, batch.error_body, *ctx.origin);
        }
        return;
    }
    MultiModalExecInputs in{};
    in.cmpl_id = cmpl_id;
    in.batch = &batch;
    in.req_t0 = req_t0;
    std::vector<int> merged_tokens_per_image;
    AssembleMultiModalFeatures(batch.features, in.all_features, merged_tokens_per_image, in.grid_thw);
    in.expanded_prompt = AssembleQwen4MultiModalPrompt(parsed.prompt, parsed.image_slot_offsets,
                                                       merged_tokens_per_image);
    DispatchMultiModalResult(ctx, in);
}

// The HTTP worker is tracked by DrainActiveClients. Reply before doing the speculative work.
// Bound queued bodies and let real requests acquire the device first.
std::atomic<unsigned> g_prefetch_pending{0};
std::atomic<unsigned> g_foreground{0};
struct RequestCounter {
    std::atomic<unsigned>& count;

    explicit RequestCounter(std::atomic<unsigned>& n) : count(n) { ++count; }
    RequestCounter(const RequestCounter&) = delete;
    RequestCounter& operator=(const RequestCounter&) = delete;
    RequestCounter(RequestCounter&&) = delete;
    RequestCounter& operator=(RequestCounter&&) = delete;
    ~RequestCounter() { --count; }
};

bool ParseVisionPrefetchUrls(int fd, const HttpRequest& req, std::vector<std::string>& urls)
{
    const Json data = Json::parse(req.body, nullptr, false);
    if (!data.is_object() || !data.contains("images") || !data["images"].is_array() || data["images"].empty() ||
        data["images"].size() > 4) {
        SendHttpJson(fd, 400, "Bad Request", R"({"error":"expected 1-4 images"})", req.origin);
        return false;
    }
    for (const auto& part : data["images"]) {
        std::string url;
        std::string error;
        if (!part.is_object() || !ExtractImageUrlFromPart(part, "image_url", &url, &error) ||
            url.rfind("data:image/", 0) != 0 || url.find(";base64,") == std::string::npos) {
            SendHttpJson(fd, 400, "Bad Request", R"({"error":"expected inline image_url"})", req.origin);
            return false;
        }
        urls.push_back(std::move(url));
    }
    return true;
}

void RunVisionPrefetchWork(VisionRuntime* rt, const std::vector<std::string>& urls)
{
    try {
        std::unique_lock<std::mutex> gate(g_infer_mutex, std::defer_lock);
        while (g_running.load() && (g_foreground.load() || !gate.try_lock())) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!g_running.load() || !gate.owns_lock()) {
            return;
        }
        const auto avail = ReadMemInfoKb("MemAvailable");
        if (avail < kVisionEphemeralThresholdMiB * 1024) {
            std::fprintf(stderr, "VISION_PREFETCH skipped low memory\n");
            return;
        }
        VisionBatch batch;
        const bool ok = PrepareVisionBatch(-1, rt, urls, batch);
        std::printf("VISION_PREFETCH ok=%d hits=%zu misses=%zu load_ms=%.1f encode_ms=%.1f\n", static_cast<int>(ok),
                    batch.hits, batch.misses, batch.load_ms, batch.encode_ms);
        std::fflush(stdout);
    } catch (...) {
        std::fprintf(stderr, "VISION_PREFETCH failed, chat can retry\n");
    }
}

void HandleVisionPrefetch(int fd, VisionRuntime* rt, const HttpRequest& req)
{
    RequestCounter pending(g_prefetch_pending);
    if (g_prefetch_pending > 2 || !rt || !rt->enabled || !rt->cache_max_entries || rt->buckets.empty()) {
        SendHttpJson(fd, 503, "Service Unavailable", R"({"status":"unavailable"})", req.origin);
        return;
    }
    std::vector<std::string> urls;
    if (!ParseVisionPrefetchUrls(fd, req, urls)) {
        return;
    }
    SendHttpJson(fd, 202, "Accepted", R"({"status":"queued"})", req.origin);
    RunVisionPrefetchWork(rt, urls);
}

void HandleChatCompletions(int fd, CANN_LMEngine_Executor* exec, const ServerOptions& opts, VisionRuntime* vision_rt,
                           const HttpRequest& req)
{
    ParsedCompletionRequest parsed{};
    if (!ParseCompletionRequest(fd, opts, req.body, req.origin, &parsed)) {
        return;
    }
    RequestCounter foreground(g_foreground);
    std::lock_guard<std::mutex> lock(g_infer_mutex);
    if (!g_running.load()) {
        SendHttpJson(fd, 503, "Service Unavailable", R"({"error":{"message":"server shutting down"}})", req.origin);
        return;
    }
    if (!CheckTurnRamGate(fd, opts, parsed.prompt.size(), req.origin)) {
        return;
    }
    if (!parsed.image_urls.empty()) {
        const MultiModalRequestCtx mm_ctx{fd, exec, &opts, vision_rt, &req.origin, &parsed};
        ExecuteAndRespondMultiModal(mm_ctx);
        return;
    }
    ExecuteAndRespondCompletion(fd, exec, opts, req.origin, parsed);
}

struct ClientSlotGuard {
    ~ClientSlotGuard()
    {
        {
            std::lock_guard<std::mutex> lk(g_clients_mutex);
            if (g_active_clients > 0) {
                --g_active_clients;
            }
        }
        g_clients_cv.notify_all();
    }
};

void ServeClient(int client_fd, CANN_LMEngine_Executor* exec, ServerOptions opts, VisionRuntime* vision_rt)
{
    ClientSlotGuard slot_guard;
    try {
        int one = 1;
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval snd_tv {};
        snd_tv.tv_sec = kClientSendTimeoutSec;
        snd_tv.tv_usec = 0;
        ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

        HttpRequest req{};
        std::string read_err;
        const HttpReadStatus read_st = ReadHttpRequest(client_fd, &req, &read_err);
        if (read_st != HttpReadStatus::kOk) {
            if (read_st == HttpReadStatus::kBadRequest) {
                SendHttpJson(client_fd, 400, "Bad Request",
                             DumpJsonSafe(Json{{"error", {{"message", read_err.empty() ? "bad request" : read_err}}}}),
                             req.origin);
            } else if (read_st == HttpReadStatus::kPayloadTooLarge) {
                SendHttpJson(
                    client_fd, 413, "Payload Too Large",
                    DumpJsonSafe(Json{{"error", {{"message", read_err.empty() ? "payload too large" : read_err}}}}),
                    req.origin);
            } else if (read_st == HttpReadStatus::kHeaderTooLarge) {
                SendHttpJson(client_fd, 431, "Request Header Fields Too Large",
                             R"({"error":{"message":"request headers too large"}})", req.origin);
            }
            ::close(client_fd);
            return;
        }

        if (req.method == "OPTIONS") {
            SendCorsNoContent(client_fd, req.origin);
        } else if (!CheckBearerAuth(req.authorization, opts.auth_token)) {
            SendHttpJson(client_fd, 401, "Unauthorized", R"({"error":{"message":"unauthorized"}})", req.origin,
                         "WWW-Authenticate: Bearer");
        } else if (req.method == "GET" && req.path == "/health") {
            Json health = {
                {"status", "ok"},
                {"model", opts.model_id},
                {"model_dir", opts.resolved_model_dir},
                {"vision", vision_rt != nullptr && vision_rt->enabled},
            };
            if (vision_rt != nullptr && vision_rt->enabled) {
                const int gh = vision_rt->grid_h.load(std::memory_order_relaxed);
                const int gw = vision_rt->grid_w.load(std::memory_order_relaxed);
                health["vision_ephemeral"] = vision_rt->ephemeral;
                health["vision_grid"] = Json::array({gh, gw});
                health["vision_tokens"] = (gh / 2) * (gw / 2);
                Json buckets_json = Json::array();
                {
                    std::lock_guard<std::mutex> meta_lk(vision_rt->meta_mutex);
                    for (const auto& b : vision_rt->buckets) {
                        buckets_json.push_back(Json::array({b.grid_h, b.grid_w}));
                    }
                }
                health["vision_buckets"] = std::move(buckets_json);
                health["vision_cache_entries"] = vision_rt->cache_entries.load(std::memory_order_relaxed);
                health["vision_prefetch_pending"] = g_prefetch_pending.load();
                health["vision_cache_capacity"] = vision_rt->cache_max_entries;
                health["vision_cache_bytes"] = vision_rt->cache_bytes.load(std::memory_order_relaxed);
            }
            SendHttpJson(client_fd, 200, "OK", DumpJsonSafe(health), req.origin);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            Json list = {{"object", "list"}, {"data", Json::array({Json{{"id", opts.model_id}, {"object", "model"}}})}};
            SendHttpJson(client_fd, 200, "OK", DumpJsonSafe(list), req.origin);
        } else if (req.method == "POST" && req.path == "/v1/vision/prefetch") {
            HandleVisionPrefetch(client_fd, vision_rt, req);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            HandleChatCompletions(client_fd, exec, opts, vision_rt, req);
        } else {
            SendHttpJson(client_fd, 404, "Not Found", R"({"error":{"message":"not found"}})", req.origin);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: ServeClient uncaught exception: %s\n", e.what());
        SendHttpJson(client_fd, 500, "Internal Server Error",
                     DumpJsonSafe(Json{{"error", {{"message", std::string("internal error: ") + e.what()}}}}));
    } catch (...) {
        std::fprintf(stderr, "ERROR: ServeClient unknown exception\n");
        SendHttpJson(client_fd, 500, "Internal Server Error", R"({"error":{"message":"internal server error"}})");
    }
    ::close(client_fd);
}

void PrintHelp(const char* prog)
{
    std::printf(
        "Usage: %s [options]\n"
        "  --model-dir <dir>         Model directory (default: .)\n"
        "  --model-id <id>           Override model ID reported by /health & /v1/models (default: basename of "
        "--model-dir)\n"
        "  --port <port>             HTTP listen port (default: 11437)\n"
        "  --shared <0|1>            isEnableSharedWeight (default: 1)\n"
        "  --reserve-gib <G>         RAM safety reserve in GiB (default: 2.0)\n"
        "  --min-turn-mib <M>        Min MemAvailable in MiB before each turn (default: 512)\n"
        "  --oom-score-adj <N>       /proc/self/oom_score_adj (-1000..1000, 0/disable=skip, default: 900)\n"
        "  --no-think [0|1]          Close empty <think> block after assistant tag (default: 0)\n"
        "  --think                   Enable thinking mode (equivalent to --no-think 0)\n"
        "  --sticky-effort [0|1]     Pin Position-0 reasoning_effort to non-off baseline across turns (default: 0)\n"
        "  --meta-json <path>        Override model.json path\n"
        "  --tokenizer-type <type>   Tokenizer type (default: Qwen)\n"
        "  --auth-token <tok>        Optional Bearer auth token required on API requests\n"
        "  --vision-dir <path>       Optional vision directory (auto-detects <model-dir>/vision/vision.omc)\n"
        "  --vision-ephemeral <mode> Vision RAM mode: auto|0|1 (default: 1, auto if MemAvailable < 1600 MiB)\n"
        "  --vision-cache-entries <N> LRU visual feature cache entries (default: 32, 0=disable, 128 MiB byte cap)\n"
        "  --help                    Show this help\n",
        prog);
}

bool ApplyCliKeyValue(const std::string& arg, const std::string& val, ServerOptions* opts)
{
    if (arg == "--model-dir") {
        opts->model_dir = val;
    } else if (arg == "--model-id") {
        opts->model_id = val;
    } else if (arg == "--port") {
        opts->port = std::atoi(val.c_str());
    } else if (arg == "--shared") {
        opts->shared = (std::atoi(val.c_str()) != 0);
    } else if (arg == "--reserve-gib") {
        opts->reserve_gib = std::atof(val.c_str());
    } else if (arg == "--min-turn-mib") {
        opts->min_turn_mib = std::atof(val.c_str());
    } else if (arg == "--oom-score-adj") {
        if (!ParseOomScoreAdj(val, &opts->oom_score_adj, &opts->oom_score_adj_enabled)) {
            return false;
        }
    } else if (arg == "--meta-json") {
        opts->meta_json = val;
    } else if (arg == "--tokenizer-type") {
        opts->tokenizer_type = val;
    } else if (arg == "--auth-token") {
        opts->auth_token = val;
    } else if (arg == "--vision-dir") {
        opts->vision_dir = val;
    } else if (arg == "--vision-ephemeral") {
        if (!ParseVisionEphemeralMode(val, &opts->vision_ephemeral_mode)) {
            return false;
        }
    } else if (arg == "--vision-cache-entries") {
        std::size_t n = 0;
        if (!ParseStrictDecimalSize(val, &n) || n > 4096U) {
            std::fprintf(stderr, "Invalid --vision-cache-entries value: %s (expected 0..4096)\n", val.c_str());
            return false;
        }
        opts->vision_cache_entries = n;
    } else {
        std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
        return false;
    }
    return true;
}

int ParseCliArgs(int argc, char** argv, ServerOptions* opts, bool* show_help)
{
    *show_help = false;
    int i = 1;
    while (i < argc) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            *show_help = true;
            return 0;
        }
        if (arg == "--think") {
            opts->no_think = false;
            opts->no_think_explicit = false;
            i += 1;
            continue;
        }
        if (arg == "--no-think") {
            const bool has_flag = (i + 1 < argc) &&
                                  (std::strcmp(argv[i + 1], "0") == 0 || std::strcmp(argv[i + 1], "1") == 0);
            opts->no_think = has_flag ? (argv[i + 1][0] != '0') : true;
            opts->no_think_explicit = opts->no_think;
            i += has_flag ? 2 : 1;
            continue;
        }
        if (arg == "--sticky-effort") {
            const bool has_flag = (i + 1 < argc) &&
                                  (std::strcmp(argv[i + 1], "0") == 0 || std::strcmp(argv[i + 1], "1") == 0);
            opts->sticky_effort = has_flag ? (argv[i + 1][0] != '0') : true;
            i += has_flag ? 2 : 1;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
            return 2;
        }
        if (!ApplyCliKeyValue(arg, argv[i + 1], opts)) {
            return 2;
        }
        i += 2;
    }
    return 0;
}

std::string ResolveModelDirPath(const std::string& model_dir)
{
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(model_dir, ec);
    if (ec || p.empty()) {
        p = std::filesystem::path(model_dir).lexically_normal();
    }
    return p.empty() ? model_dir : p.string();
}

std::string DeriveModelIdFromDir(const std::string& resolved_dir)
{
    std::filesystem::path p(resolved_dir);
    std::string base = p.filename().string();
    if (base.empty() || base == "." || base == "/") {
        base = p.parent_path().filename().string();
    }
    return base.empty() ? std::string("cann-local-lm") : base;
}

bool CheckStartupRamGate(const ServerOptions& opts, bool mtp3_active, bool load_decode)
{
    const std::string prefill_omc = opts.model_dir + "/prefill.omc";
    const std::string decode_omc = opts.model_dir + "/decode.omc";
    const uint64_t w_bytes = DirWeightBytes(opts.model_dir + "/weight");
    uint64_t emb_bytes = FileSizeOrZero(opts.model_dir + "/embeddings.bin");
    if (emb_bytes == 0) {
        emb_bytes = FileSizeOrZero(opts.model_dir + "/embeddings.lut12.bin");
    }
    std::string meta_text;
    const bool emb_in_flash = ReadFileToString(opts.meta_json, &meta_text) &&
                              (meta_text.find("in_flash") != std::string::npos);
    uint64_t mtp3_bytes = 0;
    if (mtp3_active) {
        mtp3_bytes = FileSizeOrZero(opts.model_dir + "/verify_s4.omc") +
                     FileSizeOrZero(opts.model_dir + "/mtp_draft.omc") +
                     FileSizeOrZero(opts.model_dir + "/draft_prefill.omc") +
                     FileSizeOrZero(opts.model_dir + "/rotary.bin");
    }
    const uint64_t omc_bytes = FileSizeOrZero(prefill_omc) + (load_decode ? FileSizeOrZero(decode_omc) : 0) +
                               mtp3_bytes;
    const double files_mib = static_cast<double>(w_bytes + (emb_in_flash ? 0 : emb_bytes) + omc_bytes) /
                             (1024.0 * 1024.0);
    const double predicted_mib = files_mib + 512.0;
    const uint64_t mem_total_kb = ReadMemInfoKb("MemTotal");
    const double budget_mib = static_cast<double>(ReadMemInfoKb("MemAvailable")) / 1024.0 - opts.reserve_gib * 1024.0;
    const bool ram_pass = (mem_total_kb == 0) || (predicted_mib <= budget_mib);

    std::printf("CONFIG model_dir=%s model_id=%s port=%d shared=%d mtp3=%d no_think=%d "
                "sticky_effort=%d reserve_gib=%.2f min_turn_mib=%.1f predicted_mib=%.1f "
                "budget_mib=%.1f RAM_GATE=%s\n",
                opts.model_dir.c_str(), opts.model_id.c_str(), opts.port, opts.shared ? 1 : 0, mtp3_active ? 1 : 0,
                opts.no_think ? 1 : 0, opts.sticky_effort ? 1 : 0, opts.reserve_gib, opts.min_turn_mib, predicted_mib,
                budget_mib, ram_pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ram_pass;
}

bool LoadServerExecutor(const ServerOptions& opts, bool load_decode, CANN_LMEngine_Executor** exec_out,
                        CANN_LMEngine_ContextId* ctx_out)
{
    const std::string prefill_omc = opts.model_dir + "/prefill.omc";
    const std::string decode_omc = opts.model_dir + "/decode.omc";
    const std::string weight_dir = opts.model_dir + "/weight";
    const std::string tokenizer_json = opts.model_dir + "/tokenizer.json";

    CANN_LMEngine_ModelArtifact artifact{};
    artifact.prefill_omc_path = prefill_omc.c_str();
    artifact.decode_omc_path = load_decode ? decode_omc.c_str() : nullptr;
    artifact.prefill_weight = weight_dir.c_str();
    artifact.decode_weight = weight_dir.c_str();
    artifact.meta_json_path = opts.meta_json.c_str();
    artifact.isEnableSharedWeight = opts.shared;

    CANN_LMEngine_EngineOptions eopts{};
    eopts.tokenizer_type = opts.tokenizer_type.c_str();
    eopts.tokenizer_path = tokenizer_json.c_str();

    const auto load_t0 = Clock::now();
    CANN_LMEngine_Status st = CANN_LMEngine_ExecutorCreate(&artifact, &eopts, exec_out);
    std::printf("ExecutorCreate_status=%d load_wall_ms=%.2f\n", st, ElapsedMs(load_t0, Clock::now()));
    std::fflush(stdout);
    if (st != CANN_LM_ENGINE_SUCCESS || *exec_out == nullptr) {
        return false;
    }
    st = CANN_LMEngine_ContextCreate(*exec_out, ctx_out);
    if (st != CANN_LM_ENGINE_SUCCESS ||
        CANN_LMEngine_ExecutorSetContext(*exec_out, *ctx_out) != CANN_LM_ENGINE_SUCCESS) {
        std::fprintf(stderr, "ERROR: Context setup failed (%d)\n", st);
        CANN_LMEngine_ExecutorDestroy(*exec_out);
        *exec_out = nullptr;
        return false;
    }
    return true;
}

int CreateLoopbackListener(int port)
{
    const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::perror("socket");
        return -1;
    }
    int reuse = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    // BSD socket bind expects struct sockaddr* for IPv4 sockaddr_in storage.
    if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(listen_fd, 64) < 0) {
        std::perror("bind/listen");
        ::close(listen_fd);
        return -1;
    }
    return listen_fd;
}

bool PrepareServerEnvironment(ServerOptions* opts, bool* mtp3_active)
{
    opts->resolved_model_dir = ResolveModelDirPath(opts->model_dir);
    if (opts->model_id.empty()) {
        opts->model_id = DeriveModelIdFromDir(opts->resolved_model_dir);
    }
    if (opts->meta_json.empty()) {
        opts->meta_json = opts->model_dir + "/model.json";
    }
    if (std::getenv("CANN_LM_PLE_DIR") == nullptr && std::getenv("CANN_LLM_PLE_DIR") == nullptr) {
        std::string ple_dir;
        if (FileSizeOrZero(opts->model_dir + "/ple_meta.json") > 0) {
            ple_dir = opts->model_dir;
        } else if (FileSizeOrZero(opts->model_dir + "/ple/ple_meta.json") > 0) {
            ple_dir = opts->model_dir + "/ple";
        }
        if (!ple_dir.empty()) {
            ::setenv("CANN_LLM_PLE_DIR", ple_dir.c_str(), 1);
            ::setenv("CANN_LM_PLE_DIR", ple_dir.c_str(), 1);
        }
    }
    const bool mtp3_has_files = FileSizeOrZero(opts->model_dir + "/verify_s4.omc") > 0 &&
                                FileSizeOrZero(opts->model_dir + "/mtp_draft.omc") > 0 &&
                                FileSizeOrZero(opts->model_dir + "/draft_prefill.omc") > 0 &&
                                FileSizeOrZero(opts->model_dir + "/rotary.bin") > 0;
    // Check CANN_LM_MTP3 first, falling back to CANN_LLM_MTP3 only if CANN_LM_MTP3 is unset/empty.
    const char* lm_mtp3 = std::getenv("CANN_LM_MTP3");
    const char* llm_mtp3 = std::getenv("CANN_LLM_MTP3");
    const char* mtp3_env = (lm_mtp3 != nullptr && lm_mtp3[0] != '\0') ? lm_mtp3 : llm_mtp3;
    const bool mtp3_disabled = (mtp3_env != nullptr && std::strcmp(mtp3_env, "0") == 0);
    *mtp3_active = mtp3_has_files && !mtp3_disabled;
    if (*mtp3_active) {
        if (lm_mtp3 == nullptr || lm_mtp3[0] == '\0') {
            ::setenv("CANN_LM_MTP3", "1", 1);
        }
        if (llm_mtp3 == nullptr || llm_mtp3[0] == '\0') {
            ::setenv("CANN_LLM_MTP3", "1", 1);
        }
    } else if (mtp3_disabled) {
        ::setenv("CANN_LM_MTP3", "0", 1);
        ::setenv("CANN_LLM_MTP3", "0", 1);
    }
    const bool load_decode = !(*mtp3_active) && FileSizeOrZero(opts->model_dir + "/decode.omc") > 0;
    return CheckStartupRamGate(*opts, *mtp3_active, load_decode);
}

void RunAcceptLoop(int listen_fd, CANN_LMEngine_Executor* exec, const ServerOptions& opts, VisionRuntime* vision_rt)
{
    while (g_running.load()) {
        struct pollfd pfd {};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, 200);
        if (prc <= 0) {
            continue;
        }
        const int client_fd = ::accept(listen_fd, nullptr, nullptr);
        if (client_fd < 0) {
            continue;
        }
        bool accepted = false;
        {
            std::lock_guard<std::mutex> lk(g_clients_mutex);
            if (g_running.load() && g_active_clients < kMaxConcurrentClients) {
                ++g_active_clients;
                accepted = true;
            }
        }
        if (!accepted) {
            struct timeval snd_tv {};
            snd_tv.tv_sec = 2;
            ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
            SendHttpJson(client_fd, 503, "Service Unavailable",
                         R"({"error":{"message":"server busy: too many concurrent connections"}})");
            ::close(client_fd);
            continue;
        }
        try {
            std::thread(ServeClient, client_fd, exec, opts, vision_rt).detach();
        } catch (const std::exception&) {
            {
                std::lock_guard<std::mutex> lk(g_clients_mutex);
                if (g_active_clients > 0) {
                    --g_active_clients;
                }
            }
            g_clients_cv.notify_all();
            SendHttpJson(client_fd, 503, "Service Unavailable",
                         R"({"error":{"message":"failed to spawn client worker"}})");
            ::close(client_fd);
        }
    }
}

void DrainActiveClients(CANN_LMEngine_Executor* exec, CANN_LMEngine_ContextId ctx_id)
{
    // Cancel any active context generation so waiting threads finish promptly.
    CANN_LMEngine_ContextCancel(exec, ctx_id);
    std::unique_lock<std::mutex> lk(g_clients_mutex);
    g_clients_cv.wait(lk, [] { return g_active_clients == 0; });
}

} // namespace

int main(int argc, char** argv)
{
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);

    ServerOptions opts{};
    bool show_help = false;
    if (ParseCliArgs(argc, argv, &opts, &show_help) != 0) {
        return 2;
    }
    if (show_help) {
        PrintHelp(argv[0]);
        return 0;
    }
    ApplyOomScoreAdj(opts.oom_score_adj, opts.oom_score_adj_enabled);
    bool mtp3_active = false;
    if (!PrepareServerEnvironment(&opts, &mtp3_active)) {
        return 3;
    }
    const bool load_decode = !mtp3_active && FileSizeOrZero(opts.model_dir + "/decode.omc") > 0;
    CANN_LMEngine_Executor* exec = nullptr;
    CANN_LMEngine_ContextId ctx_id = 0;
    if (!LoadServerExecutor(opts, load_decode, &exec, &ctx_id)) {
        return 1;
    }
    VisionRuntime vision_rt{};
    InitServerVision(opts, &vision_rt);
    const int listen_fd = CreateLoopbackListener(opts.port);
    if (listen_fd < 0) {
        if (vision_rt.resident_vision != nullptr) {
            CANN_LMEngine_VisionDestroy(vision_rt.resident_vision);
            vision_rt.resident_vision = nullptr;
        }
        CANN_LMEngine_ContextDestroy(exec, ctx_id);
        CANN_LMEngine_ExecutorDestroy(exec);
        return 1;
    }
    std::printf("READY http://127.0.0.1:%d model=%s vision=%d\n", opts.port, opts.model_id.c_str(),
                vision_rt.enabled ? 1 : 0);
    std::fflush(stdout);
    RunAcceptLoop(listen_fd, exec, opts, &vision_rt);
    ::close(listen_fd);
    DrainActiveClients(exec, ctx_id);
    if (vision_rt.resident_vision != nullptr) {
        CANN_LMEngine_VisionDestroy(vision_rt.resident_vision);
        vision_rt.resident_vision = nullptr;
    }
    CANN_LMEngine_ContextDestroy(exec, ctx_id);
    CANN_LMEngine_ExecutorDestroy(exec);
    return 0;
}
