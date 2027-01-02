// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the License for more details.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(__OHOS__) || defined(__linux__)
#include <pthread.h>
#else
#include <thread>
#endif

namespace cann_local_lm::qwen4 {

/// Drop-in std::thread replacement guaranteeing a >= 4 MiB stack on OHOS/Linux.
/// OHOS musl defaults pthread_create stack size to 128 KiB, which overflows in Qwen4 v70
/// CPU QSA sparse indexer and Shared FFN NEON kernels (~160-180 KiB stack frames).
class LargeStackThread {
public:
    static constexpr std::size_t kDefaultStackBytes = 4u * 1024u * 1024u;

    LargeStackThread() noexcept = default;

    template <typename Fn, typename = std::enable_if_t<!std::is_same_v<std::decay_t<Fn>, LargeStackThread>>>
    explicit LargeStackThread(Fn&& fn, std::size_t stack_bytes = kDefaultStackBytes)
    {
        Start(std::function<void()>(std::forward<Fn>(fn)), stack_bytes);
    }

    ~LargeStackThread()
    {
        if (joinable()) {
            join();
        }
    }

    LargeStackThread(const LargeStackThread&) = delete;
    LargeStackThread& operator=(const LargeStackThread&) = delete;

    LargeStackThread(LargeStackThread&& other) noexcept
    {
        MoveFrom(other);
    }

    LargeStackThread& operator=(LargeStackThread&& other) noexcept
    {
        if (this != &other) {
            if (joinable()) {
                join();
            }
            MoveFrom(other);
        }
        return *this;
    }

    bool joinable() const noexcept
    {
#if defined(__OHOS__) || defined(__linux__)
        return active_;
#else
        return thread_.joinable();
#endif
    }

    void join()
    {
#if defined(__OHOS__) || defined(__linux__)
        if (active_) {
            (void)pthread_join(handle_, nullptr);
            active_ = false;
        }
#else
        if (thread_.joinable()) {
            thread_.join();
        }
#endif
    }

private:
#if defined(__OHOS__) || defined(__linux__)
    struct TrampolineArg {
        std::function<void()> fn;
    };

    static void* Trampoline(void* raw)
    {
        std::unique_ptr<TrampolineArg> arg(static_cast<TrampolineArg*>(raw));
        if (arg && arg->fn) {
            arg->fn();
        }
        return nullptr;
    }

    void Start(std::function<void()> fn, std::size_t stack_bytes)
    {
        pthread_attr_t attr;
        if (pthread_attr_init(&attr) != 0) {
            throw std::runtime_error("LargeStackThread: pthread_attr_init failed");
        }
        (void)pthread_attr_setstacksize(&attr, stack_bytes);
        auto arg = std::make_unique<TrampolineArg>(TrampolineArg{std::move(fn)});
        const int rc = pthread_create(&handle_, &attr, &Trampoline, arg.get());
        (void)pthread_attr_destroy(&attr);
        if (rc != 0) {
            throw std::runtime_error("LargeStackThread: pthread_create failed");
        }
        (void)arg.release();
        active_ = true;
    }

    void MoveFrom(LargeStackThread& other) noexcept
    {
        handle_ = other.handle_;
        active_ = other.active_;
        other.active_ = false;
    }

    pthread_t handle_{};
    bool active_ = false;
#else
    void Start(std::function<void()> fn, std::size_t /*stack_bytes*/)
    {
        thread_ = std::thread(std::move(fn));
    }

    void MoveFrom(LargeStackThread& other) noexcept
    {
        thread_ = std::move(other.thread_);
    }

    std::thread thread_;
#endif
};

} // namespace cann_local_lm::qwen4
