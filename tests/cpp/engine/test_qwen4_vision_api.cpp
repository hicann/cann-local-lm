// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev;
    ScopedEnvVar(const char* k, const char* v) : name(k)
    {
        if (const char* old = std::getenv(k); old != nullptr) {
            had_prev = true;
            prev = old;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnvVar()
    {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct TempOmcFile {
    std::string path;
    TempOmcFile()
    {
        path = "/tmp/ut_qwen4_vision_" + std::to_string(::getpid()) + ".omc";
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        const char dummy[64] = "DUMMY_VISION_OMC_PAYLOAD";
        ofs.write(dummy, sizeof(dummy));
    }
    ~TempOmcFile() { std::remove(path.c_str()); }
};

uint16_t ExpectedStubWord(uint32_t seed, size_t r, size_t c)
{
    return static_cast<uint16_t>((seed + r * 257u + c) & 0xFFFFu);
}

TEST(Qwen4VisionApiTest, Qwen4SingleInput2DOutputAndDefaultFeatureRows)
{
    ScopedEnvVar mode("STUB_VISION_MODE", "qwen4");
    TempOmcFile omc;
    const CANN_LMEngine_VisionArtifact art{omc.path.c_str(), "/tmp"};
    CANN_LMEngine_Vision* vision = nullptr;
    ASSERT_EQ(CANN_LMEngine_VisionCreate(&art, &vision), CANN_LM_ENGINE_SUCCESS);
    ASSERT_NE(vision, nullptr);

    size_t in_bytes = 0;
    ASSERT_EQ(CANN_LMEngine_VisionGetInputBytes(vision, &in_bytes), CANN_LM_ENGINE_SUCCESS);
    constexpr size_t kQwen4InBytes = 576u * 1536u * sizeof(uint16_t);
    constexpr size_t kQwen4Rows = 144u;
    constexpr size_t kQwen4Hidden = 2048u;
    constexpr size_t kQwen4RowBytes = kQwen4Hidden * sizeof(uint16_t);
    EXPECT_EQ(in_bytes, kQwen4InBytes);

    std::vector<uint8_t> in_buf(in_bytes, 0x3Au);
    in_buf.front() = 0x11u;
    in_buf.back() = 0x22u;
    const uint32_t expected_seed = 0x11u + 0x22u * 17u + 3u;

    // feature_rows == 0 must default to max_feature_rows (144)
    std::vector<uint16_t> out_full(kQwen4Rows * kQwen4Hidden, 0);
    const CANN_LMEngine_VisionCrop crop_default{{in_buf.data(), in_buf.size()}, 0};
    ASSERT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_default, out_full.data(), out_full.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(out_full[0], ExpectedStubWord(expected_seed, 0, 0));
    EXPECT_EQ(out_full[17 * kQwen4Hidden + 123], ExpectedStubWord(expected_seed, 17, 123));
    EXPECT_EQ(out_full[143 * kQwen4Hidden + 2047], ExpectedStubWord(expected_seed, 143, 2047));

    // Partial feature_rows = 16 must write only 16 rows and leave trailing guard bytes untouched
    constexpr size_t kPartialRows = 16u;
    std::vector<uint16_t> out_partial((kPartialRows + 2u) * kQwen4Hidden, 0xBEEFu);
    const CANN_LMEngine_VisionCrop crop_partial{{in_buf.data(), in_buf.size()}, static_cast<uint32_t>(kPartialRows)};
    ASSERT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_partial, out_partial.data(), kPartialRows * kQwen4RowBytes),
              CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(out_partial[15 * kQwen4Hidden + 2047], ExpectedStubWord(expected_seed, 15, 2047));
    EXPECT_EQ(out_partial[16 * kQwen4Hidden], 0xBEEFu);

    // Bounds & argument validation
    EXPECT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_partial, out_partial.data(), kPartialRows * kQwen4RowBytes - 1),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
    const CANN_LMEngine_VisionCrop crop_over{{in_buf.data(), in_buf.size()}, 145};
    EXPECT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_over, out_full.data(), out_full.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
    const CANN_LMEngine_VisionCrop crop_bad_in{{in_buf.data(), in_buf.size() - 2}, 144};
    EXPECT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_bad_in, out_full.data(), out_full.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_INVALID_ARGUMENT);

    CANN_LMEngine_VisionDestroy(vision);
}

TEST(Qwen4VisionApiTest, Qwen4SingleInput4DTrailingSingletonDims)
{
    ScopedEnvVar mode("STUB_VISION_MODE", "qwen4_4d");
    TempOmcFile omc;
    const CANN_LMEngine_VisionArtifact art{omc.path.c_str(), "/tmp"};
    CANN_LMEngine_Vision* vision = nullptr;
    ASSERT_EQ(CANN_LMEngine_VisionCreate(&art, &vision), CANN_LM_ENGINE_SUCCESS);
    ASSERT_NE(vision, nullptr);

    size_t in_bytes = 0;
    ASSERT_EQ(CANN_LMEngine_VisionGetInputBytes(vision, &in_bytes), CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(in_bytes, 576u * 1536u * sizeof(uint16_t));

    std::vector<uint8_t> in_buf(in_bytes, 0x05u);
    std::vector<uint16_t> out(144u * 2048u, 0);
    const CANN_LMEngine_VisionCrop crop{{in_buf.data(), in_buf.size()}, 144};
    ASSERT_EQ(CANN_LMEngine_VisionEncode(vision, &crop, out.data(), out.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_SUCCESS);
    const uint32_t expected_seed = 0x05u + 0x05u * 17u + 3u;
    EXPECT_EQ(out[0], ExpectedStubWord(expected_seed, 0, 0));
    CANN_LMEngine_VisionDestroy(vision);
}

TEST(Qwen4VisionApiTest, MiniCpmVSixInputs3DOutputBackwardCompat)
{
    ScopedEnvVar mode("STUB_VISION_MODE", "minicpmv");
    TempOmcFile omc;
    const CANN_LMEngine_VisionArtifact art{omc.path.c_str(), "/tmp"};
    CANN_LMEngine_Vision* vision = nullptr;
    ASSERT_EQ(CANN_LMEngine_VisionCreate(&art, &vision), CANN_LM_ENGINE_SUCCESS);
    ASSERT_NE(vision, nullptr);

    // 6 inputs in stub: {2*8, 3*8, 4*8, 4*4, 5*8, 6*8} FP16 words = 176 words = 352 bytes
    constexpr size_t kExpectedInBytes = (16u + 24u + 32u + 16u + 40u + 48u) * sizeof(uint16_t);
    size_t in_bytes = 0;
    ASSERT_EQ(CANN_LMEngine_VisionGetInputBytes(vision, &in_bytes), CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(in_bytes, kExpectedInBytes);

    // Fill input buffer in ascending OMC input name order (in_0, in_1, in_2, in_3, in_4, in_5)
    std::vector<uint8_t> in_buf;
    const size_t sorted_sizes[6] = {32u, 48u, 64u, 32u, 80u, 96u};
    const uint8_t tags[6] = {0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u};
    for (int k = 0; k < 6; ++k) {
        in_buf.insert(in_buf.end(), sorted_sizes[k], tags[k]);
    }
    ASSERT_EQ(in_buf.size(), kExpectedInBytes);

    // OMC port order in stub is [in_2, in_0, in_5, in_1, in_4, in_3] -> tags [0x30, 0x10, 0x60, 0x20, 0x50, 0x40]
    const uint8_t port_tags[6] = {0x30u, 0x10u, 0x60u, 0x20u, 0x50u, 0x40u};
    uint32_t expected_seed = 0;
    for (int i = 0; i < 6; ++i) {
        expected_seed = expected_seed * 131u + port_tags[i] + port_tags[i] * 17u + static_cast<uint32_t>(i + 1) * 3u;
    }

    constexpr size_t kRows = 72u;
    constexpr size_t kHidden = 1024u;
    std::vector<uint16_t> out(kRows * kHidden, 0);
    const CANN_LMEngine_VisionCrop crop{{in_buf.data(), in_buf.size()}, 72};
    ASSERT_EQ(CANN_LMEngine_VisionEncode(vision, &crop, out.data(), out.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(out[0], ExpectedStubWord(expected_seed, 0, 0));
    EXPECT_EQ(out[71 * kHidden + 1023], ExpectedStubWord(expected_seed, 71, 1023));

    // feature_rows == 0 defaults to 72
    std::fill(out.begin(), out.end(), 0);
    const CANN_LMEngine_VisionCrop crop_zero{{in_buf.data(), in_buf.size()}, 0};
    ASSERT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_zero, out.data(), out.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(out[71 * kHidden + 1023], ExpectedStubWord(expected_seed, 71, 1023));

    // Reject feature_rows > 72
    const CANN_LMEngine_VisionCrop crop_over{{in_buf.data(), in_buf.size()}, 73};
    EXPECT_EQ(CANN_LMEngine_VisionEncode(vision, &crop_over, out.data(), out.size() * sizeof(uint16_t)),
              CANN_LM_ENGINE_INVALID_ARGUMENT);

    CANN_LMEngine_VisionDestroy(vision);
}

TEST(Qwen4VisionApiTest, RejectsInvalidOutputBatchDimension)
{
    ScopedEnvVar mode("STUB_VISION_MODE", "bad_out");
    TempOmcFile omc;
    const CANN_LMEngine_VisionArtifact art{omc.path.c_str(), "/tmp"};
    CANN_LMEngine_Vision* vision = nullptr;
    EXPECT_EQ(CANN_LMEngine_VisionCreate(&art, &vision), CANN_LM_ENGINE_FAILURE);
    EXPECT_EQ(vision, nullptr);
}

} // namespace
