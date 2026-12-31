#pragma once
// Single source of truth for KirinX90 v70 on-device model, sidecar, prompt, and OMC paths.
// Zero getenv() calls (R3 ratchet compliant) and zero cross-layer symbols (G5/G6 compliant).

#include <string>
#include <unistd.h>

namespace v70paths {

inline constexpr const char* kSharedDataRoot = "/data/storage/el2/base/files/ar_v64";
inline constexpr const char* kModelRootSubdir = "/ar_v64";

// OMC directories under data root (canonical name first, legacy staged name as fallback).
inline constexpr const char* kOmcDecodeCanon = "/omc_dec_v70";
inline constexpr const char* kOmcPrefillCanon = "/omc_pf_v70";
inline constexpr const char* kOmcDecodeLegacy = "/v70_m2_decode_36f19";
inline constexpr const char* kOmcPrefillLegacy = "/v70_m6_e2e_36f19";

// Model weight bank directories under data root.
inline constexpr const char* kLowIoV2Subdir = "/t00_w3_g128_lowio_v2";
inline constexpr const char* kLegacyW3Subdir = "/t00_w3_g128_v70";
inline constexpr const char* kPromptsSubdir = "/prompts";

// Sidecars and draft packages.
inline constexpr const char* kVocabFile = "/ar_vocab.bin";
inline constexpr const char* kEmbedF16File = "/ar_embed_f16.bin";
inline constexpr const char* kSparseIndexer = "/ar_sparse_indexer.bin";
inline constexpr const char* kDf2G2BankRel = "/t00_w3_g128_lowio_v2/df2_g2_aw4g128_bank.bin";
inline constexpr const char* kDf2G2AuxRel = "/t00_w3_g128_lowio_v2/df2_g2_fp32_aux.bin";
inline constexpr const char* kDf2G2SelectorRel = "/t00_w3_g128_lowio_v2/df2_g2_selector_q8.bin";
inline constexpr const char* kDf2T57BankRel = "/df2_t00574080_aw4g128_bank.bin";
inline constexpr const char* kDf2T57AuxRel = "/df2_t00574080_fp32_aux.bin";
inline constexpr const char* kDf2T57SelectorRel = "/df2_t00574080_selector_q8.bin";
inline constexpr const char* kDf2T57SubBankRel = "/t57_v66/df2_t00574080_aw4g128_bank.bin";
inline constexpr const char* kDf2T57SubAuxRel = "/t57_v66/df2_t00574080_fp32_aux.bin";
inline constexpr const char* kDf2T57SubSelRel = "/t57_v66/df2_t00574080_selector_q8.bin";
inline constexpr const char* kDf2HybBankRel = "/df2_v64_bf16_hyb_bank.bin";
inline constexpr const char* kDf2HybAuxRel = "/df2_bf16_fp32_aux.bin";
inline constexpr const char* kDf2HybSelectorRel = "/df2_selector_codebooks_q8.bin";

inline std::string resolveDf2Bank(const std::string& base, bool isT57)
{
    if (!isT57)
        return base + kDf2HybBankRel;
    if (::access((base + kDf2G2BankRel).c_str(), R_OK) == 0)
        return base + kDf2G2BankRel;
    if (::access((base + kDf2T57BankRel).c_str(), R_OK) == 0)
        return base + kDf2T57BankRel;
    return base + kDf2T57SubBankRel;
}

inline std::string resolveDf2Aux(const std::string& base, bool isT57)
{
    if (!isT57)
        return base + kDf2HybAuxRel;
    if (::access((base + kDf2G2AuxRel).c_str(), R_OK) == 0)
        return base + kDf2G2AuxRel;
    if (::access((base + kDf2T57AuxRel).c_str(), R_OK) == 0)
        return base + kDf2T57AuxRel;
    return base + kDf2T57SubAuxRel;
}

inline std::string resolveDf2Selector(const std::string& base, bool isT57)
{
    if (!isT57)
        return base + kDf2HybSelectorRel;
    if (::access((base + kDf2G2SelectorRel).c_str(), R_OK) == 0)
        return base + kDf2G2SelectorRel;
    if (::access((base + kDf2T57SelectorRel).c_str(), R_OK) == 0)
        return base + kDf2T57SelectorRel;
    return base + kDf2T57SubSelRel;
}

inline bool hasT57Draft(const std::string& base)
{
    return (::access(resolveDf2Bank(base, true).c_str(), R_OK) == 0) &&
           (::access(resolveDf2Aux(base, true).c_str(), R_OK) == 0) &&
           (::access(resolveDf2Selector(base, true).c_str(), R_OK) == 0);
}

inline std::string resolveDecodeOmcDir(const std::string& base)
{
    const std::string canon = base + kOmcDecodeCanon;
    if (::access(canon.c_str(), R_OK) == 0)
        return canon;
    return base + kOmcDecodeLegacy;
}

inline std::string resolvePrefillOmcDir(const std::string& base)
{
    const std::string canon = base + kOmcPrefillCanon;
    if (::access(canon.c_str(), R_OK) == 0)
        return canon;
    return base + kOmcPrefillLegacy;
}

inline std::string resolveDataRoot(const std::string& filesDir, bool* usedSharedOut = nullptr)
{
    const std::string shared = kSharedDataRoot;
    const bool staged = (::access((shared + kOmcDecodeCanon).c_str(), R_OK) == 0) ||
                        (::access((shared + kOmcDecodeLegacy).c_str(), R_OK) == 0);
    if (usedSharedOut)
        *usedSharedOut = staged;
    return staged ? shared : (filesDir + kModelRootSubdir);
}

inline bool hasLowIoV2Package(const std::string& base)
{
    return (::access((base + kLowIoV2Subdir + "/ar_toc.bin").c_str(), R_OK) == 0) &&
           (::access((base + kDf2G2BankRel).c_str(), R_OK) == 0);
}

inline std::string w3BankDir(bool useLowIoV2) { return useLowIoV2 ? kLowIoV2Subdir : kLegacyW3Subdir; }

} // namespace v70paths
