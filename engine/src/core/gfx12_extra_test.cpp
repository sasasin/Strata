// src/core/gfx12_extra_test.cpp - the gfx12 extra defaults (gfx12_extra.hpp) and their off switches (no GPU needed).
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/gfx12_extra.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t) if (kv.first == k && kv.second == v) return true;
    return false;
}

int main() {
    using namespace strata::core;
    unset("STRATA_GFX12_DEFAULTS");
    unset("STRATA_DEFAULTS");
    unset("STRATA_HEAD_MIX_MULTI");
    unset("STRATA_TOPK_BATCH");
    unset("STRATA_TOPK_GMAX");
    unset("STRATA_HC_COMBFUSE");
    unset("STRATA_PF_SKIPQ");
    unset("STRATA_SUFFIX_V2");
    unset("STRATA_SUFFIX_SHADOW");
    unset("STRATA_LOOKUP_MAX_T");
    // the exact extra: gfx12 only
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_HEAD_MIX_MULTI", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_TOPK_BATCH", "4"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_TOPK_GMAX", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_SASASIN_ROUTE_V4", "2"));
    for (const char* k : {"STRATA_GR_Q32_TSUM", "STRATA_SASASIN_SHFUSE", "STRATA_SASASIN_PAIR2",
                          "STRATA_SASASIN_SHQ", "STRATA_SASASIN_GU_GRID"})
        CHECK(has(gfx12_exact_extra_env("gfx1201"), k, "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_HC_COMBFUSE", "2"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_PF_SKIPQ", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_PF_ROCR_COPY", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_SASASIN_FASTLOAD", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_SELECT_TERMS", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_SELECT_QT", "2"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_PLE_DEDUP", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_PLE_COMPACT", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_PLE_COPY_STREAM", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_QSA_ROWS", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_ADAPT_LAG", "2"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_QFUSE", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_FUSE_CONVAB", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_KV_PREFETCH", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_CPU_IQ_ALL_EXACT1", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_SUFFIX_V2", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_SUFFIX_SHADOW", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_LOOKUP_MAX_T", "16"));
    CHECK(has(gfx12_exact_extra_env("gfx1200:xnack-"), "STRATA_HEAD_MIX_MULTI", "1"));
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "gfx1010", "", "gfx12010"}) CHECK(gfx12_exact_extra_env(other).empty());
    CHECK(gfx12_exact_extra_env(nullptr).empty());
    // the off switches
    put("STRATA_GFX12_DEFAULTS", "0");
    CHECK(gfx12_exact_extra_env("gfx1201").empty());
    unset("STRATA_GFX12_DEFAULTS");
    CHECK(gfx12_exact_extra_env("gfx1201", true).empty());     // STRATA_DEFAULTS=026
    CHECK(!gfx12_exact_extra_env("gfx1201", false).empty());
    // apply: sets it, keeps a value the user set, does nothing off gfx12 or with the switch off
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") != nullptr && std::string(std::getenv("STRATA_HEAD_MIX_MULTI")) == "1");
    unset("STRATA_HEAD_MIX_MULTI");
    put("STRATA_HEAD_MIX_MULTI", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_HEAD_MIX_MULTI")) == "0");
    unset("STRATA_HEAD_MIX_MULTI");
    apply_arch_defaults("gfx1030", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") == nullptr);
    put("STRATA_GFX12_DEFAULTS", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") == nullptr);
    // STRATA_SASASIN_OPTIN=1: off unless set, gfx12 only, the user's own value wins
    unset("STRATA_SASASIN_OPTIN"); unset("STRATA_PF_F16"); unset("STRATA_PA_I8_G12");
    CHECK(gfx12_sasasin_optin_env("gfx1201").empty());
    put("STRATA_SASASIN_OPTIN", "1");
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_F16", "2"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_DM16", "2"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PA_I8_G12", "3"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_I8_GFX12", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_I8_MIN_N", "512"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_I8_MIN_K", "512"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_I8_MAX_K", "6144"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_I8_BLK", "4"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_SELECT_EXACT_BOUNDARY", "2"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_GFX12_CHUNK_20K", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_HC_UPMIX", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_SELECT_ALT_MIN_TOKENS", "2048"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_GFX12_RING_BIG", "256"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_SOLO_MERGE_FIRST", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_CKPT_GATHER", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_ASYNC_REFILL", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_GDN_F16", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_HC_DOWN_I8", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_R_Q16", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_HC_REGION", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_EMB_REUSE_ACCOUNT", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_PF_OWN_REGION", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_HC_Q8_SOA_V2", "1"));
    CHECK(has(gfx12_sasasin_optin_env("gfx1201"), "STRATA_GFX12_CHUNK", "20"));
    CHECK(gfx12_sasasin_optin_env("gfx1100").empty());
    put("STRATA_PA_I8_G12", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_PF_F16")) == "2");
    CHECK(std::string(std::getenv("STRATA_PA_I8_G12")) == "0");
    unset("STRATA_SASASIN_OPTIN");
    for (const auto& kv : gfx12_sasasin_optin_env("gfx1201")) unset(kv.first.c_str());
    for (const char* k : {"STRATA_HC_UPMIX", "STRATA_PF_F16", "STRATA_PF_DM16", "STRATA_PA_FAST", "STRATA_PA_I8_G12",
                          "STRATA_PF_I8_GFX12", "STRATA_PF_I8_MAX_K", "STRATA_PF_I8_BLK", "STRATA_SELECT_EXACT_BOUNDARY",
                          "STRATA_SELECT_ALT_MIN_TOKENS", "STRATA_HC_INJFUSE", "STRATA_PF_GEMM",
                          "STRATA_PF_GEMM_WIDE", "STRATA_PF_GEMM_SMALL", "STRATA_SELECT_TERMS", "STRATA_SELECT_QT",
                          "STRATA_VERIFY_DEVICE_HITS", "STRATA_GFX12_CHUNK_20K",
                          "STRATA_PF_HC_REGION", "STRATA_EMB_REUSE_ACCOUNT", "STRATA_PF_OWN_REGION",
                          "STRATA_HC_Q8_SOA_V2", "STRATA_PF_I8_XCACHE",
                          "STRATA_GFX12_WMMA_Q6K", "STRATA_GFX12_WMMA_Q80",
                          "STRATA_PF_GDN_F16", "STRATA_HC_DOWN_I8", "STRATA_PF_R_Q16",
                          "STRATA_GFX12_CHUNK"}) unset(k);
    // the value-changing default (separate commit): gfx12 only, the same off switches, and the user's own setting wins
    unset("STRATA_GFX12_DEFAULTS"); unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "STRATA_SELECT_WMMA", "1"));
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "STRATA_SELECT_ALT_MIN_TOKENS", "28672"));
    CHECK(gfx12_value_changing_env("gfx1201", true).empty());
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) CHECK(gfx12_value_changing_env(other, false).empty());
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") != nullptr && std::string(std::getenv("STRATA_SELECT_WMMA")) == "1");
    CHECK(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS") != nullptr && std::string(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS")) == "28672");
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    put("STRATA_SELECT_WMMA", "0");   // the off switch
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_SELECT_WMMA")) == "0");
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    apply_arch_defaults("gfx1030", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr);
    // STRATA_MMQ_KQ (the K-quant experts' prompt products on MMQ): Linux gfx12 only, the same off switches, the user's own value wins
    unset("STRATA_GFX12_DEFAULTS"); unset("STRATA_DEFAULTS"); unset("STRATA_MMQ_KQ");
#if defined(_WIN32)
    CHECK(!has(gfx12_value_changing_env("gfx1201", false), "STRATA_MMQ_KQ", "1"));
#else
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "STRATA_MMQ_KQ", "1"));
    CHECK(has(gfx12_value_changing_env("gfx1200:xnack-", false), "STRATA_MMQ_KQ", "1"));
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) CHECK(!has(gfx12_value_changing_env(other, false), "STRATA_MMQ_KQ", "1"));
    CHECK(!has(gfx12_value_changing_env("gfx1201", true), "STRATA_MMQ_KQ", "1"));     // STRATA_DEFAULTS=026
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") != nullptr && std::string(std::getenv("STRATA_MMQ_KQ")) == "1");
    unset("STRATA_MMQ_KQ"); unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    put("STRATA_MMQ_KQ", "0");                                                           // the off switch
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_MMQ_KQ")) == "0");
    unset("STRATA_MMQ_KQ"); unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    apply_arch_defaults("gfx1030", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") == nullptr);
    put("STRATA_GFX12_DEFAULTS", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") == nullptr);
    unset("STRATA_GFX12_DEFAULTS");
#endif
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    put("STRATA_GFX12_DEFAULTS", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_ALT_MIN_TOKENS") == nullptr);
    // the gfx12 prompt-chunk ceiling of a bare --prefill auto (gfx12_chunk.hpp): 32768 by default, 16384 with STRATA_GFX12_CHUNK=16, none with =0,
    // and the RAM guard steps 32768 -> 16384 -> 8192
    CHECK(gfx12_chunk_ceiling(nullptr) == 32768);
    CHECK(gfx12_chunk_ceiling("1") == 32768);
    CHECK(gfx12_chunk_ceiling("20") == 20480);
    CHECK(gfx12_chunk_ceiling("16") == 16384);
    CHECK(gfx12_chunk_ceiling("0") == 0);
    CHECK(gfx12_chunk_step_down(32768) == 16384);
    CHECK(gfx12_chunk_step_down(16384) == 8192);
    CHECK(gfx12_chunk_step_down(12288) == 8192);
    // #6687: STRATA_PREFILL_RAM_RESERVE_MIB override and resident vs non-resident defaults
    CHECK(prefill_ram_reserve_mib(nullptr, true) == 6144);
    CHECK(prefill_ram_reserve_mib(nullptr, false) == 3072);
    CHECK(prefill_ram_reserve_mib("2048", true) == 2048);
    CHECK(prefill_ram_reserve_mib("0", false) == 0);
    CHECK(prefill_ram_reserve_mib("-100", false) == 3072);
    CHECK(prefill_ram_reserve_mib("bad", true) == 6144);
    // #6687: without pinned experts the guard counts half of the extra loan (measured 0.46 GiB and 3.95 GiB against 11.3 and 9.4 GiB counted); pinned: all of it
    CHECK(prefill_loan_ram_mib(9371, false) == 4685);
    CHECK(prefill_loan_ram_mib(9371, true) == 9371);
    CHECK(prefill_loan_ram_mib(0, false) == 0);
    CHECK(prefill_loan_ram_mib(1, false) == 0);
    // the report's host (7,830 MiB available, 0 MiB pinned, reserve 3,072): 32768 needs 4,685 + 3,072 = 7,757 and fits; with the old full count 12,443 it stepped down twice
    CHECK(7830 >= prefill_loan_ram_mib(9371, false) + prefill_ram_reserve_mib(nullptr, false));
    CHECK(7830 < 9371 + prefill_ram_reserve_mib(nullptr, false));
    if (fails == 0) std::printf("gfx12_extra_test: OK\n");
    return fails == 0 ? 0 : 1;
}
