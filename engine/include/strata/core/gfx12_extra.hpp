// include/strata/core/gfx12_extra.hpp - defaults for gfx12 (RDNA4: R9700, RX 9070, RX 9060) that came out of the PR-AMD pass of 2026-11-01 and are
// kept apart from the main table (arch_defaults.cpp) so each can be dropped alone.  Same off switches as that table: STRATA_GFX12_DEFAULTS=0
// and STRATA_DEFAULTS=026 give the old behaviour, and a variable the user sets is never overridden.
//
// Exact (bit for bit the same answers):
//   STRATA_HEAD_MIX_MULTI=1  the final hyper-connection mixer of the verify window and of the draft layer as one fused_gr_read_multi
//                            instead of one gr_read per token (#3264, bsorensen110).  R9700 (p620, IQ3_S, serve, static residency,
//                            8 interleaved pairs, A/A beside it): json_extract +0.82% (6/8 pairs), agent +0.63% (6/8), code_py -0.96%
//                            (3/8; that prompt's A/A moves +-3.5% a pair), greedy ids identical in 16/16 and 15/16 request sets.
//   STRATA_TOPK_BATCH=2  (sasasin, 2026-11-29) the prompt path's QSA top-k (block_topk_wide_kernel, contexts past 135K cells) loads its
//                            scores eight at a time and gathers its candidates into LDS on the third radix pass, so the fourth pass and the
//                            count read those: 4 reads of the scores instead of 6, the same ids (qsa_topk_parity, STRATA_TOPK_CHECK in the
//                            engine).  The decode windows keep the batched loads only (the gathering moved their logits; open, see
//                            tools/sasasin/HANDOFF-prefill.md).  R9700 (Q38FN UD-IQ2_XS, 18K turns of an agent conversation on a cached 145K
//                            context): 2767 -> 2794 tok/s (+1.0%), the selection 926 -> 866 ms; first-token logits on that context byte for
//                            byte the same (8/8); an empty conversation's 18K, decode ms per window and VRAM unchanged.
//   (2026-11-29 evening) STRATA_TOPK_BATCH=3: the emit from the candidates too (3 reads of the scores; pairwise lists of
//                            at most 128 tied / 1,024 selected blocks, the count and emit otherwise), and the decode windows
//                            gather too (their ids checked against the reference in the graphs: 336 calls, none differ).
//                            128K: 2794 -> 2808 tok/s, the selection 867 -> 829 ms; logits byte for byte (8/8, the GPU
//                            expert cache's size fixed: it follows the free memory at each start and moves the bits).
//   (2026-11-30) STRATA_TOPK_BATCH=4: block_topk_two_kernel, two reads of the scores: the first counts the key's top 13
//                            bits (8,192 bins) and the second gathers the threshold's bin and the ones above it into LDS
//                            (about 630 blocks a query here, 3,072 fit), the digits after it from LDS; parallel digit
//                            searches.  The same threshold and emit: the same ids (qsa_topk_parity: 6 score shapes, 12
//                            calls of the engine's own scores).  STRATA_TOPK_GMAX=1 with it: the WMMA scorer also writes the
//                            largest key of every 8 blocks at the end of each score row (past the blocks the call reaches;
//                            no memory of its own), and a 256-thread kernel (block_topk_gm_kernel, up to 131,072 blocks) reads
//                            only the ~513 groups at or above the bound they give: about 1/8 of the scores, four queries a
//                            WGP instead of two.  Its queries that do not fit go to block_topk_two_kernel: the same ids.
//                            R9700 (Q38FN, 18K turns of an agent conversation, 2 runs each): on a cached 163K / 181K / 199K
//                            context the selection 826 / 912 / 996 -> 711 / 791 / 875 ms (=4) -> 678 / 751 / 830 ms (=4 +
//                            GMAX), 2812 / 2775 / 2731 -> 2881 / 2842 / 2792 tok/s; on 287K-323K 2502 -> 2595 tok/s (+3.7%).
//                            First-token logits on 128K byte for byte the same (8/8, both); the decode windows' ids against
//                            the reference (STRATA_TOPK_DEBUG, 264 calls) the same; an empty conversation's 18K, decode ms per
//                            window and VRAM unchanged.
//   STRATA_HC_COMBFUSE=1  (sasasin, 2026-11-29) the MoE combine of FP16 expert rows (moe_combine16) inside the hyper-connection write +
//                            next norm (gr_combine_write_norm_rs): bo is neither written nor read back; the same bits (STRATA_HC_COMBFUSE_CHECK).
//                            Acts only where the expert rows are FP16 (the opt-in STRATA_PF_DM16=1).  R9700 (Q38FN, with the prefill opt-ins):
//                            18K on a cached 145K context 3152 -> 3168 tok/s (+0.5%), an empty conversation's 18K 3692 -> 3690 (unchanged),
//                            first-token logits byte for byte the same (8/8), decode and VRAM unchanged.
//                            (2026-11-29 evening) =2: 1,024 threads a token (the combined row once into LDS, the four rows at
//                            once on 256 threads each, block_sum's tree per row): the same bits (STRATA_HC_COMBFUSE_CHECK);
//                            the write 455 -> 441 ms, an empty conversation's 18K 3712 -> 3727 tok/s, logits 8/8.
//   STRATA_PF_SKIPQ=1  (sasasin, 2026-11-29) no int8 activations in a layer whose expert groups all take the FP16 kernel
//                            (the opt-in STRATA_PF_F16=2): nothing reads them; a group that falls to the int8 kernels stops
//                            the engine instead (guard).  An empty conversation's 18K 3712 -> 3737 tok/s, logits 8/8.
//
// Changes the answers (needs the owner's yes; this is the separate, droppable commit):
//   STRATA_SELECT_WMMA=1 + STRATA_SELECT_ALT_MIN_TOKENS=28672   the gfx12 matrix-core QSA block scorer (already in the engine as an opt-in) for
//                            chunks whose context so far is 28,672 tokens or more; a read that stays below that is bit-identical to the warp
//                            kernel (first-token KL 0.00000 on twelve 8K-24K prompts).  R9700 (p620, IQ3_S, serve, interleaved pairs, prompt
//                            tok/s vs unset, 3 pairs): 32K +1.83% (3/3), 98K +5.74% (3/3, steady).  First-token KL against unset on seven 30K-96K
//                            prompts: mean 0.0018, max 0.0055, top-1 7/7; needle recall 25/25 at 8K..96K x 5 depths.  Without the floor (STRATA_SELECT_WMMA=1
//                            alone, 4 pairs): 4K +0.34%, 8K +0.94%, 16K +1.73%, 24K +3.34%, 32K +4.5..6.0%, 98K +6.9..7.3%, but the values change from 8K
//                            up (KL mean 0.0056, max 0.0193, top-1 11/12 at 8K-24K); a floor of 16,384 was no better (32K -0.27%, noisy).  The floor is
//                            the owner's trade between "ordinary prompts keep their exact answers" and a few percent more at 32K.
//                            Chosen over PR 3073's simt2 (author Vop3p), which is slower below 32K, has KL 0.0029 / 0.0095 and yields to WMMA on gfx12.
//                            Off: STRATA_SELECT_WMMA=0, STRATA_GFX12_DEFAULTS=0, STRATA_DEFAULTS=026.
//   STRATA_MMQ_KQ=1  (Linux only, owner 11-03 "do all 5")  the K-quant experts of Unsloth's UD-Q4/Q5/Q6_K_XL files (Q4_K / Q5_K / Q5_1 / Q6_K) run their prompt
//                            products on llama.cpp's MMQ kernels instead of being dequantized to FP16 and multiplied by hipBLASLt (setup already wrote it for UD-Q5/Q6).
//                            R9700 (r9700, UD-Q4_K_XL, serve, same job, interleaved): prompt 4K +10.3%, 8K +14.3%, 32K +16.8%; first-token KL against the FP16 path
//                            0.031 (24 prompts of ~2K; agent turns 0.065), top-1 23/24.  A pack without K-quant experts (IQ3_S...) never reads the variable.
//                            Off: STRATA_MMQ_KQ=0, STRATA_GFX12_DEFAULTS=0, STRATA_DEFAULTS=026.  (The fused variant, STRATA_PF_FUSED_KQ, stays a flag.)
#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

/// `defaults026`: STRATA_DEFAULTS=026 (defaults_026.hpp reads it once, so a test passes it).
inline std::vector<std::pair<std::string, std::string>> gfx12_exact_extra_env(const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX12_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    if (defaults026) return t;
    t.push_back({"STRATA_HEAD_MIX_MULTI", "1"});
    t.push_back({"STRATA_TOPK_BATCH", "4"});
    t.push_back({"STRATA_TOPK_GMAX", "1"});
    t.push_back({"STRATA_HC_COMBFUSE", "2"});
    t.push_back({"STRATA_PF_SKIPQ", "1"});
    // sasasin decode (2026-12-01, tools/sasasin/README.md): the same outputs bit for bit (parity.sh), faster windows
    t.push_back({"STRATA_SASASIN_ROUTE_V4", "2"});
    for (const char* k : {"STRATA_GR_Q32_TSUM", "STRATA_SASASIN_SHFUSE", "STRATA_SASASIN_PAIR2",
                          "STRATA_SASASIN_SHQ", "STRATA_SASASIN_GU_GRID"})
        t.push_back({k, "1"});
    // sasasin prefill (2026-12-04, tools/sasasin/README.md): the streamed experts' copies through ROCr on SDMA engine 1 (prefill.cpp
    // rocr_copy): the same bytes into the same slots; 128K first-token logits byte for byte the same (8/8); R9700 Q38FN with
    // STRATA_SASASIN_OPTIN=1: an empty conversation's 18K 3826-3842 -> 3918-3933 tok/s, the 18K on 163K-199K 3675 / 3655 / 3612 ->
    // 3775 / 3757 / 3708, and none of 6 starts in the slow copy state (HIP copies: 2 of 6); decode ms per window and VRAM unchanged
    t.push_back({"STRATA_PF_ROCR_COPY", "1"});
    // sasasin startup (2026-12-05, tools/sasasin/README.md "起動"): the GPU cache and the RAM copy filled in one O_DIRECT pass,
    // huge-page pinned memory, the start prefetch (sasasin_fastload.hpp): the same bytes in the same slots and the same RAM copy
    // (checksums), 128K first-token logits byte for byte the same (8/8); R9700 Q38FN launch -> first answer 95.8 s -> ~34 s
    t.push_back({"STRATA_SASASIN_FASTLOAD", "1"});
    // sasasin-rdna4 (2026-12-09): coarse-to-fine exact-boundary QSA selection (STRATA_SELECT_EXACT_BOUNDARY=1 default ON).
    // FP16 1-WMMA coarse screen + exact wmma<6>/warp boundary verification: KL 0.00000 (8/8 byte-identical to upstream at 128K),
    // saving ~330 ms on 128K+18K prefill.
    t.push_back({"STRATA_SELECT_TERMS", "1"});
    t.push_back({"STRATA_SELECT_QT", "2"});
    // sasasin-rdna4 (2026-12-09, Priority S): bit-exact PLE compact/dedup/stream + long-ctx decode QSA_ROWS + ADAPT_LAG=2.
    t.push_back({"STRATA_PLE_DEDUP", "1"});
    t.push_back({"STRATA_PLE_COMPACT", "1"});
    t.push_back({"STRATA_PLE_COPY_STREAM", "1"});
    t.push_back({"STRATA_QSA_ROWS", "1"});
    t.push_back({"STRATA_ADAPT_LAG", "2"});
    // sasasin-rdna4 (2026-12-09, Priority B1): bit-exact decode dispatch reduction (-86 dispatches/window):
    // STRATA_QFUSE=1 (GDN norm + QSA gate fused Q8_1) and STRATA_FUSE_CONVAB=1 (1D 4-row-per-block conv+ab fusion).
    t.push_back({"STRATA_QFUSE", "1"});
    t.push_back({"STRATA_FUSE_CONVAB", "1"});
    // sasasin-rdna4 (2026-12-09, Priority B2): bit-exact async KV prefix staging on dedicated copy stream
    // (overlaps 65-82 ms at 163K-199K / ~200 ms at 512K with 3 GDN layers -> 0 ms kv stage wait).
    t.push_back({"STRATA_KV_PREFETCH", "1"});
    // sasasin-rdna4 (2026-12-10, Priority C): bit-exact coalesced 16-byte Q6_K/Q4_K/Q5_K/IQ4_XS dequantization
    // (cuts Q6_K dense weight dequant from 34.5 ms -> ~6 ms on R9700 18K prefill, zero KL change).
    t.push_back({"STRATA_DEQUANT_WIDE", "1"});
    // sasasin-rdna4 (2026-12-10, Phase 3): bit-exact AVX2 single-token CPU miss kernel (IQ2_XS/IQ2_XXS/IQ3_XXS/IQ3_S).
    t.push_back({"STRATA_CPU_IQ_ALL_EXACT1", "1"});
    // sasasin-rdna4 (2026-12-10, Phase 4): bit-exact Wide Suffix (T=16, 10-15 ms / 4 MiB lazy graph capture) + V2 6-gram/16-way
    // suffix index + JSON/diff shadow automaton. Serve single-GPU MTP only (generate.cpp safety guards; 0-ULP bit-exact).
    // R9700 Q38FN (fixed cache): std3 unchanged (85.9 vs 85.9), copy3 56.9 -> 70.6 tok/s (+24.1%, json_tool +42.9%);
    // live adaptive Q38FN: all6 89.7 -> 98.9 tok/s (+10.3%).
    t.push_back({"STRATA_SUFFIX_V2", "1"});
    t.push_back({"STRATA_SUFFIX_SHADOW", "1"});
    t.push_back({"STRATA_LOOKUP_MAX_T", "16"});
    return t;
}
inline std::vector<std::pair<std::string, std::string>> gfx12_exact_extra_env(const char* gcn_arch) {
    return gfx12_exact_extra_env(gcn_arch, strata::qwen_defaults_026());
}

/// STRATA_SASASIN_OPTIN=1 (sasasin, 2026-11-30; off unless set): the everyday set of opt-ins whose first-token KL against
/// the plain engine stays within tools/sasasin/README.md's bound (128K: <= 0.002 and top-1 8/8; an empty conversation:
/// within the 0.0072 a restart moves it).  They change the rounding, so the set is never a default.  gfx12 only, and a
/// variable the user sets is kept (NAME=0 drops one).  STRATA_VERIFY_DEVICE_HITS=1 also gives pcie_frac 0 when no
/// --pcie-frac is passed (generate.cpp).  The combined measurements are in tools/sasasin/README.md.
inline std::vector<std::pair<std::string, std::string>> gfx12_sasasin_optin_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return t;
    const char* on = std::getenv("STRATA_SASASIN_OPTIN");
    if (on == nullptr || on[0] != '1') return t;
    // KL-audited high-speed opt-in set (2026-12-09 redesign):
    // - Eliminated KL-wasting pre-#3 switches: global-12-head STRATA_PA_FAST=1 (0.00238 KL), floorf-biased PA_I8_G12=2
    //   (0.00294 KL), 11-bit clamping FP16 PF_DM16=1 (0.00100 KL), dead STRATA_PF_GEMM/_WIDE/_SMALL (0.00084 KL for 0 ms).
    // - Replaced with higher-precision, full-speed gfx12 kernels:
    //   * STRATA_PA_I8_G12=3: 15-bit 2-term INT8 Q.K + unbiased RNE 8-bit UINT8 P.V (standalone KL 0.00105, 345 TOPS).
    //   * STRATA_PF_DM16=2: per-32-col 15-bit Q16 Dm + FP32 scale (32x finer than FP16, full FP32 range, 53% bandwidth).
    //   * STRATA_PF_I8_MAX_K=6144 + STRATA_PF_I8_BLK=4: per-row INT8 for K<=2560, scale-prefetched BK=256 for K=6144.
    //   * STRATA_SELECT_EXACT_BOUNDARY=2: 11-bit FP16 1-WMMA scorer + block_topk_gm_lite (OPTIN=0 stays =1 bit-exact 0.00000).
    // - Fixed STRATA_HC_INJFUSE BF16 input quantization bug (max err 3.94e-2 -> 2.86e-4, 138x lower).
    // - Priority A1 (2026-12-09): bit-exact buffer compaction + dedicated free-VRAM shared region (0 KL change; kept in
    //   OPTIN=1 so OPTIN=0's auto-chunk RAM guard keeps chunk=16384 and KL=0.00000 against kl87_plain_a).
    for (const char* k : {"STRATA_HC_UPMIX", "STRATA_HC_INJFUSE", "STRATA_PF_I8_GFX12",
                          "STRATA_GFX12_CHUNK_20K", "STRATA_VERIFY_DEVICE_HITS",
                          "STRATA_PF_HC_REGION", "STRATA_EMB_REUSE_ACCOUNT", "STRATA_PF_OWN_REGION",
                          "STRATA_HC_Q8_SOA_V2", "STRATA_PF_I8_XCACHE",
                          "STRATA_GFX12_WMMA_Q6K", "STRATA_GFX12_WMMA_Q80",
                          "STRATA_SOLO_MERGE_FIRST", "STRATA_CKPT_GATHER", "STRATA_ASYNC_REFILL",
                          "STRATA_PF_GDN_F16", "STRATA_HC_DOWN_I8", "STRATA_PF_R_Q16"})
        t.push_back({k, "1"});
    t.push_back({"STRATA_PF_F16", "2"});
    t.push_back({"STRATA_PF_DM16", "2"});
    t.push_back({"STRATA_PA_I8_G12", "3"});
    t.push_back({"STRATA_PF_I8_MIN_N", "512"});
    t.push_back({"STRATA_PF_I8_MIN_K", "512"});
    t.push_back({"STRATA_PF_I8_MAX_K", "6144"});
    t.push_back({"STRATA_PF_I8_BLK", "4"});
    t.push_back({"STRATA_SELECT_EXACT_BOUNDARY", "2"});
    t.push_back({"STRATA_SELECT_ALT_MIN_TOKENS", "2048"});
    t.push_back({"STRATA_GFX12_RING_BIG", "256"});
    t.push_back({"STRATA_GFX12_CHUNK", "20"});
    return t;
}

/// The value-changing defaults of gfx12 (see above).  `defaults026`: STRATA_DEFAULTS=026.
inline std::vector<std::pair<std::string, std::string>> gfx12_value_changing_env(const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX12_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    if (defaults026) return t;
    t.push_back({"STRATA_SELECT_WMMA", "1"});
    t.push_back({"STRATA_SELECT_ALT_MIN_TOKENS", "28672"});
    if (kGfx12PromptDefaultsOn) t.push_back({"STRATA_MMQ_KQ", "1"});   // Linux only, like the other approved gfx12 prompt defaults
    return t;
}
inline std::vector<std::pair<std::string, std::string>> gfx12_value_changing_env(const char* gcn_arch) {
    return gfx12_value_changing_env(gcn_arch, strata::qwen_defaults_026());
}

}  // namespace strata::core
