// include/strata/spec/sasasin_window.hpp - sasasin-linux-x86_64-hip-rdna4-draft: the MTP window by the chance that the whole
// prefix survives (opt-in, STRATA_SASASIN_MTP_CUM=P).
//
// --spec-min-p stops at the first draft whose own probability is below P.  This rule stops where the product of the drafts'
// probabilities (the chance that every draft so far is accepted) falls below P: the draft layer's probabilities are close to
// the acceptance rate on this model (0.4 -> 45%, 0.9 -> 95%, tools/sasasin/draftsim), and each verify row costs about 2 ms on
// the R9700 (its own experts), so a row pays only while the chance of reaching it is high enough.  The MTP chain stops at the
// same draft (MtpDrafter::set_chain_rule), so the steps past it are not drafted either.  Off (0) when unset.  The verifier
// still checks every draft, so the output is the target's; only the window widths change.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::spec {

inline double& sasasin_mtp_cum_ref() {
    static double v = [] {
        const char* e = std::getenv("STRATA_SASASIN_MTP_CUM");
        const double p = e != nullptr && e[0] != '\0' ? std::atof(e) : 0.0;
        return p > 0.0 && p < 1.0 ? p : 0.0;
    }();
    return v;
}
inline double sasasin_mtp_cum_p() { return sasasin_mtp_cum_ref(); }

/// STRATA_SASASIN_DRAFT_AB=FILE (a measuring hook, off when unset): at each request's start the file's "P CAP" sets this
/// rule's P (0 = off) and caps the request's MTP window at CAP rows (0 = no cap), so one running engine can alternate window
/// rules between requests (tools/sasasin/bench/same_ab.py) without the start-to-start spread of a restart.
inline bool sasasin_draft_ab_file() {
    static const char* const f = [] { const char* e = std::getenv("STRATA_SASASIN_DRAFT_AB"); return e != nullptr && e[0] != '\0' ? e : nullptr; }();
    return f != nullptr;
}
inline int sasasin_draft_ab_read() {
    const char* f = std::getenv("STRATA_SASASIN_DRAFT_AB");
    if (f == nullptr || f[0] == '\0') return 0;
    std::FILE* fp = std::fopen(f, "r");
    if (fp == nullptr) return 0;
    double p = 0.0;
    int cap = 0;
    if (std::fscanf(fp, "%lf %d", &p, &cap) < 1) { p = 0.0; cap = 0; }
    std::fclose(fp);
    sasasin_mtp_cum_ref() = p > 0.0 && p < 1.0 ? p : 0.0;
    return cap;
}

/// The chain rule: keep drafting after draft `idx` (probability `pj`) while the product so far is at least `p`.
struct SasasinCumChain {
    double p = 0.0;
    double chain = 1.0;
    bool keep(int idx, float pj) {
        if (idx == 0) chain = 1.0;
        chain *= (double) pj;
        return chain >= p;
    }
};

/// The window: 1 + the drafts whose running product stays at least `p` (at most cap - 1 drafts).
inline int sasasin_cum_window(const float* dprob, int cap, double p) {
    int T = 1;
    double chain = 1.0;
    while (T < cap && (chain *= (double) dprob[T - 1]) >= p) ++T;
    return T;
}

}  // namespace strata::spec
