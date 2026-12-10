#pragma once
// strata/core/elastic_policy.hpp - unified hysteresis policy for automatic VRAM & SysRAM elastic scaling
//
// Wraps strata::platform::VramPolicy so both GPU VRAM (hipMemGetInfo/cudaMemGetInfo) and host SysRAM
// (MemAvailable/cgroup) share the exact same 3-threshold hysteresis band (low < target < high) derived from
// a single user-facing headroom value `keep_bytes` and segment size `seg_bytes`:
//   - target = keep_bytes
//   - low    = max(keep_bytes - seg_bytes, 85% of keep_bytes)  (or keep_bytes / 2 when keep_bytes <= seg_bytes)
//   - high   = keep_bytes + 2 * seg_bytes
//   - Shed immediately brings free headroom up to `target` when below `low`
//   - MayReclaim grows by at most 1 segment (`seg_bytes`) per step after `dwell_ms` above `high` and
//     `quiet_ms` since the last pressure event, spaced by `step_gap_ms`.

#include "strata/platform/vram_guard.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::core {

struct ElasticBand {
    uint64_t low = 0;
    uint64_t target = 0;
    uint64_t high = 0;
    uint64_t seg = 512ull << 20;
};

inline ElasticBand make_elastic_band(uint64_t keep_bytes, uint64_t seg_bytes) {
    ElasticBand b;
    b.seg = std::max<uint64_t>(seg_bytes, 64ull << 20);
    b.target = keep_bytes;
    if (keep_bytes == 0) {
        b.low = 0;
        b.high = 0;
        return b;
    }
    if (keep_bytes > b.seg) {
        b.low = std::max<uint64_t>(keep_bytes - b.seg, (keep_bytes / 100) * 85);
    } else {
        b.low = keep_bytes / 2;
    }
    if (b.low >= b.target) b.low = b.target > 1 ? b.target - 1 : 0;
    b.high = keep_bytes + 2 * b.seg;
    return b;
}

class ElasticMonitor {
public:
    void configure(uint64_t keep_bytes, uint64_t seg_bytes, uint32_t dwell_ms = 3000,
                   uint32_t step_gap_ms = 1000, uint32_t quiet_ms = 5000) {
        seg_bytes_ = std::max<uint64_t>(seg_bytes, 64ull << 20);
        dwell_ms_ = dwell_ms;
        step_gap_ms_ = step_gap_ms;
        quiet_ms_ = quiet_ms;
        set_target(keep_bytes, /*reset_state=*/true);
    }

    void set_target(uint64_t keep_bytes, bool reset_state = false) {
        if (!reset_state && enabled_ && keep_bytes == band_.target) return;
        band_ = make_elastic_band(keep_bytes, seg_bytes_);
        enabled_ = keep_bytes > 0;
        if (!enabled_) {
            policy_.reset();
            return;
        }
        strata::platform::VramPolicyConfig cfg;
        cfg.low = band_.low;
        cfg.target = band_.target;
        cfg.high = band_.high;
        cfg.chunk = 2ull << 20;
        cfg.max_reclaim_step = band_.seg;
        cfg.reclaim_dwell_ms = dwell_ms_;
        cfg.reclaim_step_gap_ms = step_gap_ms_;
        cfg.quiet_after_pressure_ms = quiet_ms_;
        policy_.configure(cfg);
    }

    bool enabled() const { return enabled_; }
    const ElasticBand& band() const { return band_; }

    strata::platform::VramAdvice evaluate(uint64_t free_bytes, uint64_t total_bytes, uint64_t now_ms,
                                          uint64_t can_reclaim) {
        if (!enabled_) return {};
        strata::platform::VramSnapshot snap;
        snap.source = strata::platform::VramSnapshot::Driver;
        snap.budget_bytes = total_bytes;
        snap.headroom_bytes = free_bytes;
        snap.used_bytes = total_bytes > free_bytes ? total_bytes - free_bytes : 0;
        snap.driver_free = free_bytes;
        snap.driver_total = total_bytes;
        return policy_.advise(snap, now_ms, can_reclaim);
    }

    void report_applied(uint64_t shed_bytes, uint64_t reclaimed_bytes, uint64_t now_ms) {
        if (!enabled_) return;
        policy_.applied(shed_bytes, reclaimed_bytes, now_ms);
    }

private:
    bool enabled_ = false;
    uint64_t seg_bytes_ = 512ull << 20;
    uint32_t dwell_ms_ = 3000;
    uint32_t step_gap_ms_ = 1000;
    uint32_t quiet_ms_ = 5000;
    ElasticBand band_{};
    strata::platform::VramPolicy policy_{};
};

}  // namespace strata::core
