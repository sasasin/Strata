#!/usr/bin/env python3
"""Decode under GPU power settings, alternately, on ONE running Q38FN engine (no restart between arms: the start-to-start
spread of expert placement and acceptance is not in the comparison).

The settings are written to sysfs from the root tmux session `srv` (tmux new -s srv; sudo -s).  Each round runs bench.py's
decode set (3 prompts x 3 answers, 256 tokens) under every arm in turn; the end restores `auto` and profile 0.

Usage: power_ab.py LABEL [--rounds 3] [--arms auto,compute,high]   (the engine must be running: bench.py or strata launch)
Results: results/LABEL.json and a summary (median ms per window and tok/s per arm).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

DEV = "/sys/bus/pci/devices/0000:0b:00.0"
ARMS = {
    "auto": ("auto", 0),       # power_dpm_force_performance_level, pp_power_profile_mode
    "compute": ("auto", 5),
    "high": ("high", 0),
}
CPU = "/sys/devices/system/cpu/cpu*/cpufreq"
CPU_ARMS = {   # (scaling_governor, energy_performance_preference); "cpu" = this PC's settings
    "cpu": ("powersave", "balance_performance"),
    "cpuperf": ("performance", None),               # (the EPP follows the performance governor)
    "cpuepp": ("powersave", "performance"),
}


def root(cmd: str) -> None:
    tok = f"power_ab_done_{time.time_ns()}"
    subprocess.run(["tmux", "send-keys", "-t", "srv", f"{cmd}; echo {tok}", "Enter"], check=True)
    for _ in range(100):
        out = subprocess.run(["tmux", "capture-pane", "-pt", "srv", "-S", "-5"], capture_output=True, text=True).stdout
        if any(l.strip() == tok for l in out.splitlines()):
            return
        time.sleep(0.1)
    raise RuntimeError(f"no answer from tmux srv for: {cmd}")


def set_cpu(name: str) -> None:
    gov, epp = CPU_ARMS[name]
    cmd = f"for f in {CPU}/scaling_governor; do echo {gov} > $f; done"
    if epp:
        cmd += f"; for f in {CPU}/energy_performance_preference; do echo {epp} > $f; done"
    root(cmd)
    g = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    e = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference").read_text().strip()
    print(f"  arm {name}: governor {g}, epp {e}", flush=True)


def set_arm(name: str) -> None:
    if name in CPU_ARMS:
        set_cpu(name)
        return
    level, prof = ARMS[name]
    # the profile can only be chosen under auto (or manual); `high` pins the clocks itself
    root(f"echo auto > {DEV}/power_dpm_force_performance_level; echo {prof} > {DEV}/pp_power_profile_mode; "
         f"echo {level} > {DEV}/power_dpm_force_performance_level")
    got = Path(f"{DEV}/power_dpm_force_performance_level").read_text().strip()
    prof_now = [l for l in Path(f"{DEV}/pp_power_profile_mode").read_text().splitlines() if "*" in l]
    print(f"  arm {name}: level {got}, profile {prof_now[0].split()[1] if prof_now else '?'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="auto,compute,high")
    a = ap.parse_args()
    arms = a.arms.split(",")
    res: dict[str, list[dict]] = {k: [] for k in arms}
    try:
        for r in range(a.rounds):
            order = arms if r % 2 == 0 else list(reversed(arms))
            for name in order:
                set_arm(name)
                time.sleep(1)
                rows, _ = bench.decode(None, False)
                res[name] += rows
                ms = statistics.median(x["ms_win"] for x in rows)
                print(f"round {r + 1} {name}: median {ms:.3f} ms/window, {statistics.mean(x['tps'] for x in rows):.1f} tok/s", flush=True)
    finally:
        set_arm("auto")
        set_cpu("cpu")
    out = {k: {"ms_win_median": statistics.median(x["ms_win"] for x in v), "tps_mean": statistics.mean(x["tps"] for x in v),
               "rows": v} for k, v in res.items() if v}
    (HERE / "results" / f"{a.label}.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{a.label} {k}: {v['ms_win_median']:.3f} ms/window (median of {len(v['rows'])}), {v['tps_mean']:.1f} tok/s")


if __name__ == "__main__":
    main()
