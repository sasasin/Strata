#!/usr/bin/env python3
"""Strata -> OpenTelemetry (OTLP/HTTP JSON, standard library only) for the local Jaeger of docker-compose.yaml.

Two sources, no engine change (works with the released engines and the sasasin-rdna4 builds alike):

  tail    follow the engine log (default: the Q38FN launch's) and send one trace per request, as the request ends:
            request
            ├─ prefill        tokens, tok/s, chunk ... ; children: the STRATA_PREFILL_TIMING phases (laid end to end,
            │                 synthetic=true: the engine prints sums, not times)
            └─ decode         tokens, tok/s, drafts accepted, ms/window, expert hit rate ; children: the
                              STRATA_DECODE_TIMING split of a window x windows, and under verify the
                              STRATA_VERIFY_PROFILE GPU stages (synthetic=true)
          Start the engine with STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1 (STRATA_VERIFY_PROFILE=1 for the stages; it
          slows the window) to get the children; without them the request / prefill / decode spans still come.
  ktrace  a rocprofv3 --kernel-trace CSV (tools/sasasin/bench/trace_decode.sh) -> one trace per decode window:
            window (kernels between two gdn_step_commit_layers launches)
            └─ layer k (heuristic: a layer starts at every second hyper-connection read)
               └─ every kernel, at its real GPU times, with its grid / block / queue and the idle gap before it
          rocprofv3 timestamps are CLOCK_MONOTONIC; they are shifted to wall time with this host's offset (same boot).

Usage:
  strata_otel.py tail [--log PATH] [--from-start] [--endpoint http://127.0.0.1:4318] [--service strata]
  strata_otel.py ktrace CSV [--windows 20] [--skip 5] [--label NAME]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_LOG = Path.home() / ".local/state/strata/launch/q38fn.engine.log"


# ----------------------------------------------------------------------------------------------------------- OTLP
def _id(nbytes: int) -> str:
    return "%0*x" % (nbytes * 2, random.getrandbits(nbytes * 8) or 1)


def _attr(k: str, v) -> dict:
    if isinstance(v, bool):
        return {"key": k, "value": {"boolValue": v}}
    if isinstance(v, int):
        return {"key": k, "value": {"intValue": str(v)}}
    if isinstance(v, float):
        return {"key": k, "value": {"doubleValue": v}}
    return {"key": k, "value": {"stringValue": str(v)}}


class Exporter:
    def __init__(self, endpoint: str, service: str, resource: dict | None = None):
        self.url = endpoint.rstrip("/") + "/v1/traces"
        self.resource = [_attr("service.name", service)] + [_attr(k, v) for k, v in (resource or {}).items()]
        self.buf: list[dict] = []

    def span(self, trace: str, name: str, start_ns: int, end_ns: int, parent: str | None = None, attrs: dict | None = None,
             span_id: str | None = None) -> str:
        sid = span_id or _id(8)
        s = {"traceId": trace, "spanId": sid, "name": name, "kind": 1, "startTimeUnixNano": str(int(start_ns)),
             "endTimeUnixNano": str(int(max(end_ns, start_ns))), "attributes": [_attr(k, v) for k, v in (attrs or {}).items()]}
        if parent:
            s["parentSpanId"] = parent
        self.buf.append(s)
        if len(self.buf) >= 4000:
            self.flush()
        return sid

    def flush(self) -> None:
        if not self.buf:
            return
        body = {"resourceSpans": [{"resource": {"attributes": self.resource},
                                   "scopeSpans": [{"scope": {"name": "strata_otel", "version": "1"}, "spans": self.buf}]}]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30).read()
        except Exception as e:   # noqa: BLE001 - a collector that is down must not stop the tail
            print(f"strata_otel: export of {len(self.buf)} spans failed: {e}", file=sys.stderr)
        self.buf = []


# ------------------------------------------------------------------------------------------------------- the log
RE_SUMMARY = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms "
                        r"\(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
RE_PREFILL = re.compile(r"strata prefill timing: (\d+) tokens, GPU timeline (\d+) ms, wall (\d+) ms, host staging (\d+) ms: (.*)")
RE_PHASE = re.compile(r"([a-zA-Z][a-zA-Z0-9+/:,. ]*?) (\d+) \([\d.]+%\)")
RE_DTIME = re.compile(r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = (.*)")
RE_STAGES = re.compile(r"strata decode GPU stages \(ms/window\): (.*?)\| total ([\d.]+) ms/window over (\d+) windows")
RE_HIT = re.compile(r"decode expert cache hit rate: ([\d.]+)%")
RE_CHUNK = re.compile(r"prompt chunk auto: (\d+) tokens")
RE_START = re.compile(r"engine started: (\S+)")


def _decode_split(text: str) -> list[tuple[str, float, list[tuple[str, float]]]]:
    """'adapt wait 0.03 + verify 26.51 (GPU-reach wait 19.88 + per-layer host 5.24 [...] + stage 0.79) + commit/emit 0.04 + ...'
    -> [(name, ms, [(child, ms), ...]), ...] (the bracketed CPU split is dropped; it is already inside per-layer host)."""
    text = re.sub(r"\[[^\]]*\]", "", text.split(";")[0])
    out, i = [], 0
    for m in re.finditer(r"([a-zA-Z/ -]+?) ([\d.]+)(?: \(([^)]*)\))?(?: \+|$)", text):
        kids = [(k.strip(), float(v)) for k, v in re.findall(r"([a-zA-Z/ -]+?) ([\d.]+)", m.group(3) or "")]
        out.append((m.group(1).strip(), float(m.group(2)), kids))
        i += 1
    return out


def _stages(text: str) -> list[tuple[str, float]]:
    out = []
    for side in text.split("|"):
        side = side.strip()
        tag = "GDN" if side.startswith("GDN") else "QSA" if side.startswith("QSA") else ""
        side = re.sub(r"^(GDN|QSA) layers:", "", side)
        for name, v in re.findall(r"([A-Za-z0-9+/()\-. ]+?)\s+([\d.]+)(?=\s|$)", side):
            out.append((f"{tag} {name.strip()}".strip(), float(v)))
    return out


def emit_request(ex: Exporter, end_ns: int, summary: re.Match, ctx: dict) -> None:
    pf_ms, dec_ms = int(summary.group(4)), int(summary.group(7))
    t_end = end_ns
    t_dec0 = t_end - dec_ms * 1_000_000
    t_pf0 = t_dec0 - pf_ms * 1_000_000
    tr = _id(16)
    gen, acc, drafts = int(summary.group(6)), int(summary.group(9)), int(summary.group(10))
    win = max(1, gen - acc)
    root = ex.span(tr, "request", t_pf0, t_end, attrs={
        "prompt.tokens": int(summary.group(1)), "prompt.reused": int(summary.group(2)), "prompt.read": int(summary.group(3)),
        "generated.tokens": gen, "engine": ctx.get("engine", ""), "prompt.chunk": ctx.get("chunk", 0)})
    pf = ex.span(tr, "prefill", t_pf0, t_dec0, root, {"tokens": int(summary.group(3)), "ms": pf_ms, "tok_per_s": float(summary.group(5))})
    p = ctx.pop("prefill", None)
    if p is not None and int(summary.group(3)) > 0:
        phases = [(n.strip(), int(v)) for n, v in RE_PHASE.findall(p.group(5)) if int(v) > 0 and ":" not in n]
        gpu_ms = int(p.group(2))
        ex.span(tr, "prefill.gpu_timeline", t_pf0, t_pf0 + gpu_ms * 1_000_000, pf, {"ms": gpu_ms, "wall_ms": int(p.group(3)),
                                                                                    "host_staging_ms": int(p.group(4))})
        t = t_pf0
        for name, ms in phases:   # laid end to end (the engine prints sums per phase)
            ex.span(tr, f"prefill.{name}", t, t + ms * 1_000_000, pf, {"ms": ms, "synthetic": True, "share": round(ms / max(1, gpu_ms), 4)})
            t += ms * 1_000_000
    dec = ex.span(tr, "decode", t_dec0, t_end, root, {
        "tokens": gen, "ms": dec_ms, "tok_per_s": float(summary.group(8)), "drafts.accepted": acc, "drafts.proposed": drafts,
        "windows": win, "ms_per_window": round(dec_ms / win, 3), "expert_hit_rate": ctx.pop("hit", -1.0)})
    d = ctx.pop("dtime", None)
    st = ctx.pop("stages", None)
    if d is not None and gen > 1:
        nw = int(d.group(1))
        ex.span(tr, "decode.summary", t_dec0, t_dec0, dec, {"windows": nw, "avg_T": float(d.group(2)),
                                                            "tokens_per_window": float(d.group(3)), "ms_per_window": float(d.group(4))})
        t = t_dec0
        for name, ms, kids in _decode_split(d.group(5)):
            dur = int(ms * nw * 1_000_000)
            sid = ex.span(tr, f"decode.{name}", t, t + dur, dec, {"ms_per_window": ms, "windows": nw, "synthetic": True})
            if name == "verify" and st is not None:
                tt = t
                for sname, sms in _stages(st.group(1)):
                    sd = int(sms * nw * 1_000_000)
                    ex.span(tr, f"gpu.{sname}", tt, tt + sd, sid, {"ms_per_window": sms, "synthetic": True})
                    tt += sd
            else:
                tt = t
                for kname, kms in kids:
                    kd = int(kms * nw * 1_000_000)
                    ex.span(tr, f"decode.{name}.{kname}", tt, tt + kd, sid, {"ms_per_window": kms, "synthetic": True})
                    tt += kd
            t += dur
    ex.flush()
    print(f"strata_otel: request trace {tr}: prompt {summary.group(1)} tok ({pf_ms} ms), {gen} generated ({dec_ms} ms)", flush=True)


def tail(args) -> None:
    ex = Exporter(args.endpoint, args.service, {"host.name": os.uname().nodename})
    log = Path(args.log)
    f = open(log, "rb")
    if not args.from_start:
        f.seek(0, os.SEEK_END)
    ctx: dict = {}
    buf = b""
    while True:
        chunk = f.read()
        if not chunk:
            if args.from_start and args.once:
                break
            time.sleep(0.2)
            if log.stat().st_size < f.tell():   # the log was rotated / truncated
                f = open(log, "rb")
            continue
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for raw in lines:
            line = raw.decode("utf8", "replace")
            if (m := RE_START.search(line)):
                ctx = {"engine": m.group(1)}
            elif (m := RE_CHUNK.search(line)):
                ctx["chunk"] = int(m.group(1))
            elif (m := RE_PREFILL.search(line)):
                ctx["prefill"] = m
            elif (m := RE_DTIME.search(line)):
                ctx["dtime"] = m
            elif (m := RE_STAGES.search(line)):
                ctx["stages"] = m
            elif (m := RE_HIT.search(line)):
                ctx["hit"] = float(m.group(1))
            elif (m := RE_SUMMARY.search(line)):
                emit_request(ex, time.time_ns(), m, ctx)


# --------------------------------------------------------------------------------------------- the kernel trace
def _short(name: str) -> str:
    n = name.replace("(anonymous namespace)::", "").replace("strata::kernels::", "")
    n = re.sub(r"\(.*", "", n)
    return n.replace("void ", "")


def ktrace(args) -> None:
    rows = []
    with open(args.csv, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r.get("Queue_Id", "0"), r["Kernel_Name"],
                         r.get("Grid_Size_X", ""), r.get("Workgroup_Size_X", ""), r.get("Workgroup_Size_Y", "")))
    rows.sort()
    if not rows:
        sys.exit("no kernels in the trace")
    # the monotonic -> wall shift: rocprofv3's timestamps are CLOCK_MONOTONIC on Linux
    shift = time.time_ns() - time.monotonic_ns()
    main_q = max(set(r[2] for r in rows), key=lambda q: sum(1 for r in rows if r[2] == q))
    # window boundaries: each verify window commits once (gdn_step_commit_layers_kernel ends it)
    cuts = [i for i, r in enumerate(rows) if "gdn_step_commit_layers_kernel" in r[3]]
    ex = Exporter(args.endpoint, args.service, {"host.name": os.uname().nodename, "source": "rocprofv3 kernel trace",
                                                "trace.file": str(args.csv), "label": args.label})
    sent = 0
    for w in range(args.skip, len(cuts) - 1):
        if sent >= args.windows:
            break
        a, b = cuts[w] + 1, cuts[w + 1] + 1
        ks = rows[a:b]
        if len(ks) < 50:
            continue
        tr = _id(16)
        busy = sum(r[1] - r[0] for r in ks)
        gaps = sum(max(0, ks[i + 1][0] - ks[i][1]) for i in range(len(ks) - 1))
        t_widths = sorted({m.group(1) for r in ks if (m := re.search(r"gr_down_q8_fast_kernel<(\d+)", r[3]))})
        root = ex.span(tr, f"window {w}", ks[0][0] + shift, ks[-1][1] + shift, attrs={
            "kernels": len(ks), "kernel_us": round(busy / 1e3, 1), "gap_us": round(gaps / 1e3, 1),
            "span_us": round((ks[-1][1] - ks[0][0]) / 1e3, 1), "window.T": ",".join(t_widths), "label": args.label})
        # layers: two hyper-connection reads (attention side, FFN side) a layer, on the verify's widest T
        layer, hc_reads, cur, cur_start = 0, 0, None, None
        prev_end = ks[0][0]
        layer_rows: list = []

        def close_layer():
            nonlocal layer_rows
            if not layer_rows:
                return None
            lb = sum(r[1] - r[0] for r in layer_rows)
            lid = ex.span(tr, f"layer {layer}" if layer < 48 else "draft / head", layer_rows[0][0] + shift, layer_rows[-1][1] + shift,
                          root, {"kernels": len(layer_rows), "kernel_us": round(lb / 1e3, 1),
                                 "span_us": round((layer_rows[-1][1] - layer_rows[0][0]) / 1e3, 1)})
            p_end = layer_rows[0][0]
            for r in layer_rows:
                ex.span(tr, _short(r[3]), r[0] + shift, r[1] + shift, lid, {
                    "kernel": _short(r[3]), "us": round((r[1] - r[0]) / 1e3, 2), "gap_before_us": round(max(0, r[0] - p_end) / 1e3, 2),
                    "grid_x": r[4], "block": f"{r[5]}x{r[6]}", "queue": r[2]})
                p_end = r[1]
            layer_rows = []
            return lid
        for r in ks:
            if r[2] != main_q:
                layer_rows.append(r)
                continue
            if "gr_down_q8_fast_kernel" in r[3] or "gr_down_staged_kernel" in r[3]:
                if hc_reads % 2 == 0 and layer_rows:
                    close_layer()
                    layer += 1
                hc_reads += 1
            layer_rows.append(r)
        close_layer()
        ex.flush()
        sent += 1
        print(f"strata_otel: window {w}: {len(ks)} kernels, {busy/1e3:.0f} us kernels + {gaps/1e3:.0f} us gaps -> trace {tr}", flush=True)
    print(f"strata_otel: {sent} windows sent ({len(cuts)} windows in the trace)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", default=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318"))
    ap.add_argument("--service", default="strata")
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("tail")
    t.add_argument("--log", default=str(DEFAULT_LOG))
    t.add_argument("--from-start", action="store_true", help="read the log from its beginning")
    t.add_argument("--once", action="store_true", help="with --from-start: stop at the end of the log")
    k = sp.add_parser("ktrace")
    k.add_argument("csv")
    k.add_argument("--windows", type=int, default=20)
    k.add_argument("--skip", type=int, default=5, help="windows to skip at the start (warm-up)")
    k.add_argument("--label", default="")
    a = ap.parse_args()
    if a.cmd == "tail":
        a.service = a.service
        tail(a)
    else:
        a.service = a.service + "-kernels"
        ktrace(a)


if __name__ == "__main__":
    main()
