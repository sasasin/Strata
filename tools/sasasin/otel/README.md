# Strata のトレースを Jaeger で見る

Strata エンジンの処理時間を OpenTelemetry のトレースにして、この PC の Jaeger に送ります。Jaeger の UI と、Claude Code から使う Jaeger の MCP サーバーで、ボトルネックを調べられます。

エンジンには手を入れていません。エンジンが出す計時のログと、rocprofv3 のカーネルの時系列を `strata_otel.py` がスパンに直します。リリース版のエンジンでも、`sasasin-linux-x86_64-hip-rdna4` の独自ビルドでも使えます。

## 構成

| もの | 場所 | 内容 |
|---|---|---|
| Jaeger 2.23.0（all-in-one） | `docker-compose.yaml` | OTLP の受け口と UI。トレースはメモリに置くので、コンテナを起動し直すと消える |
| OTLP の受け口 | `127.0.0.1:4317`（gRPC）、`127.0.0.1:4318`（HTTP） | |
| UI と問い合わせの API | `http://127.0.0.1:16686/` | |
| MCP サーバー | `http://127.0.0.1:16686/api/ai/mcp/` | Jaeger 本体に組み込みの MCP サーバー（Streamable HTTP） |
| Claude Code の登録 | リポジトリの直下の `.mcp.json` | `jaeger` という名前で登録 |
| 変換ツール | `strata_otel.py` | 標準ライブラリだけで動く。OTLP/HTTP の JSON で送る |

ポートはすべて `127.0.0.1` にだけ開いています。

## 使い方

1. Jaeger を起動します。

   ```bash
   docker compose -f tools/sasasin/otel/docker-compose.yaml up -d
   ```

2. 計時のログを出すように、エンジンを起動します。`STRATA_VERIFY_PROFILE=1` を付けると GPU の段階ごとの時間も出ますが、decode が遅くなります。

   ```bash
   STRATA_PREFILL_TIMING=1 STRATA_DECODE_TIMING=1 strata launch --preset "Q38FN" --no-tui
   ```

3. ログを追いかけて、リクエストごとにトレースを送ります。止めるまで動き続けます。

   ```bash
   python3 tools/sasasin/otel/strata_otel.py tail
   ```

4. カーネル単位で見たいときは、decode 中のカーネルの時系列を取って送ります。`trace_decode.sh` の使い方は `tools/sasasin/bench/trace_decode.sh` の先頭にあります（エンジンを `ROCP_TOOL_ATTACH=1` 付きで起動し、root の tmux セッション `srv` で rocprofv3 を取り付ける）。

   ```bash
   tools/sasasin/bench/trace_decode.sh /tmp/kt
   ```

   ```bash
   python3 tools/sasasin/otel/strata_otel.py ktrace /tmp/kt/run_kernel_trace.csv --windows 20 --label base
   ```

UI は `http://127.0.0.1:16686/` です。Claude Code では、このリポジトリを開いたときに `.mcp.json` の `jaeger` サーバーを承認すると、MCP のツール（`search_traces`、`get_critical_path`、`get_span_details`、`get_trace_topology` など）が使えます。

## できるトレース

### `tail`（サービス名 `strata`）

リクエスト 1 件が、1 つのトレースになります。

```
request                     prompt.tokens, generated.tokens, engine, prompt.chunk
├─ prefill                  tokens, ms, tok_per_s
│  ├─ prefill.gpu_timeline  ms, wall_ms, host_staging_ms
│  └─ prefill.<フェーズ>     ms, share（gemm gate/up、qsa attn など。STRATA_PREFILL_TIMING=1 のとき）
└─ decode                   tokens, ms, tok_per_s, drafts.accepted, windows, ms_per_window, expert_hit_rate
   ├─ decode.verify         ms_per_window（STRATA_DECODE_TIMING=1 のとき）
   │  └─ gpu.<段階>          ms_per_window（STRATA_VERIFY_PROFILE=1 のとき）
   ├─ decode.draft
   └─ decode.adapt wait ほか
```

エンジンのログには、フェーズや段階ごとの時間の合計しか出ません。そのため、子スパンはその合計の長さで順に並べたもので、`synthetic=true` が付いています。スパンの長さは比べられますが、開始時刻に意味はありません。

### `ktrace`（サービス名 `strata-kernels`）

verify のウィンドウ 1 回が、1 つのトレースになります（`gdn_step_commit_layers_kernel` で区切る）。

```
window <n>                  kernels, kernel_us, gap_us, span_us, window.T
└─ layer <k> / draft / head kernels, kernel_us, span_us
   └─ <カーネル名>            us, gap_before_us, grid_x, block, queue
```

カーネルのスパンは、GPU の実際の時刻です。層の区切りは推定で、hyper-connection の読み出し 2 回（attention 側と FFN 側）を 1 層としています。48 層を過ぎた分は `draft / head` にまとめています。

## 気をつけること

- rocprofv3 は、カーネルを 1 個起動するごとに約 1.7 µs を足します。時系列を取ったリクエストは約 30% 遅くなるので、`gap_before_us` は実際より大きく出ます。カーネル自体の時間（`us`）は、ほぼそのままです。
- 旗を見張るカーネル（`wait_*`、待ちを含む行のコピー）は、ホストを待っている間ずっと動いています。この時間は計算ではなく待ちです。
- `tail --from-start --once` で古いログを読み込ませると、どのリクエストも読み込んだ時刻で記録されます。
