# prefill 高速化の引き継ぎ（2026-11-29 時点）

作業ブランチは `sasasin-linux-x86_64-hip-rdna4-prefill`（`sasasin-linux-x86_64-hip-rdna4` の `5afb1205e` から分岐）です。gfx12 向けに 2 つのカーネルを移植し、18K トークンの prefill が速い状態どうしの比較で約 12.6% 速くなりました。どちらも opt-in で、出力は丸めの範囲で変わります。既定の動きは変えていません。

方針はユーザーと確認済みです。丸めの違いは許し、採用は品質の測定（first-token KL など）で判断します。

## ハードウェアと理論上の上限

GPU は AMD Radeon AI PRO R9700（gfx1201、Navi 48）です。AMD 公式ページ（amd.com の Radeon AI PRO R9700 製品ページ）の値は次のとおりです。

| 項目 | 値 |
|---|---|
| CU / Stream Processors / AI Accelerators | 64 / 4096 / 128 |
| Boost / Game クロック | 2920 MHz / 2350 MHz |
| FP32・FP16 ベクトル | 47.8 TFLOPS |
| FP16 行列 | 191 TFLOPS（疎 383） |
| FP8・INT8 行列 | 383 TFLOPS / TOPS（疎 766） |
| INT4 行列 | 766 TOPS |
| メモリ | 32 GB GDDR6、256-bit、640 GB/s、Infinity Cache 64 MB |
| バス / TBP | PCIe 5.0 x16 / 300 W |

この PC の構成は次のとおりです。

- CPU: Ryzen 9 3900XT（12 コア 24 スレッド）
- RAM: DDR4-2666 32 GB × 2（理論 42.7 GB/s）
- PCIe: GPU 側は 32 GT/s x16 ですが、上流の X570 のポートが 16 GT/s x16 なので、実効は PCIe 4.0 x16（理論 31.5 GB/s）
- 電力上限: 275 W（`r9700-power-fan.service`）。prefill 中の sclk は速い状態で 2640 MHz 前後です。
- ROCm: システムの `/opt/rocm`（core-10.2、hipBLASLt 100500）

上限の目安は、sclk 2650 MHz で FP16 行列 約 174 TFLOPS、INT8 行列 約 348 TOPS です。

18K トークン（17,976）の計算量は、dense の GEMM が 1 トークンあたり 7.26 GFLOP（合計 約 131 TFLOP）、expert が 1 層 16,384 トークンで 1.61 TOP です。dense の GEMM は現状で上限の約 60% 出ています。

## 測定の結果

測定は `tools/sasasin/bench/bench.py`、Q38FN、`STRATA_GFX12_CHUNK=16`（チャンク 16384）、`--set conversation-spill-mib=0`、prefill だけ 6 件です。

| 設定 | 速い状態の tok/s | GPU 合計 |
|---|---:|---:|
| 基準（`pf2_base`、エンジン `0.1.70.20261129002334`、スイッチなし） | 3172〜3181 | 5315 ms |
| `STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1`（`pf2_all`） | 3570〜3584 | 4675 ms |

`pf2_all` の 5〜6 件目は、以前から記録のある「遅い状態」に落ちて 2752 tok/s でした（sclk が 2930 MHz に上がり、gate/up も hc も一緒に遅くなる）。基準の測定でも起きているので、今回の変更とは別の現象と見ています。bench.py の JSON の中央値は遅い状態を含むので、比べる時は 1 件ずつの `tps` と `sclk` を見てください。

内訳（速い状態、18K）で変わった所は次のとおりです。

| 部分 | 基準 | 全部入り |
|---|---:|---:|
| expert gate/up（down 込み） | 1986 ms | 1503 ms |
| MoE の足し合わせ（combine） | 191 ms | 110 ms |
| hc の up + mix | 434 ms | 241 ms |
| PCIe 転送の待ち（wait copy） | 約 20 ms | 134 ms |

expert が速くなった分、PCIe の転送待ちが表に出てきています。

### まだ結果を見ていない測定

引き継ぎの時点で、裏で次の 2 つが順に動いています。結果は `tools/sasasin/bench/results/` の JSON と `results_queue_pf2.txt`、`results_queue_pf3.txt` に出ます。

- `queue_pf2.sh` の残り: `pf2_upmix`、`pf2_f16x`、`pf2_f16x_dm16`（スイッチ単独の切り分け）
- `queue_pf3.sh`: hipBLASLt の調整表あり（`STRATA_HIPBLASLT_TABLE=on`）で、基準と全部入りの 2 通り

## このブランチの変更

コミット `e99df362e` の内容です。

- `engine/src/prefill/kernels.cu`: `gr_upmix12_kernel`。hc の up の GEMM と mix を 1 つにした gfx11 版 `gr_upmix_kernel` を、gfx12 の WMMA の並び（1 レーンが k を 8 個、出力の要素 i は行 `8*(lane/16)+i`）に移植しました。T が 4096 未満のチャンクでは使いません（2048 では元の 2 カーネルの方が速い）。`hip_gr_upmix_parity` は gfx1201 で 0 failures、T 8192 / 32768 で元の 2.14 / 8.14 ms に対して 1.07 / 4.15 ms でした。
- `engine/src/prefill/moe_fused_iq.cu`: `native_h11p_kernel`（FP16 の行列演算で 128 トークン分をまとめて計算する expert カーネル、gfx11 専用だった）を gfx12 でも動くようにしました。gfx12 では gate と up が同じレーンに並ぶので、`permlanex16` を使わずに SwiGLU を計算します。`STRATA_PF_F16=2` で有効になり、`STRATA_PF_DM16=1` を足すと down の出力を FP16 で書いて `moe_combine16` が読みます。`hip_prefill_fused_iq` の IQ2_S / Q2_0、16384 トークンで、カーネル時間は gate/up 13.8 + down 6.1 ms（int8 版は 22.3 + 8.3 ms）、FP32 の参照との相対誤差は 5.6e-4（int8 版は 1.5e-2）でした。このテストの「fused 294 ms」という表示は、テスト側が毎回ホスト経由で FP16 の入力を作る時間で、カーネルの時間ではありません。
- `engine/src/prefill/gr_upmix_parity.cu`: gfx12 でも動くようにしました。
- `tools/sasasin/bench/trace_prefill.sh`、`pfsum.py`: 18K の prefill 1 件分のカーネル時系列と、カーネル名ごとの集計です。エンジンを `ROCP_TOOL_ATTACH=1` 付きで起動し、root の tmux `srv` を使います。

コミットしていない変更は次の 3 つです。

- `tools/sasasin/build_engine.sh`: ビルド時に hipBLASLt の調整表（`terminal/tools/hip/gfx1201-hipblaslt-100500.txt`）を `tuning/` に入れるようにしました。これまでのローカルビルドには表が無く、gfx12 では `STRATA_HIPBLASLT_TABLE=on` でも読まれていませんでした。今使っているエンジン（`0.1.70.20261129002334`）の components フォルダには手で `tuning/` をコピーしてあります。
- `tools/sasasin/bench/queue_pf2.sh`、`queue_pf3.sh`: 上の測定の手順です。
- `tools/sasasin/bench/exp_w12_asm_rejected.patch`: 取り下げた実験（下の「試して効かなかったもの」）の差分です。

## 分かったこと

kernel trace（`trace_prefill.sh` + `pfsum.py`、チャンク 16384、改造前）の上位は次のとおりでした。全カーネルの合計は約 5.0 秒です。

| カーネル | 時間 |
|---|---:|
| expert IQ2_S gate/up（`native_w11_kernel<22>`） | 1030 ms |
| hipBLASLt の HSS MT128x128x32（2 種類の合計） | 761 ms |
| QSA の attention（`prompt_attn_wmma_kernel`） | 473 ms |
| hc の書き戻し + 次の正規化（`gr_write_norm_rs_kernel`） | 334 ms |
| hc の mix（`gr_mix_r_kernel`） | 298 ms |
| expert の down（IQ4_NL と Q2_0） | 457 ms |
| QSA の選択（`block_scores_kernel`） | 193 ms |
| MoE の足し合わせ（`moe_combine4_kernel`） | 188 ms |

int8 の expert カーネル（`native_w11_kernel`）は、ATT（`rocprofv3 --att`）で見ると、VALU が 52〜76% 埋まっていて、32 値ごとの浮動小数点の後処理（1 要素 5 演算）が大部分です。INT8 行列演算の上限に対して約 14% しか出ていません。出力のビットを保ったままでは、この後処理を減らせません。

gfx12 版 h11p の ATT（IQ2_S gate/up）は、バリア待ち 22.5%、`s_wait_loadcnt` 21.2%、WMMA 19.7%、LDS 待ち 11.8% でした。最も長いのは `s_wait_loadcnt 0x8`（全体の約 9%）です。トレースは `/tmp/claude-1000/.../scratchpad/att2/` にありますが、一時フォルダなので消えているかもしれません。その時は下の手順で取り直してください。

hc の書き戻し、mix、足し合わせは、どれも 600 GB/s 前後でメモリ帯域で頭打ちです。減らすには読み書きのバイト数を減らす（融合、FP16 化）しかありません。

既存の opt-in のうち、gfx1201 で試した結果は次のとおりです。

- `STRATA_HC_UPMIX=1`、`STRATA_PF_HCDOWN=1`: gfx11 専用の実装しかなく、gfx12 では前者は何もせず、後者は prefill がエラーで止まります。前者は今回移植しました。
- `STRATA_HIP_PROMPT_F16=1`: 2935 tok/s で遅くなりました。
- `STRATA_GDN_TC=1`: 2469 tok/s。遅い状態に落ちた回なので確かではありませんが、速くはなっていません。
- `STRATA_PF_F16=1`: gfx12 では使われません（gfx11 専用）。
- QSA の選択の行列演算版（`STRATA_SELECT_WMMA`）: 24K トークン未満では速くならないと、ソースのコメントに測定が残っています。

## 試して効かなかったもの

int8 の expert カーネルで、先読みしたはずの読み込みをステージ内で待っている箇所が ATT で見つかりました。次の 2 つを試しましたが、速くなりませんでした。

- 重みの生データを 2 段階で読む（`load_unit_l`）: ビットは同じで、速さは変わりませんでした。
- 次ステージの読み込みをインライン asm で出し、待ちを自分で置く: 計算ブロックの `s_wait_loadcnt` は消えましたが速くならず、出力のビットも変わりました（読み込みが発行順に完了する前提か、読む前のレジスタのコピーが原因とみています）。

差分は `tools/sasasin/bench/exp_w12_asm_rejected.patch` にあります。

## 次にやること

効果の大きそうな順です。

1. 裏の測定の結果を見て、3 つのスイッチそれぞれの効果と、hipBLASLt の調整表の効果を確かめる。
2. 品質を測る。全部入りで first-token KL と、決まった長いプロンプトでの出力の一致を、基準と比べる。gfx12 で既定 ON にするかはその結果で決める。
3. gfx12 版 h11p を詰める。gate/up は 1 層 13.8 ms で、FP16 行列演算の上限（約 6.2 ms）の約 45% です。ATT の `s_wait_loadcnt 0x8` の原因（B タイルか重みの読み込み）を特定し、ステージあたり 2 回のバリアを減らせるか試す。LDS は 1 ブロック 54.8 KB で WGP に 2 ブロックなので、FP16 のグリッド表（16 KB）を減らして 3 ブロック載せられるかも見る。
4. h11p を使う層では `quant_act_nat_kernel`（18K で約 21 ms）を省く。h11p に入れなかった時のフォールバックで int8 の入力が要るので、条件をそろえる。
5. inject（N=4 の GEMM、約 90 ms）を、down の GEMM の重みに 4 行足して 1 回にする。HC の重みは半分ごとに Q8_0 から bf16 の作業領域へ戻している（`NativeDense::hc_bf16_view`）ので、その領域を広げて inject の行も入れる。
6. QSA の attention（473 ms、FP16 上限の約 13%）と、hipBLASLt の GEMM（約 1.24 秒、上限の約 60%）。

## 測り方と注意

- 単体テスト（GPU は使うがエンジンは要らない）: `build-rdna4-pf/engine` に tests ON の構成があります。`cmake --build build-rdna4-pf/engine --target hip_prefill_fused_iq hip_gr_upmix_parity` でビルドし、`S20_NOMMQ=1 ./hip_prefill_fused_iq --no-ref --only="IQ2_S / Q2_0" --chunks=16384` のように動かします。`fused output bits hash` で、ビルド間のビットの一致を確かめられます。int8 版の基準の hash は `da19ca52fbf17486` です。
- 実験用のエンジンは `WORK=$PWD/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh` でビルドし、モデルを止めてから `strata components add-build` と `strata components use` で切り替えます。モデルが動いている間は add-build しても切り替わりません。
- アセンブリの確認: `--cuda-device-only -S` で `moe_fused_iq.cu` をコンパイルします（フラグは `build-rdna4-pf/engine/CMakeFiles/strata_pf_own.dir/flags.make`）。
- ATT: root の tmux `srv` で `rocprofv3 --att --kernel-include-regex "native_h11p_kernel<22" --kernel-iteration-range "[10]" --att-buffer-size 1073741824 -d <出力> -- ./hip_prefill_fused_iq ...` を実行し、出力の `stats_*.csv` を見ます。SQ の性能カウンタ（`--pmc`）は、この環境ではほとんど 0 しか返しません。
- `pgrep -f` や `pkill -f` に、いま実行しているコマンドの文字列を含めると、自分のシェルを止めてしまいます（exit 144）。PID を `ps` で確かめてから止めてください。
- 使用中のエンジンは `0.1.70.20261129002334`（実験版、スイッチなしでは基準と同じ動き）です。日用に戻す時は `strata components use 0.1.70.20261128191630-linux-x86_64-hip-local` です。
