# prefill 高速化の引き継ぎ（2026-11-29 時点）

作業ブランチは `sasasin-linux-x86_64-hip-rdna4-prefill`（`sasasin-linux-x86_64-hip-rdna4` の `5afb1205e` から分岐）です。18K トークンの prefill は、速い状態どうしの比較で約 3150 tok/s から約 3717 tok/s（+18%）になりました。変更は今のところどれも opt-in（環境変数）で、既定の動きは変えていません。既定 ON にする条件は、下の「既定 ON と opt-in の方針」の節にあります。スイッチ、結果、KL は `tools/sasasin/README.md` の prefill の節にまとめてあります。

方針はユーザーと確認済みです。丸めの違いは許し、採用は品質の測定（first-token KL など）で判断します。いちばん良い組み合わせは次のとおりで、KL は起動し直しの揺れ（0.0072）の範囲（0.0046）でした。

```bash
STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_HC_COMBFUSE=1 STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2
```

長い文脈の上では、これに `STRATA_SELECT_TERMS=1 STRATA_SELECT_QT=2 STRATA_TOPK_BATCH=2` を足すと、145K の上で +8.9% 速くなる（3173 → 3455 tok/s、KL 0.0010）。出力を変えたくなければ `STRATA_TOPK_BATCH=2` だけで +1.0%。

## 既定 ON と opt-in の方針

ユーザーと決めた方針です（2026-11-29。それまでの「すべて opt-in のまま」を改めました）。どちらも、速くなっていることが前提です。

- **既定 ON にしてよいもの:** 出力が既定とビットまで同じスイッチ。gfx12 の既定の表（`engine/src/core/arch_defaults.cpp`）に入れます。
- **opt-in にとどめるもの:** ビットは変わるが、KL で品質を確かめたスイッチ。

「ビットまで同じ」と「KL で確かめた」は、次の条件で判断します。

既定 ON の条件（すべて満たす）:

1. 部品のテストでビットが同じ（単体テストのビットの hash、parity テスト、エンジンの中で 2 つの経路を並べる `*_CHECK` のスイッチ）。
2. `kl_first.py --base 128` の最初のロジットが、スイッチなしの既定とバイト単位で同じ。GPU の expert のキャッシュの大きさは起動ごとの空きメモリで変わり、それだけでビットが変わるので、固定して比べます（`kl_first.py --base` が `--set expert-cache=10700 --set conversation-cache-mib=0` を自動で付けます）。空の会話の KL は、同じ設定で起動し直すだけで 0.0072 揺れるので、ビット一致の判定には使いません。128K の上では起動し直しても KL 0 なので、そこで判定します。部品のチェックは、グラフキャプチャの中（decode の窓）を見られないので、この最後の出力の比較を必ず行います（top-k の候補集めは、prefill の部品チェックでは同じでも、decode の窓では出力が変わりました）。
3. 空の会話の 18K（`bench.py`）と、128K の上の 18K（`bench.py --base 128`）の、どちらでも遅くならない。
4. decode の 1 ウィンドウあたりの時間（`--set spec-min-p=0` で測る）と、メモリ使用量（VRAM の空き、RAM）が変わらない。

opt-in の条件:

- 128K の上の KL が 0.002 以下（gfx12 の既定に入っている行列演算版のスコア計算の、warp 版に対する KL と同じ水準）、かつ 8 件のプロンプトすべてで最上位のトークンが同じ。空の会話の KL も、起動し直しの揺れ（0.0072）を超えない。

今のスイッチを当てはめると、既定 ON にできたのは `STRATA_TOPK_BATCH=2` と `STRATA_HC_COMBFUSE=1` の 2 つです。どちらも条件 1〜4 を満たしたので、gfx12 の出力が変わらない既定の枠（`include/strata/core/gfx12_extra.hpp` の `gfx12_exact_extra_env`、`STRATA_HEAD_MIX_MULTI` と同じ枠）に入れました。`STRATA_GFX12_DEFAULTS=0` で切れ、利用者が設定した値は上書きしません。ほかのスイッチは丸めが変わるので opt-in です。

| 条件 | `STRATA_TOPK_BATCH=2`（既定の上） | `STRATA_HC_COMBFUSE=1`（6 つの opt-in の上） |
|---|---|---|
| 1. 部品のテスト | `qsa_topk_parity`（5 種類の分布）、`STRATA_TOPK_CHECK`（prefill の 2640 回） | `STRATA_HC_COMBFUSE_CHECK`（6 層） |
| 2. 128K の上の最初のロジット | 8/8 がバイト単位で同じ | 8/8 がバイト単位で同じ |
| 3. 空の会話の 18K | 3150〜3152 → 3155 tok/s（同じ） | 3692 → 3690 tok/s（同じ） |
| 3. 128K の上の 18K | 2767 → 2794 tok/s（+1.0%） | 3152 → 3168 tok/s（+0.5%） |
| 4. decode（ms/窓） | 24.9〜25.9 → 25.1 | 25.3 → 25.1〜25.6 |
| 4. VRAM の空き | 5258 → 5258 MiB | 5256 → 5256 MiB |

2026-11-29 夜に、同じ方針で次の 3 つも既定にしました（`STRATA_TOPK_BATCH` と `STRATA_HC_COMBFUSE` は値を上げた）。どれも 128K の上の最初のロジットが、前の既定と 8/8 バイト単位で同じです（スイッチなし、opt-in の上の両方。キャッシュの大きさは固定）。

| 条件 | `STRATA_TOPK_BATCH=3` | `STRATA_HC_COMBFUSE=2` | `STRATA_PF_SKIPQ=1` |
|---|---|---|---|
| 1. 部品のテスト | `qsa_topk_parity`（6 種類の分布）、decode の窓は `STRATA_TOPK_DEBUG`（336 回） | `STRATA_HC_COMBFUSE_CHECK`（6 層） | 使われない計算を省くだけ。guard 付き |
| 3. 空の会話の 18K | 同じ（3153〜3182 → 3149〜3184） | 3712 → 3727（+0.4%） | 3712 → 3737（+0.7%） |
| 3. 128K の上の 18K | 2753 → 2808（+2%、選択 867 → 831 ms） | （空の会話で測定） | （空の会話で測定） |
| 4. decode（ms/窓）、VRAM の空き | 24.96 → 24.92、5258 → 5258 MiB | opt-in の上で 25.02 → 25.34、5256 → 5256 MiB | 同左 |

`STRATA_HC_COMBFUSE=1` は、expert の down の出力が FP16 のとき（opt-in の `STRATA_PF_DM16=1`）だけ動くので、スイッチなしの既定の上では何もしません。既定を変えたビルド（`0.1.70.20261129180458`）で、何も指定しない起動の最初のロジットが前の既定と 8/8 バイト単位で同じことも確かめました。

測り方の注意: `kl_first.py` の比べる 2 つの回で、保存されたロジットの数が違うと、プロンプトの組がずれます。起動直後の短い要求の分が保存されない回があり（理由は未確認）、その回は会話キャッシュの状態も違うためか、続きから読むプロンプト 4 件で KL 0.0003〜0.0023 の差が出ました。測り直すと 8/8 が同じでした。`compare` は、数が違うと警告を出します。

日用ブランチへ取り込むかは、まだ決めていません（日用への採用条件は、今までビット一致でした）。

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

## 今の状態

作業ブランチ `sasasin-linux-x86_64-hip-rdna4-prefill` は、2026-11-29 に日用ブランチ `sasasin-linux-x86_64-hip-rdna4` へ fast-forward でマージしました（`7d631c05b`）。続きの作業ブランチは、そこから作った `sasasin-linux-x86_64-hip-rdna4-prefill-02` です。作業ブランチ `sasasin-linux-x86_64-hip-rdna4-prefill-3` は、2026-11-30 に日用ブランチへ fast-forward でマージした（`81032d3ee`）。日用ビルドは `0.1.70.20261130010358`（`build-rdna4`、使用中、`tools/sasasin/parity.sh` と prefill 関連の単体テストは通過）。日用に戻す時は `strata components use 0.1.70.20261130010358-linux-x86_64-hip-local`。それより前の日用ビルドは `0.1.70.20261129185536`（rebase 後）。以前の記載: 日用ビルド `0.1.70.20261129183615`（`build-rdna4`、`136191ebd` のビルド、`tools/sasasin/parity.sh` は通過）で、日用に戻す時は `strata components use 0.1.70.20261129183615-linux-x86_64-hip-local` です。

最後のカーネル時系列（18K、上の 5 つのスイッチ、rocprofv3）では、全カーネルの合計が 4.01 秒（改造前 5.0 秒）でした。上位は次のとおりです。

| カーネル | 時間 |
|---|---:|
| expert gate/up IQ2_S（`native_h11p_kernel<22>`） | 565 ms |
| hipBLASLt HSS MT128x128x32（2 種類） | 768 ms |
| QSA の attention（`prompt_attn_wmma_kernel<false,...>`） | 378 ms |
| hc の書き戻し + 正規化 + inject の部分和（`gr_write_norm_rs_kernel`） | 368 ms |
| hc の up + mix（`gr_upmix12_kernel`） | 260 ms |
| QSA の選択（`block_scores_kernel`） | 205 ms |
| expert down（IQ4_NL / Q2_0、FP16 出力） | 309 ms |
| GDN の scan（`gdn_w12_scan_kernel`） | 151 ms |
| MoE の足し合わせ（`moe_combine16_kernel`） | 113 ms |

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

gfx12 版 h11p の ATT（IQ2_S gate/up）は、移植した直後はバリア待ち 22.5%、`s_wait_loadcnt` 21.2%、WMMA 19.7% でした。読み込み待ちは、IQ2_S の d・qh・scale のバイトを読んだ直後に組み立てていたためで、組み立てを次ステージに回して 2.6% に減りました（`4f67d00ce`）。その後はバリア待ち 26%、WMMA 25%、LDS の待ち約 29% で、WGP に 2 ブロックしか載らないことが原因と見て、LDS と VGPR を減らして 3 ブロック載せました（`11b30003c`、gate/up −7%）。

hc の書き戻し、mix、足し合わせは、どれも 600 GB/s 前後でメモリ帯域で頭打ちです。減らすには読み書きのバイト数を減らす（融合、FP16 化）しかありません。

既存の opt-in のうち、gfx1201 で試した結果は次のとおりです。

- `STRATA_HC_UPMIX=1`、`STRATA_PF_HCDOWN=1`: gfx11 専用の実装しかなく、gfx12 では前者は何もせず、後者は prefill がエラーで止まります。前者は今回移植しました。
- `STRATA_HIP_PROMPT_F16=1`: 2935 tok/s で遅くなりました。
- `STRATA_GDN_TC=1`: 2469 tok/s。遅い状態に落ちた回なので確かではありませんが、速くはなっていません。
- `STRATA_PF_F16=1`: gfx12 では使われません（gfx11 専用）。
- QSA の選択の行列演算版（`STRATA_SELECT_WMMA`）: 24K トークン未満では速くならないと、ソースのコメントに測定が残っています。

2 回目（2026-11-29 午後）に分かったこと:

- 既存の gfx12 版 WMMA GEMM（`STRATA_PF_GEMM=1`、`hip_unsloth_wmma.cu` の 128×128 版）は、hipBLASLt より遅い（3626 対 3671 tok/s）。gfx11 の `kernel_bk64` と同じ 128×256 版を足したところ、形によって勝ち負けが分かれた（18K の 1 回、hipBLASLt 対 自前、ms）: N 10240 は 249.6 対 278.3、N 2560 は 245.5 対 250.5、N 6144 は 148.1 対 170.4、N 12288 は 121.7 対 111.6、N 1024 未満（64×64 版）は 78.4 対 68.1。勝つ形だけを使う `STRATA_PF_GEMM_WIDE=2` で +0.4%。
- `STRATA_HC_COMBFUSE=1`（足し合わせを書き戻しに入れる）は、足し合わせの 114 ms が消え、書き戻しが 353 → 450 ms に増えて、差し引き +0.3%。1 ブロックで 1 トークンの 4 行を順に処理するので、ブロック数が 4 分の 1 になったのが効いているとみています。`STRATA_HC_COMBFUSE_CHECK=N` で、R、rs、xn16、inject の部分和がビットまで同じことを確かめました。
- 18K の要求では、GPU の prefill（約 4.56 秒）の外に約 300 ms かかっています（`STRATA_TRACE=1`）。内訳は、prefill の作業用に借りた VRAM の expert の置き場 2610 個を埋め直す処理（refill）172 ms、最後の 4 トークンを decode の窓で読む処理 39 ms、checkpoint の保存 21 ms です。refill は約 3.9 GB を約 23 GB/s で送っていて、PCIe 4.0 で頭打ちです。最後の 4 トークンは、会話の再利用のための checkpoint の位置合わせなので、意図した動きです。

3 回目（2026-11-29 夕方）: 長い文脈の上の 18K（`bench.py --base 128|256`、結果は README の「長い文脈の上の 18K」）。

- 実際の使い方（128K〜512K の会話に、18K のターンを足す）では、QSA の選択が文脈の長さにほぼ比例して重くなる。145K の上で 915 ms、341K の上で 1896 ms（GPU の時間の約 29%）。attention は約 430 ms のまま。今回の改善の割合は、空の会話の +18% から、145K の上で +14%、341K の上で +12% に下がる。
- 選択は、文脈 28,672 トークンから gfx12 の既定で行列演算版のスコア計算（`block_scores_wmma_kernel`）に替わる。FP32 の精度を bf16 の 3 分割で再現していて、1 回の積に WMMA を 6 回使い、bf16 の上限の約 50% が出ていた。`STRATA_SELECT_TERMS=3` で 915 → 739 ms、`=1` で 668 ms。first-token KL は 0.0009 / 0.0010（同じ設定の起動し直しは 0）。
- 長い文脈の上では、同じ設定で起動し直しても最初のロジットがビットまで同じだった。空の会話では 0.0072 揺れるので、揺れの原因は短い文脈の経路のどこかにある。
- 会話を伸ばす形にしないと、再利用は効かない。サーバーの checkpoint は最後のターンの後ろ（assistant の見出しの手前）と、16384 トークンごとにしか取られないので、同じ履歴に毎回違う 18K を付けると、前の定期 checkpoint までしか戻れない。`--prompt-cache-every 0` にすると、再利用はまったく効かない。

4 回目（2026-11-29 夜）: 選択を詰めた。

- 選択のスコア計算の新しい版（`STRATA_SELECT_TERMS=1 STRATA_SELECT_QT=2`、`block_scores_wmma1_kernel`）。1 つの CTA が 32 クエリを持ち（キーの読み直しが半分）、積の A と B を入れ替えて、16 レーンが 1 つのクエリの行の連続した 16 ブロックを書くようにした。単体テスト（164K、256 クエリ）で 0.522 → 0.378 ms。`QT=3` は 0.412 ms で遅い。`TERMS=1` と最初のロジットがビットまで同じ。
- 145K の上の 18K: 6 回の既定 3173 tok/s（選択 915 ms）→ `TERMS=1` 3329（668 ms）→ `QT=2` 3416（525 ms）→ `TOPK_BATCH` 3439（502 ms）。基準（スイッチなし、2771）からは +24%。

5 回目（2026-11-29 夜）: top-k を詰めた。

- `STRATA_TOPK_BATCH=2`: 2 回目の走査で上位 16 ビットが決まったあと、3 回目の走査で「上位 16 ビットがしきい値以上」のブロックを LDS（3072 個まで）に集め、4 回目の走査と数えを候補だけで行う。入りきらなければ今の経路に戻る。単体テスト（256 クエリ）で 164K 0.361 → 0.261 ms、328K 0.612 → 0.420 ms。単体テストには、実際のスコアに近い 2 つの分布（半分が 0 の relu、狭い帯）を足した。
- エンジンでは、prefill の top-k（`STRATA_TOPK_CHECK=N` で元の版と並べて比べた 2640 回）はすべて同じセルを選んだ。一方、ブロック数なしで呼ばれる decode の窓（グラフキャプチャの中）でも使うと、最初のロジットが変わった（128K の上で KL 0.0014）。原因はまだ分かっていない（単体テストのブロック数なしの場合は通る）。今は prefill の呼び出しだけで使い、そのときの最初のロジットは既定とビットまで同じ。
- 145K の上の 18K: `TERMS=1 QT=2` + `TOPK_BATCH=2` で 3453〜3456 tok/s（選択 472 ms）。6 回の既定に `TOPK_BATCH=2` だけを足すと 3206 tok/s（選択 860 ms、出力は既定と同じ）。

## 試して効かなかったもの

int8 の expert カーネルで、先読みしたはずの読み込みをステージ内で待っている箇所が ATT で見つかりました。次の 2 つを試しましたが、速くなりませんでした。

- 重みの生データを 2 段階で読む（`load_unit_l`）: ビットは同じで、速さは変わりませんでした。
- 次ステージの読み込みをインライン asm で出し、待ちを自分で置く: 計算ブロックの `s_wait_loadcnt` は消えましたが速くならず、出力のビットも変わりました（読み込みが発行順に完了する前提か、読む前のレジスタのコピーが原因とみています）。

差分は `tools/sasasin/bench/exp_w12_asm_rejected.patch` にあります。

## 次にやること

長い文脈の上で測ると、優先する順番が変わった。上から順に効きが大きいとみている。

1. QSA の選択。top-k は 3 回の読みになり（`STRATA_TOPK_BATCH=3`、既定）、128K の上の選択は既定で 831 ms、`STRATA_SELECT_TERMS=1 QT=2` と合わせると 472 ms 前後。残りはスコア計算と、1・2 回目の走査。2 回目の走査で、上位 16 ビットを決めるのと同時に候補を集められれば、もう 1 回減らせる（候補の数がしきい値の前に分からないので、上限を超えたときの戻り道が要る）。
2. refill（172 ms、18K の要求の約 3.5%）を、最初の decode の窓と重ねる。2026-11-29 夜に呼び出し元を読んだ: refill は、最後の数トークンを decode の窓で読む直前にあり（`generate.cpp` の `cuts` のループと、その後の `refill(err)`）、窓は expert の置き場がすべて埋まっている前提で動く。重ねると、埋め直し中の expert は窓の中で CPU で計算されることになり、出力のビットが変わる。方針では opt-in にしかできず、設計の変更も大きいので、まだ手を付けていない。
3. （調べた、2026-11-29 夜）hc の書き戻し + 足し合わせは、メモリ帯域でほぼ頭打ち。詳しくは下の「hc の書き戻しの帯域」。カーネルを書き換えても、もう大きくは縮まない。減らすなら、読み書きするバイト数そのものを減らす（R を FP16 で持つなど、出力が変わる変更）しかない。
4. （調べた、2026-11-30）dense の GEMM。下の「dense の GEMM」の節。大きな形は hipBLASLt に任せ、小さな形だけ `STRATA_PF_GEMM_SMALL=1`（opt-in）で自前にした。大きな形で hipBLASLt を超えるには、アセンブリの水準で詰める必要がありそう。
5. expert の gate/up（`native_h11p_kernel`）。ATT では、まだバリア待ちと LDS の待ちが多い。部分タイルは 16 行単位で WMMA を省いているので、タイルの空きの影響は小さい。
6. QSA の attention（約 400 ms、文脈が伸びてもほぼ同じ）。1 ブロックが 1 クエリ × 1 kv ヘッドで、選んだ KV を集めて読むのが主なので、行列演算の上限からは遠い。既存の実験スイッチ（`STRATA_PA_TRIM`、`STRATA_PA_RPF`）は既定で最良の値になっている。
7. （済み）h11p を使う層の int8 の活性値は、`STRATA_PF_SKIPQ=1`（既定）で省いた。空の会話の 18K で GPU の時間が 34 ms 減った。

## hc の書き戻しの帯域（2026-11-29 夜に ATT などで調べた）

結論: カーネルは帯域の天井にいる。エンジンの中で遅く見えるのは、バッファが VRAM のどこに置かれたかによる。

この GPU で出る帯域（`tools/sasasin/bench/micro/bw.hip`、1 GiB を流す）: 読むだけ 634〜637 GB/s、書くだけ 591〜601 GB/s、コピー 522〜551 GB/s。

必要なバイト数: 足し合わせ込みの書き戻し（FFN の半分）は 1 トークン 163,840 バイト（R の読み書き 80 KB、正規化した出力 20 KB、選ばれた 10 本の expert の行 51 KB、shared の行 10 KB）、attention の半分の書き戻しは 112,640 バイト。18K で 48 層分を合わせて約 234 GB で、600 GB/s なら 389 ms。

エンジンの中（opt-in 付き、18K、カーネルの時系列）: 足し合わせ込みの書き戻しは 1 回 2.81〜3.04 ms（511〜524 GB/s）、attention の半分は 514 GB/s。ほかのキューのカーネルとは重なっていない。

同じカーネルを合成データで単体で動かす（`tools/sasasin/bench/micro/hcw.cu`、エンジンのライブラリをそのままリンク）と、8986 トークンで 2.50 ms（589 GB/s、読むだけの上限の 93%）。ATT（1 回分）の内訳は、バリア待ち 57.7%、グローバルメモリの読み込み待ち 36.7%、LDS 1.4%、計算 1.0%。カーネルは「集めて足す」「R を読んで書き戻す」「正規化して書く」の 3 段で、段の境のバリアで、いちばん遅い wave の読み込みを待っている。計算はほぼない。

エンジンの中で 15% 遅い理由を切り分けた:

- クロック: prefill 中も mclk は最大の 1258 MHz、fclk は 2037 MHz で、単体と同じ。違うのは sclk（単体 3450 MHz、prefill 中は電力上限で 2500〜2700 MHz）だが、sclk を 2350 MHz に固定しても単体は 582 GB/s 出た。原因ではない。
- 同時に動く処理: 書き戻しの時間に、ほかのキューのカーネルは重なっていない。
- バッファの置き場所: 単体でも、確保し直すたびに 533〜589 GB/s で変わる。大きな 1 つの領域から切り出すと 589 GB/s でそろう（2〜4 GiB）。エンジンが VRAM を使っていて空きが約 5 GB のとき、4.5 GiB を確保すると 189 GB/s まで落ちる（一部が VRAM の外に置かれたとみている）。エンジンの 511 GB/s は、この置き場所による幅の中に入る。

## dense の GEMM（2026-11-30）

ユーザーと決めた方針: 大きな形は hipBLASLt に任せ、小さな形や勝てる形だけを自前で詰める。

形（`STRATA_GEMM_SHAPES=1` で記録。T は約 8985）: FP16 は N 10240 / 12288 / 6144 × K 2560、N 2560 × K 6144 / 2560 / 640、N 512 / 640 × K 2560。BF16 は hc の up（N 10240 × K 320）と down（N 320 × K 10240）、N 10240 / 2560 / 512 / 128 × K 2560 など。

上限: 行列演算だけを回すと 185 TFLOPS（sclk 2950 MHz、電力上限に当たらない）。GEMM ではメモリも使うので、prefill 中の sclk 2650 MHz 前後では約 166 TFLOPS。hipBLASLt は大きな形で 128〜143 TFLOPS 出ていて（上限の約 80%）、引き継ぎメモの前の「60%」は低すぎる見積もりだった。

自前の版（`tools/sasasin/bench/micro/gemmb.cu`、`build_gemmb.sh` でエンジンのライブラリとリンク）:

- 次のタイルを持つレジスタを配列にすると、スクラッチに置かれる（gfx11 の版のコメントと同じ）。名前付きの変数にすると、128×256 の版が 88 → 111〜116 TFLOPS になった。
- 128×256 で LDS を二重にすると、1 ブロックが 61 KB を使い、WGP に 1 ブロックしか載らない。ATT ではバリア待ちが 36%。1 段にして 2 ブロック載せる版、BK 64、次の k の断片の先読みを試したが、大きな形は 113〜122 TFLOPS で頭打ち。
- 小さな形は勝つ（ベンチ、3 回の最小）: FP16 N 512 × K 2560 1.29 倍、N 640 1.24 倍、BF16 N 512 1.26 倍、N 12288 1.03 倍。ベンチで勝った N 2560 × K 640 と hc の up は、エンジンの中の hipBLASLt のほうが速かった（K 640 は 0.21 ms、hc の up は 132.7 対 135.6 ms）。ベンチの hipBLASLt は、最初の呼び出しが遅く、回によって揺れる（K 640 で 27〜89 TFLOPS）。形を選ぶときは、エンジンのカーネルの時系列で決める。

`STRATA_PF_GEMM_SMALL=1`（opt-in）: GEMM の合計 1243 → 1222 ms、空の会話の 18K 3162〜3191 → 3179〜3199 tok/s（+0.5%）、128K の上 2812 → 2820（+0.3%）、128K の上の KL 0.0009（最上位 8/8）。

測るときの注意: キューの途中で止めたあと、モデルが動いたままだと `strata components add-build` が切り替えを断り、古いビルドで測ってしまう。キューの中で、add-build の直前にもう一度 `strata launch --stop` する。

## 解決済み: decode の窓で候補集めが出力を変えて見えた件（2026-11-29 夜）

top-k の問題ではありませんでした。GPU に載る expert の数（`--expert-cache auto`）が、起動のたびに空きメモリで変わり（この PC で 10715〜10756 個）、どの expert を GPU で計算するかが変わることで、最初のロジットのビットが変わっていました。

- グラフの中の top-k を、確認用のスイッチ `STRATA_TOPK_DEBUG=1` で元の版（まとめ読みだけ）と比べると、decode の窓の 336 回の呼び出しで、食い違いは 0 回だった。
- キャッシュの大きさを固定する（`--set expert-cache=10700`、実際は毎回 11039 個）と、既定を 2 回起動した回が 8/8 バイト単位で同じになった。その条件で、decode の窓でも候補集めを使った回も、既定と 8/8 同じだった。
- 同じ値の並びの KL（0.0096 0.0003 0.0007 …）が、別の回でくり返し出ていたのは、キャッシュの大きさが同じ 2 通りの起動だったため。

今は decode の窓でも候補集めを使っています（`STRATA_TOPK_DECODE_GATHER=0` で切れます）。

もう 1 つ分かったこと: `kl_first.py --base` で、プロンプトごとに 130K の会話を会話キャッシュに保存すると、4 件で 8.9 GB になります。RAM の空きが 4.6 GB まで減ると、グラフィックスドライバが GPU を止め（1 回 24 秒）、エンジンが要求の途中で起動し直します。そうなると、保存されるロジットの数が減って、比べる組がずれます。`kl_first.py --base` は、`--set expert-cache=10700 --set conversation-cache-mib=0` を自動で付けるようにしました。会話キャッシュを切っても、前のターンの checkpoint からの再利用はそのまま効きます。

## 測り方と注意

- 単体テスト（GPU は使うがエンジンは要らない）: `build-rdna4-pf/engine` に tests ON の構成があります。`cmake --build build-rdna4-pf/engine --target hip_prefill_fused_iq hip_gr_upmix_parity` でビルドし、`S20_NOMMQ=1 ./hip_prefill_fused_iq --no-ref --only="IQ2_S / Q2_0" --chunks=16384` のように動かします。`fused output bits hash` で、ビルド間のビットの一致を確かめられます。int8 版の基準の hash は `da19ca52fbf17486` です。
- 実験用のエンジンは `WORK=$PWD/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh` でビルドし、モデルを止めてから `strata components add-build` と `strata components use` で切り替えます。モデルが動いている間は add-build しても切り替わりません。
- アセンブリの確認: `--cuda-device-only -S` で `moe_fused_iq.cu` をコンパイルします（フラグは `build-rdna4-pf/engine/CMakeFiles/strata_pf_own.dir/flags.make`）。
- ATT: root の tmux `srv` で `rocprofv3 --att --kernel-include-regex "native_h11p_kernel<22" --kernel-iteration-range "[10]" --att-buffer-size 1073741824 -d <出力> -- ./hip_prefill_fused_iq ...` を実行し、出力の `stats_*.csv` を見ます。SQ の性能カウンタ（`--pmc`）は、この環境ではほとんど 0 しか返しません。
- `pgrep -f` や `pkill -f` に、いま実行しているコマンドの文字列を含めると、自分のシェルを止めてしまいます（exit 144）。PID を `ps` で確かめてから止めてください。
