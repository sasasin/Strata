# sasasin-linux-x86_64-hip-rdna4

この PC（Radeon AI PRO R9700、gfx1201）向けに、Strata のエンジンを速くするための記録です。日用の改善と常駐カーネルの開発は、ローカルのブランチで進めます。

## ブランチの運用

| ブランチ | 用途 | upstream の取り込み方 |
|---|---|---|
| `main` | upstream の参照点 | `origin/main` から `git pull --ff-only` |
| `sasasin-linux-x86_64-hip-rdna4` | 日用ビルドと測定の基準 | ローカルの `main` に rebase |
| `sasasin-linux-x86_64-hip-rdna4-persistent` | 常駐カーネルの長期開発 | 採用する `main` のコミットを選んで merge |

### 日用ブランチ

1. `main` を更新したら、日用ブランチで `git rebase main` します（追跡先はローカルの `main`）。
2. エンジンをビルドして登録します。

   ```bash
   ADD=1 tools/sasasin/build_engine.sh
   ```

   バージョンは `<upstream の版>.<YYYYMMDDhhmmss>` になり、`strata components add-build` で `<版>-linux-x86_64-hip-local` として入ります。ビルドにはシステムの ROCm（`/opt/rocm`）を使い、実行時も同じものを読みます。 モデルが動いている間は、登録だけされて使うエンジンは切り替わりません。`strata launch --stop` の後に `strata components use <フォルダ>` で選びます。
3. 結果が変わっていないかを確かめます。

   ```bash
   tools/sasasin/parity.sh
   ```

4. 性能が落ちていないかを確かめます（下の「測り方」。新旧を交互に測る手順は `bench/queue_rebase1.sh` と `queue_rebase2.sh`）。
   PR #1（sasasin/Strata）の表の 4 項目（起動、空の会話の 18K、128K の上の 18K、decode）を、使用中のエンジンとコントロールで 30 分ほどで測るには、`bench/quick1.sh <TAG>` を使います（2026-12-08 の実測で 15〜20 分）。初めに短い質問を 1 つして、答えがまともでなければそこで止めます（この日の rebase の後のビルドは、長いプロンプトで GPU のメモリフォルト、どの質問にもプロンプトを繰り返す、の 2 つで壊れていて、`parity.sh` は通っていました）。起動を 4 回、decode と空の会話の 18K を 4 回の起動、128K の上の 18K を 3 回の起動で測り、起動ごとの中央値の中央値と、起動ごとの幅を `bench/results/quick/<TAG>.md` に書きます。256 トークンまで生成しなかった decode の要求があれば、表に WARNING を出します。測る前に、コントロールの `.pyc` を作り、空き RAM、スワップ、メモリの多いプロセスを `<TAG>.env` に残します。最後に日用のサーバーを起動し直します。PR の数値より回数が少ないので、1 割ほどの差は揺れの範囲として読みます。
5. エンジンは、リリース版と独自ビルドを、それぞれ新しい 3 つを目安に残します。実験中は検証済みの日用ビルドと比較に必要なビルドも残します。古いものは `strata components remove` で消します。画像を読むプログラムのことは気にせず消してかまいません。`strata launch` は起動のたびに起動の設定（`~/.local/state/strata/launch/<preset>.json`）を書き直します。その設定の画像を読むプログラムのパス（`vision` の `exe` と `cpu_exe`）は、リリース版のエンジンのフォルダを指します。サーバーは起動するときに、そのパスを使用中のエンジンのフォルダにある同じ名前のファイルに置き換えます（`serve/server_parts/http_api.py` の `with_current_reader`。Control 0.1.74.4 で確認）。置き換えるのは、設定の `exe` が `component:strata-engine` で、使用中のエンジンのフォルダにそのファイルがあるときです。2026-12-05 に 0.1.69 を消した後の Q38FN の起動では、設定のパスは 0.1.73 を指し、動いていたのは 0.1.74.2 の `strata-vision-hip` で、画像も読めました。`~/.local/share/strata/install/*.json` は古いセットアップの起動スクリプト（`run-*.sh`）用のファイルで、`strata launch` は読みません。

`strata update` を実行すると、使うエンジンが最新のリリース版に戻ります。そのあとは `strata components use <独自ビルドのフォルダ>` で選び直してください。

### コントロールの当て直し（`strata update` の後）

日用ブランチは、エンジンのほかにコントロール（`strata` コマンドとサーバーの Python）も変えています。2026-12-08 の時点で、変えたのは `terminal/` の次の 7 つのファイルです（テストのファイルは除く）。

- `serve/server.py`（画像エンコーダとエンジンの並行起動・`ensure_loaded()` 並行再起動、`thinking_temperature`、`GET /v1/elastic`・極限圧迫時の早期 `idle-unload`）
- `serve/runconfig.py`、`serve/server_parts/base.py`、`serve/server_parts/http_api.py`、`strata_cli/launch/runner.py`（`thinking_temperature`、`vision` ありでの `lazy_load` 許可、`--set lazy-load=on|off`、`--elastic-vram-keep-mib` / `--elastic-sysram-keep-mib` / `--elastic-pressure-unload-s` と排他制御）
- `strata_control/engine_component.py`（GPU の調査結果と照合済み SHA-256 の使い回し）
- `strata_control/split_engine.py`（GGUF のヘッダの解析結果の保存）

当てるファイルは `git diff --name-only main sasasin-linux-x86_64-hip-rdna4 -- terminal` で、その時のものを確かめてください。

`strata update` で新しいコントロールが入ると、`~/.local/share/strata/components/control/active.json` がそのフォルダを指すので、この変更は効かなくなります。エンジンはそのまま動きますが、起動は 8 秒ほど遅くなり（0.1.74 での計測で、エンジンの開始が 13.6 秒から 5.3 秒になったのが、このコントロールの変更の分です）、`thinking_temperature` も効きません。そのため、エンジンをビルドし直すのとは別に、次の作業が要ります。例は、2026-12-08 に 0.1.77 が入ったときのものです（`strata update` は古いコントロールのフォルダを消すことがあります。このときは 0.1.75.2 だけが残りました）。

1. 入ったコントロールの版を確かめ、元の `active.json` を残します。

   ```bash
   C=~/.local/share/strata/components/control
   OLD=0.1.77 NEW=0.1.77.1
   cat $C/active.json
   cp $C/active.json tools/sasasin/bench/results/startup/control-active.json.$OLD.orig
   ```

2. フォルダを複製し、版を 1 つ上げます。`VERSION` と `BUNDLE.json` の最初の `version` を書き換え、`active.json` の `sha256` はそのままにします。

   ```bash
   cp -a $C/$OLD $C/$NEW
   echo $NEW > $C/$NEW/VERSION
   sed -i "0,/\"version\": \"$OLD\"/s//\"version\": \"$NEW\"/" $C/$NEW/BUNDLE.json
   ```

3. 日用ブランチの変更を当てます。入ったファイルが `main` と同じなら、日用ブランチのファイルをそのまま写せます。違うときは、`main` との差分だけを当てます。コントロールに無いファイル（テスト）は飛ばします。

   ```bash
   FILES=$(git diff --name-only main sasasin-linux-x86_64-hip-rdna4 -- terminal | sed 's#^terminal/##')
   for f in $FILES; do
     [ -e $C/$NEW/$f ] || { echo "not in control: $f"; continue; }
     git show main:terminal/$f | cmp -s - $C/$NEW/$f && echo "same as main: $f" || echo "DIFFERS from main: $f"
   done
   # すべて同じとき
   for f in $FILES; do [ -e $C/$NEW/$f ] && cp terminal/$f $C/$NEW/$f; done
   # 違うものがあるとき（当たらない箇所は手で直す）
   git diff main sasasin-linux-x86_64-hip-rdna4 -- $(for f in $FILES; do [ -e $C/$NEW/$f ] && echo terminal/$f; done) | (cd $C/$NEW && patch -p2)
   ```

4. `active.json` の `version` と `folder` を新しいフォルダに向けます。

   ```bash
   sed -i "s/\"version\": \"$OLD\", \"folder\": \"$OLD\"/\"version\": \"$NEW\", \"folder\": \"$NEW\"/" $C/active.json
   strata --version   # build 0.1.77.1 と出る
   ```

5. テストを回します。2026-12-08 には、次の 132 件と、`serve/` の画像と split のテスト（`serve/test_vision_*.py serve/test_split*.py serve/test_images.py serve/test_prompt_encoder.py`、202 件）が通りました。

   ```bash
   uv run --with pytest --with-requirements terminal/requirements.txt python -m pytest -q \
     terminal/tests/terminal/test_engine_component.py terminal/tests/terminal/test_split_engine_flag.py \
     terminal/tests/terminal/test_vision_gate_rule.py terminal/tests/split terminal/serve/test_think_temperature.py
   ```

6. Claude Code から計る場合は、先に `.pyc` を作ります。入ったコントロールには `.pyc` がありません。普通の端末では最初の launch で作られますが、Claude Code のシェルには `PYTHONDONTWRITEBYTECODE=1` が入っているので作られず、毎回のコンパイルで起動が約 1 秒遅く出ます。

   ```bash
   env -u PYTHONDONTWRITEBYTECODE $C/$NEW/python/bin/python3 -m compileall -q -j 8 $C/$NEW
   ```

7. 日用ブランチのエンジンを使うよう選び直し（上の段落）、`bench/startup.py` で起動の時間を測ります。前の値（下の「起動」の節の表）より遅いときは、まず他のプログラムのメモリ（Firefox など）とスワップを確かめます。

元に戻すには、`active.json` を手順 1 で残したファイルに戻します。

エンジンの独自ビルドを `dev_engine.sh` で入れるときは、ステージに画像を読むプログラムが無ければ、`DAILY` 指定先、またはインストール済みのエンジンフォルダの中から画像リーダーを持つ最新のものを自動で探して写します（どこにも無ければ警告を出します）。

### 常駐カーネルの開発ブランチ

検証済みの日用コミット `7941da19f` から分岐します。upstream の修正が必要になったときや実装の区切りで、一時ブランチに採用したい `main` のコミットを merge します。日用側で追加した修正は、必要なコミットを個別に取り込みます。マージ前後のビルドで parity と性能を確認し、通った一時ブランチの先端まで長期ブランチを fast-forward します。測定したコミットの履歴が追えるよう、長期ブランチは rebase しません。

実験のビルドには `WORK` で日用と別のビルドディレクトリを指定できます。`ADD=1` で登録すると、そのビルドが使用エンジンにも選ばれます。実験後は `strata components use <検証済みの日用ビルドのフォルダ>` で戻します。

初期の実験範囲は、verify の GDN 層のうち GPU 内で完結する部分です。層の出力と、下書きを棄却した後に残る状態のビット一致を日用採用の条件にします。`parity.sh` が検査するルーティングと RoPE に加え、常駐化した範囲も既存経路と比較します。CPU expert の待ちをまたぐ常駐化は、GPU 内の融合を測ってから判断します。

## 方針

### 既定 ON と opt-in（2026-11-29 から）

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

#### decode の窓の条件（2026-12-02 に決めた）

first-token KL は prompt の経路しか見ないので、decode の窓の中の丸めの違い（HC、GEMV、expert、attention）は `kl_decode.py` で測ります。`terminal/data/quant_quality/v1` の 5 × 1,000 トークンを、すべて verify の窓（幅 3）に通して読み（teacher-forced、`quant_quality.py run`）、各位置の上位 64 トークンの対数確率を比べます。1 回 2 分です（`--step 1` で幅 1 の窓が 4 分、`--base 128` で 128K の上が 7 分）。

GPU の expert のキャッシュは `--expert-cache 8700`（いちばん大きい blob 8700 個分のバイト。R9700 で 11015 枠、普段の起動の 10800〜11040 枠とほぼ同じ）に固定します。空き VRAM より大きい値を渡すと、枠の数が起動ごとの空きで 13240〜13315 と動き、それだけで下の表の KL 0.018 が出ます。8700 なら起動し直してもバイト単位で同じです。

基準を決めるために測った値です（エンジン `0.1.70.20261202024559`、Q38FN の preset、`--kv int8`、4995 位置、比較元は `STRATA_SASASIN_OPTIN=0`）。「反転」は、比較元の 1 位と 2 位の差が 0.5 nat より大きい位置（4161 か所）で 1 位が変わった数です。

| 違い | top-1 の一致 | 平均 KL | KL p99 | 反転 | パープレキシティ |
|---|---:|---:|---:|---:|---:|
| 起動し直し、`STRATA_SASASIN_OPTIN=1`、`STRATA_GFX12_DEFAULTS=0 STRATA_HC_Q8=1` | バイト単位で同じ | | | | 3.755 |
| expert のキャッシュが 66 枠少ない（`--expert-cache 8650`） | 98.36% | 0.0017 | 0.021 | 2 | +0.04% |
| K/V を FP16 にする | 96.70% | 0.0124 | 0.141 | 20 | −0.62% |
| expert をすべて CPU で計算する | 95.96% | 0.0165 | 0.217 | 25 | −0.44% |
| HC を bf16 で読む（`STRATA_HC_Q8=0`。Q8_0 の読み出しは upstream の gfx12 既定） | 96.08% | 0.0174 | 0.252 | 30 | −0.81% |
| キャッシュの枠が 13254（空き VRAM 任せ） | 96.84% | 0.0180 | 0.163 | 25 | −1.25% |

この model の decode は、expert を GPU と CPU のどちらで計算するかの丸めの違いと、expert の選択の入れ替わりで、小さな差でも 1 位が変わりやすいようです（たぶん。上位 2 つの差が 1 nat を超える位置でも反転があります）。普段の起動でも枠の数は 10814〜11037 と動くので、枠 66 個分の差（KL 0.0017）は、普段使いで気づかずに受け入れている揺れより小さい値です。

decode の窓の opt-in の条件（すべて満たす。比較元は Strata オリジナル = `STRATA_SASASIN_OPTIN=0` の同じエンジン）:

- 平均 KL 0.002 以下（キャッシュの枠 66 個分の差と同じ水準。prefill の 128K の上の基準とも同じ値）
- KL p99 0.03 以下
- 反転（比較元の上位 2 つの差が 0.5 nat を超える位置）が 5 か所以下
- パープレキシティの差が ±0.5% 以内

組み合わせで測るのは prefill と同じです。KL 0.002 を超えて上の表の 0.012〜0.018 の範囲に入る変更（重みの詰め直しなど）は、KL だけでは opt-in にせず、HumanEval、needles、tool calls のような課題でオリジナルと同じ結果になることも確かめます。

decode のビット一致の判定にも使います。既定 ON の条件 2 に、`kl_decode.py` の出力がスイッチなしとバイト単位で同じことを加えます。今の一式（`STRATA_SASASIN_OPTIN=1`）と gfx12 の出力が変わらない既定は、どちらも decode の窓でバイト単位で同じでした（HC を Q8_0 で読むとき。`STRATA_HC_Q8=0` の bf16 の読み出しの上では、既定を外すと 139 位置で対数確率が 1e-3 ほど動きます）。

```sh
uv run tools/sasasin/bench/kl_decode.py run ref --engine 0.1.70.20261202024559
uv run tools/sasasin/bench/kl_decode.py run new --engine 0.1.70.20261202024559 --env STRATA_XXX=1
uv run tools/sasasin/bench/kl_decode.py compare ref new
```

窓の幅、128K の上、MTP の下書きの側も、同じ日に測りました（同じエンジン、キャッシュ 8700）。

| 測ったもの | 結果 |
|---|---|
| 窓の幅 1（`--step 1`。1 トークンずつ要求を送り、下書きのない最初の decode の窓のロジットを `STRATA_DUMP_FIRST_LOGITS` で取る） | 起動し直しも一式もバイト単位で同じ。幅 3 との差は KL 0.0136、反転 24 |
| 窓の幅 2（`--spec 2`） | 一式はバイト単位で同じ。幅 3 との差は KL 0.0153、反転 24 |
| 128K の上（`--base 128`。`bench.py --base` と同じ generate.cpp の 131,072 トークンの後に、各区間を新しい部分として読む） | 起動し直しはバイト単位で同じ。キャッシュ 66 枠少ないと KL 0.0022、p99 0.032、反転 2（4169 か所のうち） |
| 128K の上の一式（`STRATA_SASASIN_OPTIN=1`） | KL 0.0193、p99 0.278、反転 35、パープレキシティ 3.153 → 3.079（−2.4%） |
| 同、prefill のスイッチだけ（一式から `SELECT_TERMS`、`SELECT_QT`、`VERIFY_DEVICE_HITS` を外す） | KL 0.0206、反転 37、−1.7% |
| 同、`STRATA_SELECT_TERMS=1 STRATA_SELECT_QT=2 STRATA_VERIFY_DEVICE_HITS=1` だけ | KL 0.0160、反転 27、−1.0% |
| 同、一式から `STRATA_SELECT_QT` だけ外す | 一式とバイト単位で同じ |
| MTP の下書きの側（`bench.py --greedy`、キャッシュ 8700、一式なし / ありを 2 回ずつ） | 受理率はなし 0.591、0.640、あり 0.623、0.627。greedy の文は 4 回とも互いに違う（同じ設定の起動どうしでも） |

ここから分かったことです。

- 窓の幅を変えるだけで KL 0.014〜0.015 の差が出ます。普段の decode は下書きの受理で窓の幅が毎回変わるので、この差は普段の出力にもともと入っています。
- `STRATA_VERIFY_DEVICE_HITS=1` は、起動ログに「planning VRAM expert hits on-device」が出ていて、この読み方でも有効です。有効でも出力のビットは変わりません。
- 128K の上では、今の一式が decode の出力を KL 0.019 変えます。prefill の first-token KL（0.00187）は基準内でしたが、長い文脈を読んだ後の続きのトークン 5,000 個で見ると、上の decode の条件（0.002）の外で、表の 0.012〜0.018 の帯より少し上です。prefill のスイッチで読んだ文脈の K/V の違いと、`STRATA_SELECT_TERMS` の選択の違いの、両方から来ています（どちらも単独で 0.016〜0.021。prefill の中の違いか decode の中の違いかは分けていません）。パープレキシティは一式の方が低い（よい）ので、壊れているのではなく丸めと選択の違いのようです（たぶん）。問題を解かせた結果は、下の「長い会話で実際に問題を解かせる」にあります。一式をどうするかは決めていません。
- 128K の上の判定は、同じ 128K の上のキャッシュ 66 枠の差（KL 0.0022、p99 0.032、反転 2）を超えないことにします。`compare` の「within / OUTSIDE」は短い文脈の値で判定しているので、128K の上ではこの行と並べて見ます。
- 下書きの側は、出力のビットを決めるのは verify なので、品質の条件は付けません。ただ、下書きが変わると窓の幅が変わり、上のとおり出力が少し変わります。下書きの変更は、受理率を複数回の起動の平均で比べます（同じ設定でも 0.59〜0.65 の間で揺れます）。2 回ずつでは、一式による受理率の差は見えません。サーバーで greedy の文が起動ごとに変わる理由は確かめていません。
- **訂正（2026-12-02）:** MTP の行は、最初「なし 0.623〜0.650 / あり 0.600〜0.625」と書いていましたが、その「なし」は一式ありで動いていました。Q38FN の preset は `extra` に `STRATA_SASASIN_OPTIN=1` と `STRATA_VERIFY_DEVICE_HITS=1` を持ち、`bench.py --env` や環境変数より優先されます。一式を切るには `--set STRATA_SASASIN_OPTIN=0 --set STRATA_VERIFY_DEVICE_HITS=0` を使い、`/proc/PID/environ` で確かめます。上の行は、この切り方で測り直した値です。`kl_decode.py` は preset を通さないので、KL の表には影響しません。

#### 長い会話で実際に問題を解かせる（`longctx_tasks.py`、2026-12-02）

128K の上で一式が decode の出力を KL 0.019 変えるので、答えの質が落ちるかを問題で確かめました。エンジンは同じ `0.1.70.20261202024559`、Q38FN の preset、キャッシュ 11015 枠に固定、思考オフ、temperature 0 です。なし → あり → あり → なし の順に 1 回ずつ起動し、同じ問題を解かせました。採点は完全一致です。

| 正解数（起動 2 回分） | 問題数 | 一式なし | 一式あり |
|---|---|---|---|
| needles（似た記録の中から探す。実際の長さ 13〜21 万トークン、12 文脈） | 240 | 128、130 | 135、135 |
| 　1 件の検索 / 訂正後の値 / 2 段の参照 / 列挙 | 60 ずつ | 57、57 / 45、45 / 4、3 / 22、25 | 57、57 / 47、47 / 5、5 / 26、26 |
| ツール呼び出し（14〜22 万トークンの会話、8 文脈） | 160 | 121、120 | 119、124 |
| 　前に出た ID / 変わった担当者 / 最初の指示 / 2 段の呼び出し | 40 ずつ | 28、29 / 27、27 / 34、35 / 32、29 | 28、27 / 26、28 / 35、36 / 30、33 |

| あり − なし | 差 | 95% 区間（文脈を再抽出） | 判定 |
|---|---|---|---|
| needles | +2.5 ポイント | −0.2〜+5.4 | 合格 |
| ツール呼び出し | +0.6 ポイント | −2.5〜+3.4 | 合格 |

- 判定の基準は、一式ありの結果を見る前に決めました。95% 区間が −5 ポイントより上なら合格です。どちらも区間が 0 を含むので、「一式で良くなる」とは言えません。
- 同じ設定で起動し直しただけでも、ツールの問題は 160 問中 25〜29 問で正誤が入れ替わります。なしとありの間の入れ替わり（25〜32 問）と同じくらいです。
- 2 段の参照（needles）は 60 問中 3〜5 問しか解けず、差を見る力がほとんどありません。
- 言えるのは、この作り物の問題と、思考オフ、greedy、約 13〜22 万トークンの範囲で、5 ポイントを超える低下は見えなかったことまでです。思考あり、サンプリングあり、もっと長い会話、長い文章を書かせる使い方は測っていません。

```bash
uv run tools/sasasin/bench/longctx_tasks.py run lc_on1 --arm on
uv run tools/sasasin/bench/longctx_tasks.py compare --off lc_off1,lc_off2 --on lc_on1,lc_on2
```

#### 今のスイッチへの当てはめ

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

2026-11-30 に、同じ方針で `STRATA_TOPK_BATCH=4`（値を上げた）と `STRATA_TOPK_GMAX=1` も既定にした。条件 1〜4 の結果は `HANDOFF-prefill.md` の「6 回目」にある。既定を変えたビルド（`0.1.70.20261130035049`）で、何も指定しない起動の 128K の上の最初のロジットが前の既定と 8/8 バイト単位で同じ、128K の上の 18K が 2879 / 2841 / 2792 tok/s（選択 677 / 751 / 828 ms）、空の会話の 18K が 3159〜3165 tok/s、decode 25.40 ms/窓、VRAM の空き 5258 MiB、`tools/sasasin/parity.sh` も通った。CUDA と SYCL ではビルドしていない（gfx12 の既定でだけ動く経路で、どちらも環境変数で選んだときしか通らない）。

`STRATA_HC_COMBFUSE=1` は、expert の down の出力が FP16 のとき（opt-in の `STRATA_PF_DM16=1`）だけ動くので、スイッチなしの既定の上では何もしません。既定を変えたビルド（`0.1.70.20261129180458`）で、何も指定しない起動の最初のロジットが前の既定と 8/8 バイト単位で同じことも確かめました。

測り方の注意: `kl_first.py` の比べる 2 つの回で、保存されたロジットの数が違うと、プロンプトの組がずれます。起動直後の短い要求の分が保存されない回があり（理由は未確認）、その回は会話キャッシュの状態も違うためか、続きから読むプロンプト 4 件で KL 0.0003〜0.0023 の差が出ました。測り直すと 8/8 が同じでした。`compare` は、数が違うと警告を出します。

### 普段使いの一式を基準にする（2026-11-30 に決めた）

普段使いでは、Strata オリジナルと比べて KL が上の基準内の opt-in を、すべて有効にして使います。そのため、開発の基準を「Strata オリジナル」から「オリジナル + 基準内の opt-in 一式」に移します。

- **新しい変更の採用:** 一式を付けた起動と比べてビットが同じなら採用します。丸めが変わるなら、Strata オリジナルとの KL で判断します（基準は上の opt-in の条件のまま）。
- **KL は組み合わせで測る:** 1 つずつが基準内でも、重ねると積み上がることがあります。「一式 + 新しい変更」を Strata オリジナルと比べます。
- **測定の基準も一式付き:** `bench.py` と `kl_first.py` の比較元は、一式を付けた起動にそろえます。decode の窓の時間とメモリも一式付きで測ります。
- **手を入れる場所:** 一式を付けると通らなくなる経路（int8 の expert カーネル `native_w11_kernel` など）は、もう詰めません。FP16 の経路（`native_h11p_kernel`、PCIe 転送との重なり）と、長い文脈の QSA の選択・attention を主に見ます。

一式は `STRATA_SASASIN_OPTIN=1` の 1 つで入ります（2026-11-30、`gfx12_extra.hpp` の `gfx12_sasasin_optin_env`）。gfx12 だけで動き、利用者が設定した値は上書きしません（`NAME=0` で 1 つだけ外せます）。丸めが変わるので、既定にはしません。中身は次のとおりです。

- prefill: `STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2 STRATA_PF_GEMM_SMALL=1`
- 長い文脈: `STRATA_SELECT_TERMS=1 STRATA_SELECT_QT=2`
- decode: `STRATA_VERIFY_DEVICE_HITS=1`（`--pcie-frac` を渡さないときは `pcie_frac 0` も兼ねる）

起動引数で入れる `--pcie-frac 0 --adapt-async 0 --spec-min-p 0` は、Q38FN の preset に入れたままにします（下の測定では、スイッチなしの側にも付いています）。first-token KL は prefill の出力だけを見るので、decode の窓の中の丸めの違い（`STRATA_VERIFY_DEVICE_HITS=1` など）はこの KL では測れていません。

組み合わせの測定（`bench/queue_optin1.sh`、エンジン `0.1.70.20261130231022`、Q38FN の preset、スイッチなしと交互）:

| 項目 | スイッチなし | `STRATA_SASASIN_OPTIN=1` |
|---|---:|---:|
| first-token KL（128K の上、スイッチなしとの平均 / 最大） | | 0.00187 / 0.0059、最上位 8/8 |
| first-token KL（空の会話） | 0.00013（起動し直し） | 0.0068 / 0.032、最上位 8/8 |
| 空の会話の 18K（tok/s） | 2640〜2660 / 2526〜2538 | 3754〜3768 / 3737〜3770 |
| 128K の上の 18K（163K / 181K / 199K、tok/s） | 2875 / 2847 / 2800、2857 / 2271 / 2244 | 3585 / 3554（1 回目の初回 3248）、3619 / 3603 / 3556 |
| 選択の時間（163K / 199K） | 680 / 829 ms | 340 / 411 ms |
| decode（ms/窓） | 25.83 / 25.09 | 25.85 / 25.21 |
| VRAM の空き | 5258 MiB | 5256 MiB |
| システム RAM の使用（`free`） | 55824 / 54299 MiB | 55699 / 55632 MiB |

どちらも基準内（128K の上 0.002 以下で 8/8、空の会話 0.0072 以下）なので、外したものはありません。`STRATA_PF_GEMM_SMALL=0` で外した一式は、128K の上 0.00199、空の会話 0.0098 で、KL は下がらなかったので、一式に残しました。128K の上は 0.00187 で、基準の 0.002 にほぼ届いています。次に丸めの変わる変更を足すときは、ここが先に超えます。

この回のスイッチなしの空の会話の 18K は、expert の gate/up が 2.7〜3.1 秒の遅い状態（sclk 2800 MHz 台）に入っていて、前の基準（3146〜3181）より遅く出ています。速さの差は、128K の上の速い回（2875 → 3619、+26%）で見てください。`STRATA_VERIFY_DEVICE_HITS` は起動ログの「turns on」に出ませんでした。たぶん、launch がすでに環境に入れていて、上書きしなかったためです（未確認）。

## 変更点

以下は日用ブランチの、出力をビット単位で変えない変更です。

| コミット | 内容 | 確かめ方 |
|---|---|---|
| `4ffb6665c` | バージョンの付け方、ビルドスクリプト | |
| `726207cb1` | `--pcie-frac 0` のとき、verify のウィンドウで PCIe 用のカーネル（層ごとに 6 個）を起動しない | 起動しなかったカーネルは、もともと何も計算しない |
| `5d6790302` | 上位 10 個の選択、GPU での計画（`dev_hits`）、doorbell を 1 回の起動にまとめる | `route_publish_parity`（840 通り、ビット単位） |
| `392804357` | QSA の層の RMSNorm と RoPE をまとめたカーネルを、HIP でも既定にする | upstream の `rope_parity` の 6 番目のチェック（この機械で一致） |

`STRATA_SKIP_PCIE_KERNELS=0`、`STRATA_FUSE_ROUTE_PUBLISH=0`、`STRATA_NORM_ROPE=0` で、それぞれ元の動きに戻せます。

### prefill（ブランチ `sasasin-linux-x86_64-hip-rdna4-prefill`）

prefill の変更は、出力がビットまで同じものだけを gfx12 の既定 ON にし（`STRATA_TOPK_BATCH=4`、`STRATA_TOPK_GMAX=1`、`STRATA_HC_COMBFUSE=2`、`STRATA_PF_SKIPQ=1`）、出力が丸めの範囲で変わるものは環境変数で有効にする opt-in にしています。判断の条件は上の「方針」の節にあります。品質は first-token KL（`kl_first.py`）で、起動ごとの揺れの範囲に収まることを確かめています。

| スイッチ | 内容 | コミット |
|---|---|---|
| `STRATA_HC_UPMIX=1` | hc の up の GEMM と mix を 1 つのカーネルにする。gfx11 専用だったものを gfx12 に移植（4096 トークン以上のチャンク） | `e99df362e` |
| `STRATA_PF_F16=2` | expert を FP16 の行列演算のカーネル（`native_h11p_kernel`）で計算する。gfx11 専用だったものを gfx12 に移植し、読み込み待ちと LDS の使い方を gfx12 向けに詰めた | `e99df362e`、`4f67d00ce`、`11b30003c` |
| `STRATA_PF_DM16=1` | expert の down の出力を FP16 で書き、足し合わせも FP16 から読む（`STRATA_PF_F16=2` と一緒に使う） | 既存（gfx12 では `e99df362e` から有効） |
| `STRATA_PA_FAST=1` | prompt の attention で q と p を FP16 1 つで持つ（行列演算が半分） | 既存 |
| `STRATA_HC_INJFUSE=1` | hc の inject（4 列の GEMM）を、前の半分の書き戻しカーネルの中で計算する | `d305e6716` |
| `STRATA_HC_COMBFUSE=1` | MoE の足し合わせ（`moe_combine16`）を hc の書き戻しカーネルに入れる。出力のビットは同じ | `c45262c92` |
| `STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2` | dense の FP16 GEMM のうち、自前の WMMA カーネルが hipBLASLt に勝つ形（N 12288 は新しい 128×256 版、N 1024 未満は 64×64 版）だけを自前の版にする | `c45262c92` |
| `STRATA_SELECT_TERMS=3` または `1` | QSA の選択のスコア計算（行列演算版、文脈 28,672 トークンから）で、1 回の積の WMMA を 6 回から 3 回か 1 回にする。長い文脈の上でだけ効く | `32067dbcd` |
| `STRATA_SELECT_QT=2`（`STRATA_SELECT_TERMS=1` と一緒に使う） | 選択のスコア計算で、1 つの CTA が 32 クエリを持ち、積を転置して書き出しを連続にする。`TERMS=1` と同じ出力 | `91db38b5b` |
| `STRATA_TOPK_BATCH=1` または `2` | 選択の top-k で、スコアを 8 個ずつまとめて読む。`2` は、さらに 3 回目の走査で候補を LDS に集め、4 回目の走査と数えを候補だけで済ませる（スコアを読む回数が 6 回から 4 回になる。prefill の呼び出しだけ）。選ぶセルは同じ | `91db38b5b`、`7d50efefc` |
| `STRATA_TOPK_BATCH=3`（gfx12 の既定） | `2` に加えて、書き出しも候補から行う（スコアを読む回数が 3 回。同点 128 ブロック・選ぶ 1024 ブロックを超えたら今の書き出し）。decode の窓でも使う。選ぶセルは同じ | `c4cc8e2b2` |
| `STRATA_TOPK_BATCH=4`（gfx12 の既定） | 選択の top-k を、スコアを 2 回だけ読む版（`block_topk_two_kernel`）にする。1 回目の読みで、キーの上位 13 ビット（8192 個の箱）で数え、2 回目の読みで、しきい値の箱とその上の箱のブロックを LDS に集め、残りのビットは LDS の上で決める。選ぶセルは同じ | `aa02a408e` |
| `STRATA_TOPK_GMAX=1`（gfx12 の既定、`STRATA_TOPK_BATCH=4` と一緒に使う） | 行列演算版のスコア計算が、8 ブロックごとの最大値も、スコアの行の末尾（その呼び出しが使わない列）に書く。top-k は、最大値から決めた下限以上の組（約 513 組、スコアの約 8 分の 1）だけを、256 スレッドの小さなカーネル（`block_topk_gm_kernel`、131,072 ブロックまで）で読む。選ぶセルは同じ | `aa02a408e` |
| `STRATA_HC_COMBFUSE=2`（gfx12 の既定） | 足し合わせ込みの書き戻しを、1 トークン 1024 スレッドで 4 行同時に行う。出力は同じ | `c4cc8e2b2` |
| `STRATA_PF_SKIPQ=1`（gfx12 の既定） | expert がすべて FP16 のカーネル（`STRATA_PF_F16=2`）に入る層で、int8 の活性値を作らない。入らない組が出たら止める guard 付き。出力は同じ | `c4cc8e2b2` |
| `STRATA_PF_GEMM_SMALL=1` | dense の GEMM のうち、hipBLASLt がエンジンの中で負ける形（FP16 N 512／640 × K 2560、N 12288、BF16 N 512 × K 2560）だけを gfx12 の自前の WMMA カーネルにする。GEMM 全体で −21 ms、+0.3〜0.5%、KL 0.0009 | `75a70eac1` |
| `STRATA_TOPK_SAMPLE=1` | 選択の top-k を、スコアを 1 回だけ読む版にする（CUDA 専用だったものを HIP でも使えるようにした）。選ぶセルは同じ。単体テストでは、文脈 328K で 0.61 → 0.45 ms、164K では変わらず。エンジンではまだ測っていない | `91db38b5b` |
| `STRATA_NH_DYN=0`（gfx12 の既定は 1） | `STRATA_PF_F16=2` の expert のカーネル（`native_h11p_kernel`）で、LDS を塊ごとの並びにし（ビルドの `STRATA_NH12_CM`）、ブロックが仕事をカウンタから取る。`0` で固定の割り当てに戻す。単体テストの gate/up 3.09 → 2.68 ms、down 1.42 → 1.29 ms、18K（opt-in の 7 つ）3762 → 3806 tok/s。出力は同じ | `87f3fe9e0` |

`build_engine.sh` は、`terminal/tools/hip` の hipBLASLt の調整表もエンジンと一緒に置くようにしました（`STRATA_HIPBLASLT_TABLE=on` で読む）。この PC の 18K prefill では速さは変わりませんでした。

### prefill（ブランチ `sasasin-linux-x86_64-hip-rdna4-prefill10x`、2026-12-04）

目標は「Strata オリジナルの 10 倍」でしたが、この PC では届きません。上限は次のとおりです。

| 上限 | 値 | オリジナル（速い状態の空の会話の 18K、約 2,790 tok/s）との比 |
|---|---:|---:|
| 計算量（1 トークン約 12.5 GFLOP: dense 7.26、routed expert 4.72、shared expert 0.47）を FP16 行列演算の公式値 191 TFLOPS で割る | 約 15,300 tok/s | 約 5.5 倍 |
| RAM 側の expert（約 28 GB）を 1 チャンクごとに PCIe で送る時間（実測 28 GB/s で約 1.0 秒） | 18K の要求で約 18,000 tok/s | 約 6.4 倍 |

10 倍には、活性値まで int8 にする（KL が変わる）変更が要ります。今回は、出力が変わらない変更だけを既定にしました。

#### 既定 ON にしたもの

| スイッチ | 内容 | 確かめ方と効果 |
|---|---|---|
| `STRATA_PF_ROCR_COPY`（gfx12 の出力が変わらない既定） | 流す expert のホストからデバイスへのコピーを、HIP ではなく ROCr（`hsa_amd_memory_async_copy_on_engine`、SDMA エンジン 1）で出す。スロットごとの完了は hsa_signal で、計算のストリームは `hipStreamWaitValue64` で待つ。スロットの返却は発行スレッドがホスト側で確かめる。stager を通るブロブ、routed stream、`STRATA_PREFILL_COPY_EVENT_EVERY` などの経路では今までの HIP のコピーのまま | 128K の上の最初のロジットが 8/8 バイト単位で同じ。空の会話の 18K 3826〜3842 → 3918〜3933 tok/s（4 回ずつ交互）、163K / 181K / 199K の上の 18K 3675 / 3655 / 3612 → 3775 / 3757 / 3708。遅い状態は HIP で 6 回の起動のうち 2 回、ROCr で 0 回。decode 19.83〜20.25 → 19.74〜20.49 ms/窓、空き VRAM 5040 MiB で同じ |
| `STRATA_PA_XV`（gfx12、既定、`=0` で外す） | prompt の attention で、int8 → FP16 の変換を詰め込み型にし、p·v の V を 1 セル 4 バイトで読む。K/V を 1 チャンク先に読む | `hip_prompt_attn_wmma` のチェックサムが `STRATA_PA_FAST=0`、`=1` とも同じ。ループの命令は 1053 → 671 だが、カーネルは 16.05 → 15.78 ms（32K、8192 クエリ）。選んだ K/V の集め読みで決まっている |

`STRATA_GFX12_DEFAULTS=0` でまとめて切れます。CUDA と SYCL ではビルドしていません（どちらも HIP と gfx12 でだけ動く経路です）。

#### 遅い状態の正体（expert のコピー）

同じ設定で、空の会話の 18K が約 3,830 tok/s の起動と約 2,830 tok/s の起動に分かれる件（「測り方」の注意にある遅い状態）を調べました。

- 遅い状態でも、カーネル 1 つ 1 つの時間は同じでした。延びているのはカーネルの間で、流す expert のコピーを待っています（`STRATA_PREFILL_TIMING=2` の層ごとの内訳で、expert の段階が毎層 14 ms から 21 ms に延びる）。
- HIP のコピーの速さは、ストリームがどのハードウェアキューに載るかで変わります。`bench/micro/h2d.hip` で、同じループがストリームを作る順番だけで 22.4 GB/s と 13.7 GB/s に分かれました。CLR（7.17）は、どのストリームのコピーも SDMA エンジン 0 に載せていました（`AMD_LOG_LEVEL=3 AMD_LOG_MASK=256` の「Assigned SDMA engine」）。
- ROCr のコピーは、エンジンを指定でき、HIP のキューの影響を受けません。`bench/micro/h2d_mix.hip`（prefill と同じ形: 32 コピーごとに受け手のカーネル）で HIP 19.6 GB/s、ROCr 24.1 GB/s、受け手の計算なしで 22.4 / 26.4 GB/s（2 エンジン交互で 28.0）でした。
- ページの大きさ（4 KB / THP）と、CPU 側の RAM の負荷では、コピーの速さは変わりませんでした（`h2d.hip`）。
- 遅い状態が ROCr のコピーで出ないのは、今のところ 6 回の起動での結果です。

#### 分かったこと

- 18K の要求は 16384 + 1592 ではなく、8985 + 8985 の 2 チャンクで読まれています（`equal_cut_rule.hpp`）。どちらのチャンクも expert を全部流しますが、1 チャンク約 2.1 秒の計算の中に約 1 秒の転送は隠れています。
- `prompt chunk auto` は、起動のときの空き RAM で 16384 と 32768 に分かれます（RAM の確認 #2090 がぎりぎりで通るかどうか）。比べるときは `STRATA_GFX12_CHUNK=16` で固定します。
- `ROCP_TOOL_ATTACH=1`（rocprofv3 の attach 用）で起動すると、プロファイラのスレッドが回り続け、expert のコピーが遅れます。リングの深さの比較は、この設定のせいで 12% の差に見えていました。速さの比較は、この設定なしで行います。rocprofv3 は、同じプロセスに 2 回目は違うオプションで attach できません。
- QSA の attention は、隣り合うクエリの選択がよく重なります（`STRATA_QSA_STAT=1`: 4 クエリの和集合は 1 クエリの 1.58 倍）。4 クエリで K/V の読みを共有すれば読み込みは 2.5 分の 1 になりますが、softmax の区切りが変わるので opt-in（KL）の変更になります。まだ作っていません。
- GDN の scan（`gdn_w12_scan_kernel`）は 48 ブロックで 16 トークンずつ進み、1 歩の遅延で決まっています。ビットを保ったまま縮める方法は見つかっていません。

#### 試して効かなかったもの

| 試したもの | 結果 |
|---|---|
| `STRATA_GFX12_RING_BIG=1`（12288 トークン以上のチャンクのリングを 96 → 256 枠） | `ROCP_TOOL_ATTACH=1` の起動では +12% に見えたが、普通の起動では 96 と 256 が 3830〜3847 tok/s で同じ。RAM 側の貸し出し領域が 6.10 → 6.43 GiB 増えるので opt-in のまま |
| `STRATA_GFX12_CHUNK_20K=1`（RAM の確認で 32768 と 16384 の間に 20480 の段を足す） | 18K が 1 チャンクになる。`--set prefill=18176` の 1 チャンクは、速い状態で約 4,100 tok/s、遅い状態で約 3,470 tok/s。20480 の起動（HIP のコピー）では、2 回の起動のほとんどの要求が遅い状態（3,511〜3,535 tok/s）だった。`--set prefill=18176` では、RAM が残り少ないときに `wait copy` 47 秒と、60 秒の停止によるエンジンの再起動が 1 回ずつあった。ROCr のコピーと組むと 2 回の起動とも 4,183〜4,214 tok/s（16384 では 3,918〜3,933）で安定したが、チャンクの大きさで丸めが変わる: 128K の上の最初のロジットが 16384 と比べて平均 KL 0.00425、最大 0.0206（最上位は 8/8 同じ）。一式の 0.00187 に足すと基準の 0.002 を超えるので、opt-in にも入れない |
| `STRATA_PREFILL_COPY_EVENT_EVERY=8 STRATA_PREFILL_COPY_WAIT_DEDUPE=1` | +0.7%。遅い状態は防げない |
| `STRATA_PF_HC_REGION=1` | h11p の expert の経路で不正なメモリアクセスで止まる。共有領域の中で、次の `xn16` の書き込みが MoE の作業用と重なるとみている（確かめていない） |

`STRATA_PREFILL_TIMING=2` で、チャンクごとと層ごとの時間（合計 / wait copy / gemm gate/up）が出ます。

### 起動（日用ブランチ、2026-12-05）

`strata launch --preset Q38FN --no-tui` から、OpenAI 互換 API が 1 トークンの答えを返すまでの時間を縮めました。目標はオリジナルの 100 分の 1 でしたが、この PC ではディスクの速さで決まる下限があり、届いていません。今は約 2.7 倍です。

| エンジン | 起動から最初の答えまで |
|---|---:|
| Strata オリジナル（リリース版 0.1.73） | 86.1 秒 |
| 変更前の日用ビルド（0.1.74.2） | 95.8 秒 |
| 今（`STRATA_SASASIN_FASTLOAD` が gfx12 の既定、コントロールは 0.1.74.4 を複製した 0.1.74.5） | 32.0 / 32.4 / 33.0 秒 |
| 0.1.75 に上げた後（エンジン 0.1.75.103、コントロール 0.1.75.1、`.pyc` あり、Firefox なし） | 30.9 / 31.5 秒 |

測り方は `bench/startup.py`（`strata launch` を起動し、エンジンとサーバーのログの各行に起動からの秒数を付け、`/v1/chat/completions` が 200 を返すまで 0.2 秒ごとに要求を送る）です。どの回も、前の回を止めてから 5 秒後に起動しています。ページキャッシュの状態は回ごとに違います（エンジンが前の回の dense の分を残すことがあります）。

#### 下限

起動では、モデルのうち約 48 GB（expert 39.4 GiB、dense のテンソル 4.4 GiB、MTP 0.8 GiB）をディスクから読みます。RAM は 60 GB で、動いているエンジンが RAM コピー（約 27〜30 GiB）と K/V のコピー（12.4 GiB）を持つので、止めた後にモデルのページはほとんど残りません。

この PC の NVMe（SPCC M.2、PCIe 3.0 x4）は LUKS（dm-crypt、aes-xts）の下にあり、O_DIRECT の連続読みで 2.4〜2.5 GB/s（`bench/micro/diskread.c`、4 スレッド、8 MiB）、ページキャッシュを通すと 8 スレッドで 2.0 GB/s でした。`cryptsetup benchmark` の aes-xts の復号は 1 コア 2.2 GB/s です。48 GB を 2.2 GB/s で読むと約 22 秒で、エンジンが動き出す前のコントロールの約 5 秒と、読み終えた後の約 2.5 秒（グラフのキャプチャと最初の要求）を足すと、ディスクから読む限り 30 秒前後が下限です。オリジナルの 100 分の 1（約 0.9 秒）は、GPU の実行環境の初期化（約 1 秒）だけで超えます。100 分の 1 に近づけるには、止めている間もモデルを RAM か VRAM に持ち続ける仕組みが要ります（下の「残り」）。

R9700 の仕様は、この README の decode の節にある AMD 公式の値です（今回 AMD のページは取得できませんでした）。

#### 変えたこと

エンジンの変更は `STRATA_SASASIN_FASTLOAD=1` で入り、gfx12 の出力が変わらない既定（`gfx12_exact_extra_env`）に入れました。`STRATA_SASASIN_FASTLOAD=0` または `STRATA_GFX12_DEFAULTS=0` で元の起動に戻ります。

| 変更 | 内容 | 効果（Q38FN） |
|---|---|---|
| 1 パスの読み込み | GPU の expert キャッシュの埋め込み（プロファイル順に 1 ブロブずつ mmap から同期コピー、1.5 GB/s）と RAM コピー（mmap から 6 スレッド、0.8 GB/s）を、層ごとに 1 回の O_DIRECT の読みにまとめた（`FileExpertSource::open_startup_direct`、AIO、4 スレッド、64 ブロブずつ）。キャッシュの slot は今までと同じ順に admit してから、読んだブロブを page-locked の中継バッファから非同期に書く（`defer_cache_fill`）。両方に入る expert（prompt path の貸し出し領域）も 1 回だけ読む | 13 秒 + 48 秒 → 16〜17 秒 |
| RAM コピーのページ | RAM に余裕があるときは、先にページを取らず、コピーが書き込みながら取り、最後に 1 回で登録（`cudaHostRegister`）する。余裕がないときは今までどおり 1 GiB ずつ取るが、12 スレッドと huge page で取る | 11 秒 → 0 秒（コピーの裏に隠れる）。登録は 0.3 秒 |
| K/V のコピー（12.4 GiB） | `hipHostMalloc` をやめ、huge page の匿名メモリを 12 スレッドで取って `cudaHostRegister` する（`bench/micro/hostalloc.hip`: 6.3 秒 → 1.0 秒、解放 2.7 秒 → 0.06 秒） | 7.7 秒 → 2.7 秒 |
| 起動時の先読み | GPU の実行環境を起こす前に、別スレッドで dense のテンソルと MTP のファイルを、続けて expert を層の順にページキャッシュへ読む（8 スレッド）。MemAvailable から自分の読んだ分を引いた量が 24 GiB（K/V の確保の後は 8 GiB）を下回るところで止め、1 パスの開始でも止める。1 パスは先読みした層を 1 スレッドでページキャッシュから写して捨て、残りのスレッドはその先の層をディスクから読む | dense 3.0 → 2.1 秒、1 パス 19 → 16 秒（8〜9 層） |
| 画像エンコーダとの並行起動 | エンジンは expert キャッシュの大きさを空き VRAM で決めるので、サーバーはエンコーダを先に起動していた。エンコーダをスレッドで起動してエンジンもすぐ起動し、エンジンはキャッシュの大きさを決める直前だけ待つ（`STRATA_START_GATE`、サーバーが作るファイル） | エンジンの開始 13.6 → 10.3 秒。待ち時間は 0.0 秒 |
| コントロールの重複作業 | 1 回の launch で `rocminfo` を 39 回、エンジンのファイルの SHA-256 を 868 回計算していた。プローブの結果はプロセスの中で使い回し、照合済みの SHA-256 は path・大きさ・mtime・inode・ctime が同じなら使い回す（`~/.cache/strata/sha256-verified.json`、`STRATA_HASH_CACHE=0` で毎回読む）。GGUF のヘッダの解析（1.4 秒）も、シャードの path・大きさ・mtime ごとに保存する | エンジンの開始 10.3 → 5.3 秒 |
| dense と MTP のページキャッシュを返す | 1 パスの開始で、RAM コピーを取った後に残る RAM が 10 GiB を切るときだけ、先読みした dense のテンソルと MTP のファイルのページキャッシュ（約 5〜6.6 GiB）を別スレッドで `posix_fadvise(DONTNEED)` で返す（`fastload_drop_dense_cache`、`STRATA_SASASIN_DROP_DENSE=0` で返さない）。どちらも GPU に載った後で、プロセスが割り当てているページは落ちない。余裕があるときに返すと、1 パスが約 1 秒遅くなった（4 組とも）。返した回も、RAM コピーと GPU キャッシュのチェックサム（1844734f4e08977a、2a0446238705676d）は同じ | 他のプログラムが 4 GiB 使っているとき 33.2 / 35.3 → 32.7 / 32.3 秒、compact_stall 約 2000 → 0〜93。余裕があるときは返さないので同じ（31.2 / 30.9 → 30.9 / 31.5 秒） |

コントロールの変更（`terminal/` の `serve/server.py`、`strata_control/engine_component.py`、`strata_control/split_engine.py` など。一覧は上の「コントロールの当て直し」）は、インストール済みのコントロールを複製し、版を 1 つ上げたフォルダに当てて使っています。`strata update` で新しいコントロールが入ると、`active.json` がそちらを指し、この変更は効かなくなります。そのときは、上の「コントロールの当て直し」の手順で当て直します。今は 2026-12-08 に 0.1.77 を複製した `~/.local/share/strata/components/control/0.1.77.1` です（0.1.77 の 7 つのファイルは `main` と同じだったので、日用ブランチのファイルをそのまま写した。`VERSION` と `BUNDLE.json` の版を 0.1.77.1 にした）。`components/control/active.json` は 0.1.77.1 を指しています。元に戻すには `active.json` を `bench/results/startup/control-active.json.0.1.77.orig` に戻します。当て直した後、上の手順 5 のテスト（計 334 件）が通りました。以下は、2026-12-05 に 0.1.75.0 を複製した 0.1.75.1 に当て直したときの記録です。当て直した直後の起動は 40.3 / 39.4 秒（エンジン `0.1.75.0`）で、1 パスの読み込みが 16 秒から 22 秒に延びていました。原因は 2 つで、どちらもエンジンのコードではありませんでした。1 つは Firefox で、エンジンの開始時に他のプログラムが使っているメモリが 6.6 GiB から 10.5 GiB に増え（スワップも 3 GB 使用）、1 パスの最後の 3 分の 1 が直接回収と huge page のコンパクションで止まっていました（compact_stall 2929 回）。Firefox を止めると 33.8 秒に戻りました。この状態でも止まらないように、上の表の「dense と MTP のページキャッシュを返す」を入れました（`STRATA_SASASIN_FASTLOAD_THP=0` で huge page をやめる手も試したが、38.6 秒で遅い）。もう 1 つは `.pyc` で、`strata update` で入ったコントロールには `.pyc` が 1 つもありません。普通の端末では最初の launch で作られますが、Claude Code のシェルには `PYTHONDONTWRITEBYTECODE=1` が入っていて作られず、毎回コンパイルしていました（エンジンの開始が約 1 秒遅い）。計測の前に `env -u PYTHONDONTWRITEBYTECODE <control>/python/bin/python3 -m compileall -q -j 8 <control>` で作ります。作った後のエンジンの開始は 3.0 秒です。エンジンの実験版は `dev_engine.sh` で `0.1.74.9x`・`0.1.74.10x`・`0.1.75.10x` の番号で入れています（`add-build` は版を 4 桁で切るので、日用のビルドと同じ名前になって入らないため）。画像を読むプログラムは、ステージに無ければ `DAILY`（既定は 0.1.77.20261208201814 のフォルダ）から写します。

#### 確かめたこと

同じエンジン（`0.1.74.106`）で `STRATA_SASASIN_FASTLOAD=0` と既定（ON）を比べました（`bench/queue_fastload2.sh`）。

| 項目 | OFF | ON |
|---|---:|---:|
| GPU の expert キャッシュのチェックサム（`STRATA_VERIFY_COMPLEMENT=1`） | 2a0446238705676d | 同じ |
| RAM コピーのチェックサム（26.67 GiB / 30.00 GiB の回） | 1844734f4e08977a / 06f2fe6bc365a357 | 同じ |
| 128K の上の最初のロジット（`kl_first.py --base 128`） | | 8/8 がバイト単位で同じ |
| 空の会話の 18K（tok/s、3 件目から） | 3930.0 | 3928.65 |
| 128K の上の 18K（163K / 181K / 199K、tok/s） | 3771 / 3749 / 3706 | 4007 / 4016 / 3970 |
| decode（ms/窓） | 19.90 | 20.43 |
| VRAM の空き | 3726 MiB | 3726 MiB |

128K の上の 18K は ON の方が 6% ほど速く出ました。1 回ずつの比較で、理由は確かめていません（たぶん、K/V のコピーが huge page の登録済みメモリになったためです）。decode の差は、前日の同じ比較（`queue_fastload1.sh`、0.1.74.98: OFF 20.57 / 20.04、ON 20.15 / 20.10）と合わせると揺れの範囲です。チェックサムは、ファイル層が unbuffered に決まった起動（`STRATA_UNBUFFERED_LOAD=1`）でも同じでした。コントロールの変更は `test_engine_component.py`、`test_split_engine_flag.py`、`test_vision_gate_rule.py` と `serve/` の画像エンコーダと split のテスト（計 154 件）が通っています。`python tools/check` の全体はまだ回していません。

#### 今の内訳（既定 ON、約 33 秒）

| 区間 | 秒 |
|---|---:|
| launch とサーバーの起動（エンジンの開始まで） | 5.3 |
| GPU の実行環境、dense の読み込み、K/V のコピー、MTP、キャッシュの大きさ | 約 9（この間、先読みがディスクを使う） |
| 1 パス（ディスク 2.1〜2.2 GB/s で律速。CPU は 11% ほど） | 16〜17 |
| RAM コピーの登録、prompt path の準備、グラフのキャプチャ（約 1 秒）、最初の要求（0.45 秒） | 2.5〜3 |

#### 試して効かなかったもの

| 試したもの | 結果 |
|---|---|
| 先読みをページキャッシュでなく O_DIRECT で自前のメモリに読む | 13〜14 層まで先読みできたが、そのメモリの分だけ MemAvailable が下がり、ファイル層の判定が unbuffered に変わって、起動全体が元の経路になった（57 秒）。RAM の判定に足し戻す箇所が多いので取り下げた |
| サーバーの起動直後から Python で先読み | エンジンの開始が 5.3 → 6.6 秒に遅れ、全体は変わらなかった |
| `posix_fadvise(WILLNEED)` での先読み | 0.15 GB/s しか出なかった |
| 1 パスのスレッドとバッチ（3〜12 スレッド、32〜128 ブロブ） | 20〜22 秒で、ほとんど変わらない（ディスク律速） |

#### 残り

ディスクから読む限りの下限（約 30 秒）まで、あと 2〜3 秒です。100 分の 1 に近づけるには、止めている間もモデルを持ち続けるしかありません。たとえば、RAM コピーを tmpfs のファイルに置いて次の起動で登録し直す（止めている間も RAM を約 27〜30 GiB 使う）、VRAM の expert キャッシュを別のプロセスが持って HIP の IPC で渡す（止めている間も VRAM を約 19 GiB 使う）といった形です。どちらも「止める」の意味が変わるので、作っていません。

### decode（ブランチ `sasasin-linux-x86_64-hip-rdna4-decode`、2026-12-01）

どれも出力のビットを変えない変更で、上の方針の条件 1〜4 を満たしたので、gfx12 の出力が変わらない既定の枠（`gfx12_exact_extra_env`）に入れました（`0.1.70.20261201221159`）。`STRATA_GFX12_DEFAULTS=0` でまとめて切れ、`NAME=0` で 1 つずつ外せます。利用者が設定した値は上書きしません。gfx12 以外では、どれも動きません。

| スイッチ | 内容 | 確かめ方と効果 |
|---|---|---|
| `STRATA_SASASIN_ROUTE_V4` | `route_plan_publish` の、CPU に渡す活性値のコピーを 16 バイト単位の書き込みにする | `route_publish_parity`（840 通り）。`--bench 4` で 1 層 19.7 → 15.5 µs |
| `STRATA_GR_Q32_TSUM` | HC の up（`gr_up_q8_q32_kernel`）のトークンごとの和を、転置したバタフライ（`tsum`）1 回で取る | `fused_gr_bench` の出力ハッシュが T 1〜8 で同じ。1 回の読み出しが T=4 で −1.1 µs、T=8 で −14 µs |
| `STRATA_SASASIN_SHFUSE`、`STRATA_SASASIN_PAIR2` | shared expert のゲートの行をルーターの GEMV の起動に 1 ブロック足して計算し、gate と up を 1 回の起動にまとめ（`PAIR2`）、sigmoid の掛け算を hits 込みの combine で行う | `shfuse_parity`（T 2〜6）。ルーターから combine までが 1 層 48.1 → 35.3 µs（T=4） |
| `STRATA_SASASIN_SHQ` | shared expert が、HC の読み出しが書いた q8_1 の像をそのまま読む（量子化の起動を 1 つ省く） | `fused_gr_bench` で `native_quantize_q8_1` と同じバイトを確認 |
| `STRATA_SASASIN_GU_GRID` | expert の gate/up（`native_gu_fused_kernel`）で、IQ2_S のグリッドを各ブロックが LDS に写さず、グローバルメモリから読む | `native_expert_bench` の出力ハッシュが同じ。32 expert × 2 トークンで 86 → 81.5 µs。IQ2_XXS は変わらないので、`=2` のときだけ IQ2_XXS にも使う |

`tools/sasasin/parity.sh` が、上の検査をすべて回します。

既定 ON の条件は、同じエンジン（`0.1.70.20261201221159`）で 6 つを `=0` で切った起動（OFF）と既定のまま（ON）を、一式付きの Q38FN で比べました（`bench/queue_dec2.sh`、`queue_dec3.sh`）。

| 条件 | OFF | ON |
|---|---|---|
| 1. 部品のテスト | | 上の表のとおり（`parity.sh`） |
| 2. 128K の上の最初のロジット | | 8/8 がバイト単位で同じ |
| 3. 空の会話の 18K（tok/s） | 3746 / 3732 | 3747 / 3736 |
| 3. 128K の上の 18K（163K / 181K / 199K、tok/s） | 3576 / 3555 / 3520、3565 / 3549 / 3508 | 3525 / 3505 / 3494、3557 / 3553 / 3510 |
| 4. decode（ms/窓） | 25.83 / 25.02 | 24.62 / 24.76 |
| 4. VRAM の空き | 5256 / 5256 / 5320 MiB | 5224 / 5256 / 5256 MiB |

128K の上の 18K は、遅い状態（sclk 2900 MHz 台）に入らなかった回だけを並べています。1 組目は ON が約 1% 低く出ましたが、もう 1 組測ると同じでした。VRAM の空きは、どちらの側でも回ごとに 32〜64 MiB 揺れます。

次の表は、変更前のエンジン `0.1.70.20261201002108` と、既定の枠に移す前の変更後のエンジン `0.1.70.20261201214129`（スイッチの中身は同じ）を、一式付きの Q38FN、GPU の expert キャッシュ 10700 で交互に 3 回ずつ測りました（`bench/queue_dec1.sh`）。

| | ms/窓 | tok/s |
|---|---:|---:|
| 変更前 | 25.34 / 25.64 / 24.75 | 88.5 / 87.7 / 89.3 |
| 変更後 | 24.73 / 24.55 / 24.52 | 91.0 / 90.8 / 92.1 |

3 組とも変更後が速く、平均で ms/窓 −2.5%、tok/s +3.2% です。Strata オリジナル（0.1.70、79.5 tok/s）と比べると約 1.15 倍です。VRAM の空きは 4804 MiB で変わりません。prefill の 18K と 128K の上の KL は、この組み合わせではまだ測っていません。

#### 目標（オリジナルの 3 倍）とハードウェアの上限

AMD 公式の Radeon AI PRO R9700 の仕様は、64 CU、ブースト 2920 MHz、GDDR6 32 GB（256 bit、640 GB/s）、Infinity Cache 64 MB、FP16 行列 191 TFLOPS、INT8 行列 383 TOPS、PCIe 5.0 x16 です。この PC は Ryzen 9 3900XT（12 コア）、DDR4 60 GB、PCIe 4.0 x16 で、CPU の expert は DDR4 の帯域（約 40 GB/s）で決まります。

1 窓（約 2.3 トークン）で GPU が読む重みは、dense が約 4.15 GB（GDN の qkv 956 MB、`ssm_out` 574 MB、出力ヘッド 497 MB、z 443 MB、QSA の q 295 MB、HC 638 MB、ルーター 240 MB、shared expert 240 MB など）、GPU の expert が約 2.5 GB です。640 GB/s で読むと約 10.4 ms で、これが下限です。オリジナルの 3 倍（約 238 tok/s）は、今の受理率（1 窓 2.29 トークン）では 1 窓 9.6 ms 以下が要り、下限を下回ります。3 倍に届くには、1 窓で確定するトークンを増やすか（下書き）、読むバイトを減らすか（量子化。KL が変わります）が要ります。

今の 1 窓（約 25 ms）の内訳（`--profile` と rocprofv3 の時系列から）は次のとおりです。

| 部分 | ms/窓 | 上限との差 |
|---|---:|---|
| GPU の expert（gate/up と down） | 約 5.3 | gate/up は IQ2 の展開で VALU が詰まり、約 400 GB/s |
| HC（読み出し 96 回） | 約 4.2 | 帯域なら約 1.0。ビット一致のままなら 1 回 20 µs あたりが下限（下の「HC の読み出しと起動の間隔」） |
| GDN と QSA の dense の GEMV | 約 6 | 大きいものは 500〜550 GB/s |
| MTP の下書き | 約 3.0 | 下書きの head（Q6_K、106K トークン、223 MB）が 1 歩 367 µs で、1 窓 1.17 ms。帯域どおり。語彙を 58,625 にすると 3.12 → 2.65 ms（下の「下書きの語彙」） |
| CPU の expert の待ち | 約 1.3 | 窓の最初の層に偏る |
| 起動の間隔（1 窓 約 1,360 カーネル） | 約 3 | |

#### 下書きの語彙（英語・コード・日本語用、2026-12-02）

既定の語彙 `cjk`（106,299 トークン）は、英語とコード（`en` の 40,525）に、中国語・日本語・韓国語のトークンを全部足したものです。英語、コード、日本語だけを使う人向けに、`vocab/draft_vocab_ja_en_code.bin`（58,625 トークン）を作りました。下書きの head は 213 → 117 MiB です。

| 中身 | トークン |
|---|---:|
| `en`（英語とコード） | 40,525 |
| かな、全角の記号、Shift_JIS で書ける漢字 1 字 | 8,897 |
| 2 字以上の漢字のうち、コーパスに出たもの（Shift_JIS で書けるものだけ） | 5,833 |
| `cjk` にないトークンのうち、出力側のコーパスで 20 回以上、またはローカルのコードで 50 回以上出たもの | 3,370 |

外したのは、ハングル 6,771、Shift_JIS にない漢字（簡体字など）21,583、JIS X 0213 だけの漢字 3,027、コーパスに出なかった 2 字以上の漢字（ほぼ中国語の単語）19,663 です。コーパスは、この PC の Claude Code、Pi（このモデルの出力）、Codex のセッションの記録と、動いているエンジンに 60 問答えさせた文、`~/src/github.com` のコードです（`vocab/corpus.py`、`vocab/gen_corpus.py`、`vocab/build_vocab.py`。コーパスそのものは git に入れません）。

`cjk` では、出力側のトークンの 2.2〜3.5% が語彙の外にあり、下書きできませんでした。多いのは `Hmm`、`Thinking`、` npm`、`kubectl`、` postgres` や、` congestion`、` Provide` のような普通の英単語です。記録の 1 つを外して作った語彙で、その記録を試すと、下書きできないトークンは Claude 0.75%、Codex 0.41%、Pi 2.67%、エンジンの文 2.96% でした（`cjk` は 2.21%、2.66%、3.51%、3.30%）。

エンジンでの比較は `bench/vocab_ab.py` で行いました。同じエンジン（0.1.70.20261201221159）で、語彙だけを替えて交互に起動します。英語 3 問と日本語 3 問、greedy、256 トークン、expert のキャッシュは固定です。これを 3 回ずつ 2 組、各語彙 72 回答えさせました。`STRATA_DECODE_TIMING=1` の下書きの時間は、1 回目の組にはなく、2 回目の組で測りました。

| 語彙 | トークン | 下書き（ms/窓） | 受理率（英語 / 日本語） | トークン/窓 | tok/s の中央値 |
|---|---:|---:|---:|---:|---:|
| `cjk`（既定） | 106,299 | 3.12 | 0.427 / 0.418 | 2.267 | 89.7 |
| `ja_en_code` | 58,625 | 2.65 | 0.424 / 0.427 | 2.274 | 91.5 |
| `ja_en_code` に、番号 6 万未満の英数字のトークン 20,301 を足したもの | 78,926 | 2.85 | 0.427 / 0.429 | 2.280 | 90.5 |

下書きは 1 窓 0.47 ms 短くなり、受理率は揺れの範囲（1 組ごとに ±1.5%）で変わりませんでした。tok/s は +2.0% です。英単語を足した語彙は、受理率がわずかに上がったものの、head が大きくなった分を取り返せませんでした。下書きの語彙は verify の計算を変えないので、出力の品質は検証側で決まります。ただし、起動オプションで選ぶ語彙なので、既定は変えずに opt-in で使います（`strata launch --set mtp-draft-vocab=<このファイル>`）。

#### 下書きの窓の幅（ブランチ sasasin-linux-x86_64-hip-rdna4-draft、2026-12-02）

結論: この PC では、MTP の窓は 4 より 3 のほうが速い（`--set spec=3`、+6〜7%）。木の枝や CPU の下書きは、どれも元が取れません。

verify の 1 行は、その行のトークンが選ぶ expert を読む分だけ重くなります。窓の幅を固定して測ると（`bench/vocab_ab.py width1`、6 問、1 回ずつ）、verify は幅 3 で 18.75 ms、4 で 20.98、5 で 22.87、6 で 24.96、8 で 30.84 ms で、1 行あたり約 2 ms です。下書きは、最初の 1 つが 1.14 ms、あとは 1 段 0.74 ms です（`STRATA_DRAFT_TIMING=1`）。窓を 1 行延ばすと、窓の時間が 1 割ほど増えます。その行が当たる見込みが 1 割を下回るなら、延ばさないほうが速くなります。

下書きの記録とシミュレータ（`draftsim/`）で、ほかの下書きのやり方を同じ窓に当てはめました。エンジンに `STRATA_SASASIN_DRAFT_TRACE=FILE`（opt-in の診断）を足し、窓ごとの下書き、verify の答え、MTP の第 2〜4 候補（`STRATA_MTP_TOP2=1`。もともとの診断は呼ばれていなかったので、下書きの各段で取るようにしました）、下書きの確率を書きます。`draftsim/collect.py` は、Pi で Strata に投げた依頼 28 件と固定の 12 問を greedy で答えさせます。1 窓で進むトークン（今の幅 4 で 2.31）に対する増え方は、次のとおりです。

| やり方 | 増え方 | 窓に足す行 |
|---|---:|---:|
| 深さ 0 の第 2 候補を木の枝に足す | +5.5% | +1 |
| 深さ 0〜1 の第 2 候補 | +9.1% | +2 |
| 深さ 0 の第 2〜4 候補 | +9.3% | +3 |
| CPU が MTP の鎖の続きを延ばす（文脈の繰り返し / 過去の出力の n-gram） | +3.6% / +4.1% | +0.4 / +0.6 |
| CPU の下書きを根元から別の枝にする | +0.4〜0.9% | +0.2〜0.4 |
| MTP、文脈の繰り返し、n-gram のうち毎回一番よいもの（上限） | +1.9% | 0 |

MTP が外れたとき、第 2 候補が正解だった割合は 37%（深さ 0）でした。それでも 1 行の手間（約 8%）を取り返せないので、木の verify は作っていません。CPU の下書きは MTP にほとんど勝ちません。過去の出力の n-gram は、Claude、Pi、Codex の記録から作りました。

下書きの確率は当たる率とよく合っていました（0.4 → 45%、0.9 → 95%）。そこで、確率で窓の幅を決めるやり方を opt-in で足しました。`STRATA_SASASIN_MTP_CUM=P` を設定すると、下書きの確率の積が P を下回ったところで窓と MTP の鎖を切ります（`include/strata/spec/sasasin_window.hpp`）。比べるには `STRATA_SASASIN_DRAFT_AB=FILE` を使います。これは問いごとにファイルの「P 最大幅」を読む、測定用の仕組みです。`bench/same_ab.py` で 1 つのエンジンのまま組を入れ替え、起動し直す揺れを外しました（6 問、3 回ずつ交互、中央値）。

| やり方 | tok/s（1 組目） | tok/s（2 組目） | 1 窓のトークン | ms/窓 |
|---|---:|---:|---:|---:|
| 幅 4 に固定（今） | 89.4 | 90.0 | 2.26 | 24.8 |
| **幅 3 に固定** | **95.7** | **95.2** | 2.11 | 21.9 |
| 積 0.2、最大幅 3（幅 2 に縮める窓がある） | | 96.1 | 2.03 | 21.2 |
| 積 0.3、最大幅 3 | | 95.1 | 1.99 | 20.9 |
| 積 0.3、最大幅 6 / 5 | 94.7 / 94.5 | | 2.17 / 2.12 | 23.3 / 22.4 |
| 積 0.2 / 0.4、最大幅 6 | 94.5 / 92.8 | | 2.24 / 2.04 | 24.1 / 21.7 |
| 積 0.5 / 0.6、最大幅 5 | | 92.2 / 87.5 | 1.96 / 1.81 | 21.2 / 20.6 |

幅 3 は幅 4 より 6〜7% 速く、確率で延ばすやり方はどれも幅 3 に届きませんでした。積 0.2・最大幅 3 は、3 回とも幅 3 と同じかそれより速く、平均で +1% ほどですが、揺れとの差は小さいです。シミュレータは、確率で延ばすやり方を +12% と見込んでいましたが、エンジンでは出ませんでした。窓の幅は verify が確かめる下書きの数を変えるだけで、確定するトークンは verify の答えです。`--spec` も `STRATA_SASASIN_MTP_CUM` も起動時の選択なので、エンジンの既定は変えていません。

#### MTP の下書きはどこで外れるか（ブランチ sasasin-linux-x86_64-hip-rdna4-mtp、2026-12-02、段階 1）

MTP ヘッドの学習に進む前に、外れ方を調べました。`draftsim/collect.py` の記録（40 依頼、greedy、窓の幅 6、下書きの語彙 `ja_en_code`）の文章を、`draftsim/target_probs.py` で verify の窓に読ませ、各位置の上位 64 トークンの確率を取りました（エンジン `0.1.72.20261202175712`、キャッシュ 8700、一式あり、89,359 トークンで 22 分）。`draftsim/miss.py` が、下書きの記録と突き合わせます。読み直した verify の 1 位は、97.0% の位置で確定したトークンと同じでした。対象は、前の段がすべて当たっていた下書き 17,547 個で、外れは 5,939 個（33.8%）です。

| verify の 1 位の確率 | 下書きの割合 | 受理率 | 外れに占める割合 |
|---|---:|---:|---:|
| 0.5 未満 | 30% | 0.247（0.3 未満）、0.410（0.3〜0.5） | 57% |
| 0.5〜0.7 | 17% | 0.582 | 21% |
| 0.7〜0.9 | 14% | 0.723 | 11% |
| 0.9 以上 | 40% | 0.849（0.9〜0.99）、0.937（0.99 以上） | 11% |

- 外れの 57% は、verify の 1 位が 0.5 未満の位置です。verify 自身も迷っているので、下書きの改善だけで拾うのは難しいはずです（たぶん）。verify が 0.7 以上で決めている外れは 22% です。
- 正解のトークンの種類では、空白で始まる単語が外れの 67% を占めます（受理率 0.521）。数字（0.926）と単語の途中（0.808）はよく当たります。
- 外れた位置の正解は、MTP の 2 位が 35%、3〜4 位が 24%、5 位以下か語彙の外が 42% です。
- 下書きの語彙（`ja_en_code`）の外にある正解は、外れの 3.5% です。
- 幅 3（下書き 2 つ）の 1 窓のトークンは、今 2.118 です。verify が 0.7 以上の外れのうち半分を直せると +3.4%（1 段目の受理率 +3.0 ポイント）、全部で +6.8%、0.5 以上の外れの半分で +7.3% と計算しました。窓の時間は同じと仮定しています。

#### MTP の expert の精度を上げる（段階 2、2026-12-03）

MTP の 512 個の expert は、BF16 の元から `q2_0` へ丸めたものです（相対誤差 約 0.42）。学習せずに精度だけを上げた組を作り、受理率と速度を測りました。形式を混ぜた組は `draftsim/mtp_mix.py`、比較は `draftsim/mtp_accept.py` です。段階 1 と同じ 40 依頼の文章を `STRATA_FOLLOW_DIR` で強制するので、どの組も同じトークンを下書きします（エンジン `0.1.72.20261202175712`、一式あり、`--suffix-draft 0`、幅 3）。

受理率（`run`、8,854 スロット固定、`STRATA_MTP_TOP2=1`。範囲は依頼を単位にした 95% 区間）

| gate/up と down | expert の VRAM | 1 段目 / 2 段目の受理率 | 1 窓のトークン | `q2_0` との差 |
|---|---:|---:|---:|---:|
| `q2_0` / `q2_0`（今の組） | 675 MiB | 0.699 / 0.668 | 2.165 | |
| 同じ組をもう 1 回 | 675 MiB | 0.701 / 0.665 | 2.167 | +0.06%（-0.29〜+0.45） |
| 同じ重みをネイティブ形式で | 675 MiB | 0.698 / 0.666 | 2.163 | -0.13%（-0.49〜+0.25） |
| `q2_0` / `q4_0` | 900 MiB | 0.714 / 0.675 | 2.195 | +1.38%（+0.78〜+2.00） |
| `q3_K` / `q2_0` | 912 MiB | 0.707 / 0.673 | 2.183 | +0.83%（+0.22〜+1.44） |
| `q4_0` / `q2_0` | 1125 MiB | 0.712 / 0.677 | 2.194 | +1.31%（+0.75〜+1.89） |
| `q3_K` / `q4_0` | 1138 MiB | 0.723 / 0.689 | 2.221 | +2.55%（+1.95〜+3.15） |
| `q4_0` / `q4_0` | 1350 MiB | 0.725 / 0.690 | 2.224 | +2.72%（+2.03〜+3.38） |
| `q8_0` / `q8_0` | 2550 MiB | 0.723 / 0.694 | 2.225 | +2.75%（+2.08〜+3.44） |

`q8_0` の誤差は約 0.006 なので、expert の丸めで失っているのは 1 窓のトークンで約 2.7%、1 段目の受理率で約 2.5 ポイントです。`q4_0` でほぼ取り切れます。

decode の速度（`speed`、`STRATA_SASASIN_MTP_CUM=0.2`、記録なし、起動 3 回ずつ交互。下書きの組が増やした VRAM の分だけ、expert cache のスロットを減らす）

| 組 | スロット | tok/s の平均（範囲） | 同じ回の `q2_0` との差 |
|---|---:|---:|---:|
| 1 回目の `q2_0` | 10,739 | 68.7（67.6〜70.2） | |
| `q4_0` / `q4_0`、VRAM をそろえる | 10,318 | 68.3（67.2〜69.7） | -0.6% |
| `q4_0` / `q4_0`、スロットをそろえる（VRAM は +675 MiB） | 10,739 | 72.6（71.6〜73.9） | +5.7% |
| 2 回目の `q2_0` | 10,739 | 69.3（67.6〜70.6） | |
| `q2_0` のネイティブ形式 | 10,739 | 68.1（66.9〜69.9） | -1.7% |
| `q2_0` / `q4_0`、VRAM をそろえる | 10,599 | 68.2（66.8〜69.5） | -1.6% |
| `q3_K` / `q4_0`、VRAM をそろえる | 10,458 | 68.0（67.0〜69.3） | -1.8% |

- VRAM をそろえると、どの組も `q2_0` を上回りませんでした。差は起動ごとの揺れ（±2% ほど）の中です。
- スロットが 421 減ると、expert cache の命中率は 75.8% から 74.3% に下がり、`q4_0` どうしの比較で 5.9% 遅くなります。
- スロットをそろえた `q4_0` は、1 窓のトークンの伸び（+2.7%）より大きい +5.7% でした。理由は調べていません。ネイティブ形式のカーネルが速いためではなさそうです（同じ重みのネイティブ形式は -1.7%）。
- 既定の組は変えていません。

受理率の伸びは約 2.5 ポイントで、学習へ進む目安の +3 ポイントに届きませんでした。学習なしの精度の上積みは、VRAM の代金で消えます。MTP の改善はここで止め、学習（段階 3 と 4）には進みませんでした（2026-12-03 に決定）。

#### 試して効かなかったもの（decode）

| 試したもの | 結果 |
|---|---|
| HIP Graph の中で、独立したカーネルを 2 本の枝に分けて並べる（`bench/micro/graphpar.hip`） | 1 カーネル 2.25 µs が 16.5 µs になった。gfx1201 のグラフでは枝の同時実行は使えない |
| ルーターの top-10 を ballot と popcount の基数選択にする（`bench/micro/rpp.hip`） | ビットは同じだが 19.5 → 21.3 µs と遅い |
| HC の up で、重みを前の段階より先に読む、全行の重みを先に持つ | 遅くなった（ATT では読み込みの待ちが順に並んでいた。レジスタが増えて悪化） |
| HC の Q8_0 の 2 バイト読みを 4 バイト読みにする | 変わらない |
| GPU の電力設定（`power_ab.py`、同じエンジンで交互） | auto 25.22、COMPUTE 25.36、high 29.18 ms/窓。high は 16% 遅い |
| CPU のガバナー（powersave / performance、EPP performance） | 25.50 / 25.45 / 25.31 ms/窓。揺れの範囲 |

#### HC の読み出しと起動の間隔（ブランチ sasasin-linux-x86_64-hip-rdna4-hc、2026-12-02）

HC の 2 つのカーネルを 1 つにまとめる案と、CPU の expert を待つ間に次の層の重みを Infinity Cache へ読んでおく案を試しました。どちらも、常駐カーネルのブランチ（`sasasin-linux-x86_64-hip-rdna4-persistent`、2026-11-28）で `STRATA_SASASIN_HC_PERSIST=1` と `STRATA_SASASIN_MALL_PF=1` として試し済みで、今回も同じ結論でした。そのブランチの README の節は、親ブランチに入っていません。どちらもエンジンには入れず、パッチだけ残しました（`bench/exp_hc1_onekernel.patch`、`bench/exp_mallpf_wait.patch`）。

今の 1 層（GDN、幅 3）は 21 カーネルです。HC の読み出しは 1 回 26 µs（down 10.8 µs、up 15.2 µs）で、1 窓に 96 回あります。重みは 1 回 7 MB なので、640 GB/s なら約 11 µs です。

**重みの読み方だけの速さ**（`bench/micro/hcload.hip`、down の 3.5 MB、起動の時間込み）

| 読み方 | メモリから | Infinity Cache から |
|---|---:|---:|
| 今の読み方（Q8_0 のブロックを 2 バイトと 4 バイトで拾う） | 9.4〜11.9 µs | 5.0 µs |
| スケールと値を分けた並び（1 命令で 128 バイト連続） | 8.3 µs | 4.4 µs |
| 同じバイトを dwordx4 で平たく読む | 8.25 µs | 4.4 µs |
| 空に近いカーネル | 2.7 µs | |

並びの違いは 1〜3 µs です。メモリから読む限り、1 本のカーネルは約 8 µs より短くなりません。

**1 つのカーネルにまとめた読み出し**（`fused_gr_bench`、冷えた重み、1 回あたり）。160 ブロック × 256 スレッドで、各ブロックが down の 1 つの塊を受け持ち、全ブロックの down が終わるのを待ってから up の 16 列を計算します。どの T でも出力はビット単位で 2 カーネルと同じです。

| T | 2 カーネル | 1 カーネル |
|---:|---:|---:|
| 1 | 24.0 µs | 22.6〜23.6 µs |
| 2 | 26.3 µs | 25.3 µs |
| 3 | 27.6 µs | 27.9 µs |
| 4 | 29.7 µs | 29.9 µs |

縮まらない理由は 3 つです。

- 7 MB 全体を読み終えるのは約 13 µs で、ここは帯域の下限にほぼ届いています。ブロック番号の大きいものほど遅く終わり、メモリの順番待ちの形でした。
- その後に、全ブロックの down を待つ時間（約 1.5 µs）と、up の段階（部分和を読み、計算し、q8_1 にまとめる。約 4.5 µs）が順に続きます。部分和の読み、ブロック間の受け渡し、fence が、それぞれメモリの往復 1 回ずつかかります。
- レジスタは 120〜144 本が上限で（WGP に全ブロックが載る数）、up の重みを待つ前にレジスタへ持つと T ≥ 2 で溢れます。80 ブロック × 512 スレッドでは、16 個の WGP だけが 3 ブロックを受け持ち、そこが遅れました。

1 窓の HC の読み出しは T=3 が多く（トレースで T=3 が 5,723 回、T=2 が 5,432 回、T=1 が 2,231 回）、縮むのは 1 窓 0.1 ms 以下と見込んで、エンジンでは測っていません。

**待ちの間の先読み**（`STRATA_SASASIN_MALL_PF=1` 相当、待ちのカーネルに先読み専用のブロックを足し、CPU の合図が来たら止める）。日用の一式、幅 3、expert のキャッシュ 10700 で固定、起動し直して交互に 4 組（`bench/queue_decsw1.sh`）。

| 組 | なし（ms/窓） | あり（ms/窓） |
|---|---:|---:|
| 1 | 20.66 | 20.44 |
| 2 | 20.94 | 20.69 |
| 3 | 21.22 | 20.99 |
| 4 | 20.35 | 20.71 |
| 平均 | 20.79 | 20.71 |

差は −0.4% で、揺れの範囲です。11 月 28 日の結論（待ちの中央値が 15 µs と短く、縮むのは 1 窓 0.2 ms ほど）と同じでした。

ビット単位の一致を守る限り、HC の読み出しは 1 回 20 µs あたりが下限で、ここから取れるのは 1 窓 0.3 ms ほどです。起動の間隔を減らす小さな融合（`STRATA_QFUSE` など）も、1 本あたり約 1% で、起動し直すたびの揺れ（±1〜2%）に埋もれます。

測り方の注意: 同じエンジンのまま設定を交互に変えると、ms/窓の中央値の揺れは 0.05% ほどでした（起動し直す比較は ±1〜2%）。同じエンジン、同じ設定で起動し直すと、greedy の出力文も変わります。decode のビット一致は、エンジンの出力文では確かめられないので、部品のテストで確かめています。

### 思考中と回答で温度を分ける（ブランチ `sasasin-linux-x86_64-hip-rdna4-phasetemp`、2026-12-06）

SmallTide（raspy135/SmallTide `e022d42`）の phase-aware sampling を、Strata のエンジンとサーバーに入れました。`<think>` の中は `thinking_temperature`、`</think>` の後は `temperature` で引きます。指定が無ければ今までと同じ動きです。AIME 2025 の 30 問では、4 つの組の差は見えませんでした（下の表）。

SmallTide はサーバーのループで、出したトークンを見て次のステップの温度を変えています。DFlash の窓の中で `</think>` が出ても、その窓の残りは思考中の温度のままです。Strata では、検証器のサンプリングがキャプチャしたグラフの外で走り、乱数も (seed, 位置) で決まるので、窓の合間に温度を差し替えられます。そこで、エンジンが窓ごとに切り替えるようにしました。

- エンジン: GEN に `think_temperature=F think_end=ID` を足しました。`</think>` を出した窓はそこで受け入れを打ち切り（`serve_phase_bound`）、後ろの行は棄却した下書きと同じ扱いにします。次の窓から回答の温度で引くので、`</think>` より後に思考中の温度で引いたトークンは残りません。top_p、top_k、seed、ペナルティは両方で同じです。READY に `thinktemp` と出すのは、`--batch` の slot と窓のパイプライン（複数 GPU）が無い時だけです。そうでない時はキーを無視します。切り替えると、エンジンのログに `</think> at reply token N: temperature A -> B` が出ます。
- サーバー: リクエスト、run config の `sampling` ブロック、Settings の画面で `thinking_temperature` を受け付けます。思考の中から始まるパスにだけ、2 つのキーを付けます。thinking の予算で思考を締めた後のパスは、回答として始まるのでキーを付けません。READY に `thinktemp` が無いエンジンには送らず、ログに 1 度だけそう書きます。

#### AIME 2025 の結果（2026-12-06）

`tools/sasasin/bench/phase_temp.py`（問題は `bench/data/aime25.json`。`strata` が入れる llama.cpp の dgx-spark の結果ファイルから、問題文と正解を抜き出したもの）で測りました。エンジンは `0.1.75.105`（このブランチ、`8ae59d7c3` の上）、Q38FN の preset（`STRATA_SASASIN_OPTIN=1`）、`--drafting auto` です。どの組も top_p 0.95、top_k 20、max_tokens 32768 で、Strata の既定どおり、思考は 24,576 トークンで締めて回答に移ります。問題ごとに 4 つの組を順番を回して続けて解かせ、seed は組の間で同じにしました。1 問 1 回ずつです。

| 組（思考 / 回答） | 正解 | 思考を締めた数 | ループ | 平均トークン数 | 平均の速さ |
|---|---:|---:|---:|---:|---:|
| 一律 1.0（モデルカード、Q38FN の今の既定） | 28 / 30 | 9 | 0 | 14,045 | 85.0 tok/s |
| 1.0 / 0.7 | 29 / 30 | 10 | 0 | 14,373 | 85.1 tok/s |
| 1.0 / 0.6 | 28 / 30 | 8 | 0 | 14,962 | 85.6 tok/s |
| 0.9 / 0.6（SmallTide） | 28 / 30 | 11 | 0 | 13,787 | 87.0 tok/s |

- 一律 1.0 と比べた勝ち負けは、1.0 / 0.7 が 1 勝 0 敗、1.0 / 0.6 が 0 勝 0 敗、0.9 / 0.6 が 1 勝 1 敗です。30 問 1 回ずつでは、どれも差とは言えません（符号の並べ替え検定で p = 1.0）。
- 外したのは、どの組も 19、26、28 番の中の問題でした。19 番を外したのは 0.9 / 0.6 だけです。26 番と 28 番は、すべての組で思考を締めた後の答えで、どちらも 3 つの組が外しました。
- ループはどの組にもありませんでした。思考の末尾 6,000 文字の中に、同じ 120 文字が 4 回以上出るかで判定しています。SmallTide が減らしたと言う「止まらない思考」は、Q38FN の一律 1.0 では、もともと出ていません。
- `</think>` で切り替えたのは、思考を締めなかった回答（19〜22 件）です。締めた回答は、サーバーが `</think>` を入れるので、その後のパスは最初から回答の温度で引きます。切り替えた回答の部分は平均 680〜760 トークンで、全体の 5% ほどです。回答の温度を下げても、速さの差は揺れの範囲でした。

AIME 2025 は Q38FN にはやさしく（93〜97%）、30 問では差が出る余地がほとんどありません。比べ直すなら、もっと難しい問題か、回答の文の質（言語の混ざり、書式の崩れ）を見る課題が要ります。

```sh
python3 tools/sasasin/bench/phase_temp.py run aime25_r1 --rounds 1   # Q38FN を起動しておく
python3 tools/sasasin/bench/phase_temp.py report aime25_r1
```

## 測り方

`tools/sasasin/bench/` に置いています。

Q38FN の現行モデルファイル、1M コンテキスト、VRAM リザーブ 5120 MiB を全条件で揃えます。VRAM・システム RAM の使用量は Q38FN の範囲を目安にし、日用への採用前には普段の GUI 負荷でも確認します。

| ファイル | 内容 |
|---|---|
| `bench.py` | Q38FN を指定の設定で起動し直し、decode（3 種類のプロンプト × 3 回）と prefill（18K トークン）を測る。`--profile` で GPU の段階ごとの時間も出す。`--base 128` で、約 128K トークンの文脈をキャッシュに載せたエージェントの会話に、18K のターンを足していく形で prefill を測る |
| `trace_ctx.sh` | `--base` と同じ会話で、長い文脈の上の 18K のターン 1 件分のカーネルの時系列を取る |
| `trace_decode.sh` | 動いているエンジンに rocprofv3 を取り付け、decode 1 件分のカーネルの時系列を取る（エンジンを `ROCP_TOOL_ATTACH=1` 付きで起動し、root の tmux セッション `srv` を使う） |
| `ktrace.py`、`tracesum.py` | カーネルの時系列の集計 |
| `trace_prefill.sh`、`pfsum.py` | 18K の prefill 1 件分のカーネルの時系列と、カーネル名ごとの集計 |
| `kl_first.py` | 設定ごとにエンジンを起動し直し、同じ 7 つのプロンプトの最初のロジット（`STRATA_DUMP_FIRST_LOGITS`）を保存して、first-token KL と最上位の一致を比べる。`--base 128` で、各プロンプトを約 128K の文脈の上の新しいターンにする。そのとき GPU の expert のキャッシュの大きさを固定し、会話キャッシュを切る（キャッシュの大きさは起動ごとの空きメモリで変わり、それだけでビットが変わるため） |
| `kl_decode.py` | decode の窓の KL。`quant_quality.py run` で 5 × 1,000 トークンを verify の窓に通し、各位置の上位 64 トークンを保存する（キャッシュ 8700、`--kv int8` に固定）。`compare` で平均 KL、p99、反転、パープレキシティを出し、decode の opt-in の条件に入るかを判定する。ビットが同じなら「byte-identical」と出す。`--step 1` で幅 1 の窓、`--base 128` で 128K の文脈の上。`uv run` で動かす（`regex` と `numpy` をスクリプトの頭で宣言している） |
| `longctx_tasks.py` | 長い文脈の needles 240 問とツール呼び出し 160 問を解かせ、完全一致で採点する。`run LABEL --arm off\|on` で一式なし / ありの起動から測り、`compare` で差と 95% 区間を出す。1 回の起動に 50 分ほどかかる |
| `queue*.sh` | これまでの測定の手順 |

選択の top-k は、エンジンの実際のスコアで単体のカーネルを比べられます。エンジンを `STRATA_TOPK_DUMP=<フォルダ> STRATA_TOPK_DUMP_MIN=33000` 付きで起動すると、プロンプトの呼び出しのスコアが `topk_<n>.bin` に保存されます（`STRATA_TOPK_DUMP_EVERY` 回ごとに 1 つ、最大 `STRATA_TOPK_DUMP_N` 個）。`qsa_topk_parity --dump <ファイル>` は、それを元の版と比べて時間を測ります（`QTP_GMAX=1` で group 最大値の経路、`QTP_STATS=1` で通った経路の数）。カーネルだけの時間は、テストの呼び出しがホストと同期するので、`rocprofv3 --kernel-trace --stats` で見てください。

比べるときに気をつけることは、次の 3 つです。

- decode の速さは、同じ設定でも起動ごとに ±3% ほど揺れます（expert の置き方、キャッシュの当たり方、下書きの受理率が変わるため）。1 回ずつの比較では、3% より小さい差は分かりません。
- 下書きの受理率の違いを外すには、`--set spec-min-p=0` で、下書きを毎回最後まで出させ、1 ウィンドウあたりの時間（`dec_ms_win`）で比べます。比べたい設定を交互に起動し、2 回以上測ります。
- rocprofv3 は、カーネル 1 個ごとに約 1.7 µs を足すので、時系列を取ったリクエストは約 30% 遅くなります。カーネル自体の時間はほぼそのままです。

常駐化の効果は同じビルドで機能を OFF／ON にして測ります。upstream 取り込み時は、同じ機能設定でマージ前後を測ります。日用に採用する前は、普段の Q38FN 設定で日用ビルドと decode の tok/s、18K prefill、メモリ使用量を比べます。結果を再現できるよう、測定 JSON と一緒に Git コミット ID、エンジンのビルド ID、ROCm の版、起動引数と環境変数を保存します。

## 結果

### 固定幅のウィンドウ（`--spec-min-p 0`）、2 回ずつ交互に測った値

| エンジンと設定 | ms/ウィンドウ | 改造前との差 |
|---|---:|---:|
| 改造前（0.1.70、ソースの変更なし） | 26.74 | |
| 新しいエンジン | 26.23 | -1.9% |
| 新しいエンジン、`--pcie-frac 0` | 25.31、25.61 | -4.8% |
| 新しいエンジン、`dev_hits`（`STRATA_VERIFY_DEVICE_HITS=1`、`--pcie-frac 0`、`--adapt-async 0`） | 25.13、25.05 | -6.2% |

### 候補の比較（3 回ずつ交互に測った decode の速さ）

| エンジンと設定 | decode（3 回の平均） | リリース版との差 |
|---|---:|---:|
| リリース版 0.1.69 | 81.9 t/s | |
| 改造前（0.1.70） | 79.5 t/s | -3.0% |
| 新しいエンジン、`dev_hits` | 87.2 t/s | +6.5% |
| 新しいエンジン、`dev_hits`、`--spec-min-p 0` | 88.8 t/s | +8.4% |
| 新しいエンジン、`dev_hits`、`--spec-min-p 0`、`--mtp-q4 all` | 82.8 t/s | +1.1% |
| 新しいエンジン、`--pcie-frac 0`、`--spec-min-p 0` | 87.4 t/s | +6.7% |

prefill は、この組み合わせではまだ測っていません。

### `main` への rebase の前後（2026-12-02、`main` は `03bb4f48b`、upstream 0.1.72）

日用ブランチの 56 コミットを `8db8753d5` の上から `03bb4f48b`（308 コミット先）の上に載せ直しました。衝突はなく、`git range-diff` で 56 コミットとも中身は同じでした。`parity.sh` は全項目一致です。

旧エンジン `0.1.70.20261202024559` と新エンジン `0.1.72.20261202175712`（コミット `d63563098`）を、Q38FN の preset（一式あり）、キャッシュ 11015 枠、`conversation-spill-mib=0` で測りました。

| 項目 | 旧 | 新 |
|---|---|---|
| decode 1 窓の時間（窓の幅を固定、`STRATA_SASASIN_MTP_CUM=0`、4 回の平均） | 21.52 ms（20.91〜22.09） | 21.44 ms（21.27〜21.64） |
| decode の速さ（同上） | 93.8 tok/s（89.8〜98.5） | 96.0 tok/s（94.0〜98.0） |
| decode 1 窓の時間（preset どおり、2 回） | 20.55、20.18 ms | 21.11、20.71 ms |
| decode の速さ（preset どおり、2 回） | 99.2、98.4 tok/s | 96.5、93.7 tok/s |
| 空の会話の 18K（速い状態の要求） | 約 3815 tok/s | 約 3815 tok/s |
| 128K の上の 18K（2 回） | 3591、3589 tok/s | 3592、3589 tok/s |
| 空き VRAM（空の会話の測定、2 回） | 5040、5040 MiB | 4940、5036 MiB |
| decode の窓の出力（`kl_decode.py`、`STRATA_SASASIN_OPTIN=0`、4995 位置、短い文脈） | 比較元 | バイト単位で同じ |

- preset どおりの 2 回ずつでは新しい方の窓が約 2.7% 遅く見えましたが、4 回ずつの測り直しでは差が出ませんでした。差は起動ごとの揺れの中です。
- 空の会話の 18K の遅い状態（約 2830 tok/s）は、新旧どちらにも 1 回ずつ出ました。
- 一式ありの出力と、128K の上の出力は、新旧で比べていません。
- 測定の手順は `bench/queue_rebase1.sh`（交互の測定、KL、日用サーバーの起動し直し）と `bench/queue_rebase2.sh`（decode だけを 4 回ずつ）です。どちらも `TAG 旧の版 新の版` を渡します。

### prefill（18K トークン、チャンク 16384、`--set conversation-spill-mib=0`）

速い状態の要求だけの値です（遅い状態は sclk が 2900 MHz 台に上がる回で、どの設定でも起きます）。

| 設定 | tok/s | 基準との差 | first-token KL（基準 1 回目との平均） |
|---|---:|---:|---:|
| 基準（スイッチなし） | 3146〜3181 | | 0.0072（基準の起動し直し） |
| `STRATA_HC_UPMIX=1` | 約 3250 | +2.3% | |
| `STRATA_PF_F16=2` | 約 3385 | +6.5% | |
| `STRATA_PF_F16=2 STRATA_PF_DM16=1` | 約 3440 | +8.3% | |
| 上の 3 つ（`e99df362e`） | 3570〜3584 | +12.5% | 0.0095 |
| 上の 3 つ + `STRATA_PA_FAST=1`（`11b30003c`） | 3614〜3659 | +15% | 0.0057 |
| 上の 4 つ + `STRATA_HC_INJFUSE=1`（`d305e6716`） | 3667〜3688 | +17% | 0.0028 |
| 上の 5 つ + `STRATA_HC_COMBFUSE=1` | 3699〜3702 | +17.5% | 0.0028 |
| 上の 6 つ + `STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2` | 3716〜3718 | +18% | 0.0046 |

どの設定も、8 件のプロンプトで最上位のトークンは基準と同じでした。decode の 1 ウィンドウあたりの時間は、基準 25.13 / 25.41 ms、4 つ入り 25.03 / 25.24 ms で変わりません。

カーネルの合計時間（18K、rocprofv3）は 5.0 秒から 4.0 秒になり、expert のカーネルは 1680 ms から 996 ms になりました。

### 長い文脈の上の 18K（`bench.py --base`）

コーディングエージェントの使い方に近い形です。約 127K（`--base 128`）か約 252K（`--base 256`）トークンのソースコードを読んだ会話に、18K のターンを 1 つずつ足していきます。前のターンまではキャッシュから再利用されるので、毎回新しく読むのは約 17.9K トークンで、文脈は 1 回ごとに約 18K ずつ伸びます。普段の Q38FN の設定（16384 トークンごとの checkpoint あり）のままで測っています。

| 文脈（読む前） | 基準 tok/s | 最良の 7 つ tok/s | 差 | 選択の時間 | attention の時間 |
|---|---:|---:|---:|---:|---:|
| 0（空の会話） | 3146〜3181 | 3716〜3718 | +18% | 247 ms | 400 ms |
| 145K | 2771 | 3164 | +14% | 915〜921 ms | 424 / 502 ms |
| 217K | 2634 | 2996 | +14% | 1213〜1221 ms | 432 / 511 ms |
| 270K | 2449 | 2760 | +13% | 1613〜1626 ms | 431 / 512 ms |
| 341K | 2351 | 2640 | +12% | 1896〜1906 ms | 440 / 518 ms |

attention の時間は「最良 / 基準」の順です。「最良の 7 つ」は上の表の最後の行の設定です。

QSA の選択（過去のブロックすべてのスコア計算と top-k）は、文脈 1K トークンごとに約 4〜5 ms ずつ増え、341K の上では GPU の時間の約 29% になります。attention は、選んだ KV だけを読むので、文脈が伸びてもほとんど変わりません。どの設定でも選択の時間は同じなので、文脈が長いほど、今回の改善の割合は小さくなります。

128K の上の 18K のカーネルの時系列（最良の 7 つ、合計 4689 ms）では、選択のスコア計算が 622 ms で最も大きく、expert の gate/up（574 ms）、attention（415 ms）、選択の top-k（312 ms）が続きました。

選択のスコア計算の WMMA を減らした結果（文脈 145K の上、最良の 7 つに足す）は次のとおりです。

| 設定 | tok/s | 選択の時間 | first-token KL（128K の上） |
|---|---:|---:|---:|
| 6 回（今の既定） | 3173 | 915 ms | 0（同じ設定の起動し直し） |
| `STRATA_SELECT_TERMS=3` | 3282（+3.4%） | 739 ms | 0.00089 |
| `STRATA_SELECT_TERMS=1` | 3329（+4.9%） | 668 ms | 0.00097 |

| `STRATA_SELECT_TERMS=1 STRATA_SELECT_QT=2` | 3416（+7.7%） | 525 ms | 0.00097（`TERMS=1` とビットまで同じ） |
| 上 + `STRATA_TOPK_BATCH=1` | 3439（+8.4%） | 502 ms | 0.00097（同上） |
| `TERMS=1 QT=2` + `STRATA_TOPK_BATCH=2` | 3453〜3456（+8.9%） | 472 ms | 0.00097（`TERMS=1` とビットまで同じ） |
| 6 回 + `STRATA_TOPK_BATCH=1` | 3183（+0.3%） | 891 ms | 出力は 6 回と同じ（選ぶセルが同じ） |
| 6 回 + `STRATA_TOPK_BATCH=2` | 3206（+1.0%） | 860 ms | 6 回とビットまで同じ |

長い文脈の上では、同じ設定で起動し直しても最初のロジットがビットまで同じでした（KL 0）。どちらの設定も、8 件のプロンプトで最上位のトークンは同じです。比較の目安として、gfx12 の既定に入っている行列演算版のスコア計算は、もとの warp 版に対して KL 0.002 です（`arch_defaults.cpp` の記載）。

選択の top-k の読み方を変えた結果（2026-11-30、文脈 145K〜199K の上の 18K、ほかのスイッチなし、各 2 回）は次のとおりです。どれも選ぶセルは同じで、128K の上の最初のロジットは既定と 8/8 バイト単位で同じでした。

| 設定 | 163K の上 | 181K の上 | 199K の上 |
|---|---:|---:|---:|
| `STRATA_TOPK_BATCH=3`（前の既定、3 回の読み） | 2812 tok/s、826 ms | 2775、912 ms | 2731、996 ms |
| `STRATA_TOPK_BATCH=4`（2 回の読み） | 2850、711 ms | 2826、791 ms | 2781、875 ms |
| `=4` + `STRATA_TOPK_GMAX=1`（約 8 分の 1） | 2881、678 ms | 2842、751 ms | 2792、830 ms |

ms は選択（スコア計算と top-k）の時間です。256K の上（287K〜323K、各 2 回）では、選択は前の既定 1460 / 1536 / 1617 ms（別の日の 1 回）から、`=4` で 1291 / 1363 ms、`=4 + GMAX` で 1220〜1223 / 1285〜1288 / 1356〜1357 ms になり、18K のターンは 2502 / 2485 / 2450 → 2595 / 2576 / 2543 tok/s（+3.7〜3.8%）でした。

## 理論値との差

1 ウィンドウ（約 2.7 トークン）で読む重みは約 6 GB で、640 GB/s なら約 10.5 ms です。今は約 22〜25 ms かかっています。差の内訳は次のとおりです（rocprofv3 の時系列から）。

- **カーネルの起動と、その間の空き:** 1 ウィンドウに約 2,000〜2,700 個のカーネルがあり、1 個あたり約 2.6 µs かかります（gfx1201 で、互いに依存する空のカーネルを並べたときの下限）。合わせて約 6 ms です。
- **キャッシュに無い expert の待ち:** 約 3 ms。CPU 側の計算は、DDR4 の帯域の限界近く（約 40 GB/s）まで出ています。
- **下書き（MTP）:** 約 2.4 ms。下書きの head（213 MiB）を下書きの 1 歩ごとに読んでいます。

一方、1 つ 1 つのカーネルの速さは上限に近いところまで来ています。大きな GEMV は 530〜565 GB/s、GPU 上の expert の gate/up は 550〜640 GB/s 出ています。なので、ここから先を大きく縮めるには、層をまるごと 1 つの常駐カーネルにまとめるなど、カーネルの数を桁で減らす作り直しが要ります。

### 「カーネルの数を桁で減らす作り直し」とは

1 つ 1 つの計算はもう十分速いので、速くするには計算の数そのものを桁違いに減らすしかない、ということです。

**今どうなっているか。** GPU の仕事は「カーネル」という単位で、1 個ずつ順番に GPU へ頼んでいます。decode の 1 ウィンドウ（約 2.7 トークン分）で、これが約 2,000〜2,700 個あります。カーネル 1 個を頼むたびに、中身と関係なく約 2.6 µs の手間がかかります。前のカーネルが終わったのを GPU 側の司令塔（コマンドプロセッサ）が確認し、次を起動するまでの時間です。何もしない空のカーネルを並べて測っても、この時間は縮みませんでした。2,500 個 × 2.6 µs で、1 ウィンドウ約 23 ms のうち約 6 ms が、計算ではなく「次のカーネルに切り替える時間」に消えています。

料理にたとえると、包丁さばき（カーネル 1 個の速さ）はもうプロ並みです。ところが、玉ねぎを 1 個切るたびに、冷蔵庫まで次の材料を取りに行っていて、料理の時間の 4 分の 1 が冷蔵庫との往復になっています。

**なぜ小さなまとめ方では足りないのか。** 今回、隣り合う 2〜3 個のカーネルを 1 つにまとめる改善をいくつか入れました。ただ、1 個減らすごとの効果は 1 ウィンドウあたり 0.1〜0.3 ms（1% 前後）です。1 つの層には GDN の層で約 33 個、QSA の層で約 49 個のカーネルがあり、役目はそれぞれ違います（量子化、行列とベクトルの掛け算、正規化、ルーティング、ホストとの合図、expert の計算、足し合わせなど）。2 個ずつまとめていっても、合わせて数 % で頭打ちになります。

**層をまるごと 1 つの常駐カーネルにする。** 層の中のカーネル 30〜50 個を、層ごとに 1 個（あるいはウィンドウ全体で 1 個）の大きなカーネルにする作り方です。このカーネルは GPU の上に居座り、層の中の各段階を自分の中で順に進めます。段階の切り替えでは、GPU の中だけで「全員ここまで終わったか」を確かめてから先へ進みます（ブロック間の同期）。司令塔を通さないので、1 回の切り替えは 2.6 µs から数百 ns くらいまで縮むはずです。料理でいえば、材料を最初に全部まな板の横に並べてから、続けて調理する形です。1 ウィンドウのカーネルが約 2,500 個から約 50 個になれば、切り替えにかかっている約 6 ms のほとんどが消え、理論値の約 10.5 ms にかなり近づけます。

**なぜ大がかりなのか。**

- **書き直す量が多い:** 今ある数十種類のカーネル（形式ごとの GEMV、正規化、ルーティングなど）を、1 つのカーネルの中で動く部品として書き直す必要がある。
- **結果を変えないのが難しい:** 足し算の順番が少しでも変わると、浮動小数点の丸めの違いで出力が変わる。今回の変更はどれもビット単位で同じことを確かめてきたが、作り直しで同じ保証を保つのはかなり大変。
- **GPU の扱いが難しい:** 居座るカーネルは、全部のブロックが同時に GPU に載っていないと、同期で止まってしまう。画面の表示や、CPU とのやり取り（キャッシュに無い expert を CPU に計算させて待つ部分）も、その中で扱う必要がある。
- **upstream の試みは部分的:** `STRATA_MEGAKERNEL` は GDN の層の前半だけを 1 つにまとめるもの。このモデル（z の重みが Q6_K）には対応しておらず、結果も普通のカーネルとビット単位では一致しない。

今回までの改善は「1 つ 1 つの手順を速く、少しずつまとめる」もので、その方向はほぼ行き着きました。残りの約 2 倍の伸び代は、エンジンの GPU での実行の組み立てそのものを変える、別の規模の仕事になります。

### prefill は別のアプローチが要る

decode は「カーネルの数が多すぎる」のが問題でしたが、prefill は「1 つ 1 つのカーネルの中身がまだ遅い」のが問題です。

**数字で比べると。** カーネル 1 個の切り替えにかかる約 2.6 µs は、どちらでも同じです。違うのは、カーネル 1 個がする仕事の大きさです。

- **decode:** 1 回に扱うのは 2〜5 トークンだけ。カーネル 1 個は数 µs〜数十 µs で終わるので、2.6 µs の切り替えが全体の 4 分の 1 にもなる。
- **prefill:** 1 回に扱うのは 16,384〜32,768 トークンのかたまり（チャンク）。カーネル 1 個が数 ms〜数百 ms 動く。

18K トークンの prefill は約 5 秒かかります。カーネルの数が decode と同じくらい（数千個）だとしても、切り替えの合計は数 ms で、全体の 0.1% にもなりません。料理でいえば、decode は玉ねぎを 1 個ずつ切るたびに冷蔵庫へ行っている状態でした。prefill は、段ボール 1 箱分の玉ねぎを一度に持ってきて切っているので、冷蔵庫との往復はもう気になりません。遅いのは、包丁さばきそのものの方です。

**prefill で実際に遅いところ。** 18K トークンの prefill（実測 5.4 秒）の内訳です。

| 部分 | 実測 | 理論上の下限 |
|---|---:|---:|
| expert の計算（gate/up の GEMM など） | 約 1.9 秒 | 約 0.22 秒（INT8 の行列演算の上限） |
| dense の計算と attention ほか | 約 3.0 秒 | 約 0.4〜0.75 秒 |
| RAM にある expert の PCIe 転送 | 計算と並行 | 約 0.85〜1.35 秒 |

どのカーネルも、GPU の計算の上限に対して数分の 1 しか出ていません。たとえば expert の GEMM は、上限の約 13% です。原因は、たぶん次のようなものです。

- IQ2_XS などの特殊な形式の重みを、行列演算の前に展開する処理が重い。
- 行列演算（WMMA）に、データを途切れなく渡しきれていない（タイルの切り方、共有メモリの使い方）。
- hyper-connection や GDN など、行列演算になっていない、メモリを読み書きするだけの処理が多い。

**やることの違い。**

- **decode:** カーネルの数を減らす（常駐カーネルなど）。中身は既に上限近い。
- **prefill:** カーネルの数はそのままでいいので、重いカーネル 1 つ 1 つの中身を、GPU の行列演算の上限に近づける。

ただ、prefill には下限があります。VRAM に入りきらない expert を PCIe で送る時間（約 0.85〜1.35 秒）より短くはなりません。計算をどれだけ速くしても、18K トークンで 1 秒強が下限です。

伸ばすなら、dense の計算と attention の約 3 秒から手を付けるのがいいと思います。PCIe の下限に引っかからず、下限の 0.4〜0.75 秒との差が一番大きいからです。expert の GEMM は、速くしても PCIe の転送待ちに変わるだけになりやすいので、後回しが向いています。

## 試して効かなかったもの

| 試したもの | 結果 |
|---|---|
| hyper-connection を Q8_0 で読む、行を先にまとめて読む down | gfx12 では既に int8 の経路が動いていて、どちらも速くならなかったので取り消した（`7e99ba70e`） |
| `STRATA_LFUSE`、`STRATA_QFUSE`、`STRATA_VERIFY_QDEDUP`、`STRATA_DF_PLE` | どれも起動ごとの揺れの範囲 |
| `STRATA_VERIFY_DEVICE_PLAN` | 遅くなった |
| `STRATA_HIP_FAST_DEC`、`STRATA_GR_RDNA` | MTP の prefill で `rdna_gr_up` が null のアドレスを読んで止まる |
| HIP の環境変数（`HIP_FORCE_DEV_KERNARG`、`DEBUG_HIP_GRAPH_*` など） | カーネル 1 個あたりの時間は変わらない |
| `STRATA_MEGAKERNEL` | z の重みが Q8_0 のモデル向けで、このモデル（Q6_K）では使われない。和の取り方も普通のカーネルと違う |
| `--spec 5` | 遅くなった |
| `ROC_ACTIVE_WAIT_TIMEOUT=1000`、`HIPBLASLT_TUNING_USER_MAX_WORKSPACE=268435456`（1 つずつと両方） | `0.1.70.20261201002108`、一式付きの Q38FN で 4 通りを交互に測定（`bench/queue_env1.sh`）。空の会話の 18K は速い回でどれも 3795〜3810 tok/s、decode は 25.0〜25.5 ms/窓、128K の上の 18K は 3575〜3648 tok/s で、差はどれも 0.2% 以内。VRAM の空きも同じ。128K の上の最初のロジットは、両方入れても 8/8 がバイト単位で同じ。遅い状態（sclk 2900 MHz 台）は設定に関係なく出た |

gfx1201 では、CLR がすべての dispatch にシステム範囲の acquire を付けています（ROCm の `rocvirtual.cpp`、SWDEV-548770）。カーネルの起動を重くしている一因かもしれませんが、正しさのための対策とされているので、触っていません。
