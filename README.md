# visual-harness

動物写真向けのインスタンスセグメンテーション・アノテーションツール。VLM が個体を検出し、SAM2 がマスクを作り、ブラウザで人が修正・承認したものを COCO（RLE マスク）として書き出す。修正内容は VLM への次の問い合わせに反映される。

```
[ブラウザ UI] ──HTTP──> [FastAPI]
                          ├─ VLM 検出（OpenAI 互換 API + Model Profile で座標系を吸収）
                          ├─ SAM2 マスク化（画像埋め込みを LRU キャッシュ）
                          ├─ 後処理（除外クラスの差し引き・重なりの排他化・小成分除去・属性推定）
                          ├─ フィードバック記憶（ガイドライン + few-shot 例示）
                          └─ SQLite（画像は元ファイルを参照し、コピーしない）
```

仕様の詳細は [SPEC.md](SPEC.md)、推論・手動介入・再推論の流れは [docs/workflow.md](docs/workflow.md) を参照。

## フィードバックの 3 層

| 層 | 操作 | 効果 |
|---|---|---|
| L1 対話的修正 | 正/負クリック、bbox の描き直し、ブラシ消去、追加・削除・結合・分割、ラベル・属性の変更 | SAM2 をその場で再推論してマスクを更新する |
| L2 VLM 再問合せ | 「右奥の馬が見落とされている」などの指摘文 | 番号付き bbox を描いた画像と指摘を VLM に送り、追加・削除・ラベル変更の提案を受け取る。採用した提案だけを適用する |
| L3 記憶 | 画像の承認、ガイドライン案の採否 | 承認済み画像（修正の多い順に最大 2 枚）を few-shot 例示として、有効なガイドラインをプロンプト末尾に入れて、以降の検出に使う |

各推論には、使ったプロンプトのハッシュとメモリのバージョンが記録される。どのフィードバックが効いたかを後から追える。

## 必要環境

- Linux（WSL2 で確認）、NVIDIA GPU（RTX 3060 12GB で確認）
- Python 3.11 以上、[uv](https://docs.astral.sh/uv/)
- OpenAI 互換の VLM サーバ（既定は Ollama + `gemma4:e4b`）

## セットアップ

### 1. 依存関係

```bash
uv sync --extra dev
```

torch と torchvision は CUDA 12.4 版を pytorch のインデックスから取得する。SAM2 の重み（`facebook/sam2.1-hiera-small`）は初回実行時に Hugging Face から自動で取得される。

### 2. VLM（Ollama）

sudo が使える場合は公式のインストーラを使う。

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

sudo なしでユーザー領域に置く場合（`zstd` が必要）:

```bash
mkdir -p ~/.local/ollama
curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -d | tar -x -C ~/.local/ollama
```

サーバを起動してモデルを取得する（約 6.6GB）。ユーザー領域に置いた場合、サーバは常駐しないので、使う前に毎回起動する。

```bash
~/.local/ollama/bin/ollama serve &        # 公式インストーラの場合は常駐サービスとして起動済み
~/.local/ollama/bin/ollama pull gemma4:e4b
```

他の VLM（vLLM、LM Studio、OpenRouter、OpenAI など）を使う場合は、プロジェクト設定の `vlm.base_url`・`vlm.model`・`vlm.profile` を変える。API キーは `vlm.api_key`、環境変数 `VH_API_KEY`、`OPENAI_API_KEY` のいずれかで渡す。

## 起動手順

### 1 枚だけ試す

`/path/to/horse.jpg` は手元の画像のパスに置き換える（リポジトリにサンプル画像は含まれない）。

```bash
uv run vh predict /path/to/horse.jpg -o out
```

`out/horse.png`（マスクを重ねた可視化）と `out/horse.json`（検出結果、マスクの RLE、VLM の生の応答）が出力される。

### プロジェクトとしてレビューする

```bash
uv run vh create horses -c examples/horse.yaml   # プロジェクトを作成
uv run vh import horses /path/to/images          # 画像を登録（再帰的に探す。重複は無視）
uv run vh batch horses                           # 未推論の画像をまとめて推論
uv run vh serve                                  # http://127.0.0.1:8765 を開く
```

インポート・一括推論・プロジェクト設定は UI からも行える。

画像一覧の画面に画像（またはフォルダ）をドラッグ＆ドロップするか、「画像を選択」ボタンで選ぶと、アップロードして推論まで自動で進む。アップロードした画像は元ファイルが無いため、例外としてデータディレクトリの `uploads/<プロジェクトID>/` にコピーを保存する。同じ内容の画像は、ファイル名が違っても 1 枚として扱う。データベースは既定で `data/vh.db` に置かれる（`--db` または環境変数 `VH_DB` で変更）。

### COCO を出力する

```bash
uv run vh export horses -o coco.json --relative-to /path/to/images
```

既定では承認済み（approved）の画像だけを出力する。`--status predicted` などを足すと、他のステータスの画像も含められる。UI の「COCO 出力」ボタンでも取得できる。

## エディタの操作

| 操作 | 内容 |
|---|---|
| クリック / 右クリック | 選択中のインスタンスに正点 / 負点を足して再推論 |
| ドラッグ | 選択中なら bbox を描き直す。未選択なら新規インスタンス |
| Shift+クリック / Ctrl+クリック | インスタンスを選択 / 複数選択（結合用） |
| `N` | 新規モード（クリックかドラッグで追加） |
| `B` | ブラシ消去モード（`[` `]` で太さを変える） |
| `Del` / `M` | 削除 / 選択中のインスタンスを結合 |
| `A` | 承認して次の画像へ |
| `Tab` / `Esc` / `F` | 次のインスタンスを選択 / 選択解除 / 全体表示 |
| ホイール / 中ボタンまたは Space+ドラッグ | 拡大縮小 / 移動 |

右パネルの「VLM に再問合せ」が L2、プロジェクト画面の「フィードバック記憶」が L3（ガイドラインの採否と案の生成）。

## プロジェクト設定

UI のプロジェクト画面にある「設定」から、クラス・ポリシー・除外クラス・属性・VLM 接続（接続テスト付き）・SAM2 モデル・記憶・後処理を編集できる。全項目は同じ画面の「YAML で編集」で直接書き換えられる。保存時に設定を検証し、クラスから外したラベルの個体が残っている場合は警告する（その個体は COCO に出力されない）。

CLI で作る場合は `examples/horse.yaml` を元にする。主な項目:

```yaml
classes:
  - name: horse
    description: "馬。仔馬も含む"
policy:
  include_tack: true      # 鞍・手綱をマスクに含める
  include_rider: false    # 騎乗者・引き手を person として検出し、馬のマスクから差し引く
  exclude:                # 任意の除外クラス。検出してマスクから差し引く
    - name: fence
      description: "wooden paddock fence"
      occludes: true      # この物体に隠された個体を occluded と推定する
vlm:
  base_url: http://127.0.0.1:11434/v1
  model: gemma4:e4b
  profile: gemma4         # qwen2.5-vl / qwen3-vl / gemini / gemma4 / generic-norm1000
memory:
  max_examples: 2         # few-shot 例示の枚数。0 で無効
  use_guidelines: true
```

`include_tack: false` にすると、馬具（`tack`）も検出して差し引く。馬具は遮蔽物としては扱わない。

### 属性の自動推定

- `truncated`: マスクが画像端に接していれば true。
- `occluded`: VLM の推定に加え、次のどちらかで true にする。
  - 他の個体や遮蔽物に、SAM マスクの 3% 以上を削られた
  - マスクの輪郭の 3% 以上に、より手前にある物体が接している。手前かどうかは下端の位置で判定する（地面に立つ動物では、下端が画像の下にある物体ほどカメラに近い）
- `iscrowd`: 自動推定しない。群れなど個体を分けられない領域にユーザーが付ける。

推定値はどれも UI で修正できる。閾値は `postprocess.occluded_loss_ratio`・`contact_ratio` で調整する（`contact_ratio: 0` で輪郭による推定を無効化）。

### Model Profile

モデルごとの座標系の違い（ピクセル座標か 0–1000 正規化か、xyxy か yxyx か）は Model Profile が吸収する。独自のプロファイルは YAML で追加し、`profiles_file` で指定する。`uv run vh profiles` で一覧を表示できる。

## API

UI はすべて次の HTTP API を使う（`/api` 以下）。リクエストとレスポンスの座標は元画像のピクセル（EXIF の回転を適用した向き）。

| メソッド・パス | 内容 |
|---|---|
| `GET/POST /api/projects` | プロジェクトの一覧・作成 |
| `GET /api/projects/{id}`、`PUT /api/projects/{id}/config` | 設定の取得・保存（`config` は JSON、`config_yaml` は YAML） |
| `POST /api/projects/{id}/images:import` | ディレクトリの画像を登録 |
| `POST /api/projects/{id}/images:upload` | 画像のアップロード（multipart の `files`。`?predict=false` で推論しない） |
| `GET /api/projects/{id}/images` | 画像一覧（`?status=` で絞り込み、未承認が先） |
| `POST /api/projects/{id}/predict`、`GET /api/jobs/{jid}` | バッチ推論ジョブの開始・進捗 |
| `GET /api/images/{id}`、`/file`、`/instances` | 画像の情報・表示用 JPEG・インスタンス（`?max=` で表示解像度のマスク） |
| `POST /api/images/{id}/instances/{iid}:refine` | 点・bbox で SAM2 を再推論（L1） |
| `POST /api/images/{id}/instances`、`PATCH`・`DELETE .../{iid}` | インスタンスの追加・ラベルと属性の変更・削除 |
| `POST .../{iid}:erase`、`:split`、`/instances:merge` | ブラシ消去・分割・結合 |
| `POST /api/images/{id}:requery`、`/requery/{eid}:apply` | L2 再問合せと、採用した提案の適用 |
| `POST /api/images/{id}:approve`、`:unapprove`、`:skip`、`:predict` | 承認・承認取消・スキップ・1 枚だけ再推論（承認済みは 409） |
| `GET/POST /api/projects/{id}/guidelines`、`:propose`、`PATCH/DELETE /api/guidelines/{gid}` | L3 ガイドラインの管理と案の生成 |
| `GET /api/projects/{id}/memory` | 次の検出で使われるガイドラインと例示 |
| `POST /api/projects/{id}/vlm:test` | VLM への接続テスト |
| `GET /api/projects/{id}/export/coco` | COCO JSON（既定は承認済みのみ） |
| `GET /api/images/{id}/events`、`/runs` | 修正履歴と推論の記録（プロンプトのハッシュ・メモリのバージョン） |

## テスト

```bash
uv run pytest
```

VLM は擬似サーバに差し替えて、SAM2 は実物を使う。ブラウザ E2E テストはシステムの Google Chrome を Playwright で操作する。スクリーンショットや COCO などの成果物は `out/test-artifacts/` に残る。

## 既知の制約

- Gemma 4 E4B は短いプロンプトの方が安定する。サンプル画像では、ガイドラインや few-shot 例示を入れると検出数が減った。ただし 1 枚での結果なので、効果は記録されたメモリのバージョンごとに承認後の修正量を比べて判断すること。
- L2 で VLM が返す bbox は位置がずれやすい。提案は必ず確認してから適用する。
- 温度 0 でも、Ollama の出力は実行ごとに変わる。同じプロンプトでも、サーバの状態によって検出数が 3〜5 頭変わることを確認している。プロンプトの文面を少し変えただけでも大きく変わる。
- `occluded` を輪郭から推定する処理は、地面に立つ動物を横から撮った写真を前提にしている。閾値は少数の画像で決めたもの。

## ライセンス

[Apache License 2.0](LICENSE)
