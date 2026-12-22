# visual-harness 仕様書

VLM を検出器、SAM2 をマスク生成器とする、動物写真向けインスタンスセグメンテーション・アノテーションツール。
ユーザーのプロンプトと修正をモデルの挙動に直接反映し、確定したマスクをセグメンテーションモデルの学習データ（COCO）として出力する。

## 1. 前提と制約

| 項目 | 内容 |
|---|---|
| 対象 | 自然画像（馬などの動物）。個体ごとのインスタンスマスク |
| 規模 | 1 プロジェクトあたり数百〜数千枚。バッチで事前推論し、UI でレビューする |
| ホスト | RTX 3060 12GB / RAM 16GB。VLM（〜7B 量子化）と SAM2（small/tiny）を同時に載せる |
| VLM 接続 | OpenAI 互換 Chat Completions API のみ（Ollama / vLLM / LM Studio / OpenRouter / OpenAI） |
| 出力 | COCO JSON（RLE マスク） |

## 2. アーキテクチャ

```
[Browser UI] ──HTTP──> [FastAPI]
                          ├─ Pipeline: VLM 検出 → SAM2 マスク化 → 後処理（除外クラスの差分、属性推定）
                          ├─ VLM Client (OpenAI 互換) + Model Profile（座標系の吸収）
                          ├─ SAM2 (transformers, 画像埋め込みキャッシュ)
                          ├─ Feedback Memory（ガイドライン + few-shot 例）
                          └─ Store: SQLite + 画像/マスクファイル
```

### 2.1 検出（VLM）
- 入力: 画像、プロジェクト設定から組み立てたプロンプト（対象クラス・ポリシー・ガイドライン・few-shot 例）。
- 出力: JSON 配列 `[{"label", "bbox_2d", "point_2d"?, "occluded"?, "note"?}]`。応答から JSON を頑健に抽出（コードフェンス、末尾の欠落、余分なテキストに対応）。
- **Model Profile** がモデルごとの差を吸収する:
  - `coord_format`: `abs_resized`（Qwen2.5-VL: リサイズ後入力画像のピクセル座標）/ `norm1000`（Qwen3-VL・Gemini: 0–1000 正規化）/ `norm1`（0–1 正規化）
  - `bbox_order`: `xyxy` / `yxyx`
  - `resize`: 送信前リサイズ規則（Qwen2.5-VL は 28 の倍数・min/max pixels に揃え、座標を厳密に逆変換）
  - `supports_multi_image`: few-shot 画像を送れるか
  - `json_mode`: `response_format` を使うか
- 組み込みプロファイル: `qwen2.5-vl`, `qwen3-vl`, `gemini`, `generic-norm1000`。YAML で追加可能。

### 2.2 マスク化（SAM2）
- `facebook/sam2.1-hiera-small`（既定）/ `-tiny`。HF transformers 実装を使う。
- 各検出の bbox（＋任意の point）をプロンプトにし、複数マスク候補からスコア最大のものを採用。
- 画像埋め込みは LRU でキャッシュし、対話的修正を数十 ms で返す。
- 後処理:
  - **除外クラスの差分**: ポリシーで「騎手を含めない」とした場合、`person` も補助クラスとして検出し、動物マスクから人物マスクを差し引く。
  - インスタンス間の重なりは、SAM スコアの高い側に画素を割り当てて排他化する（設定で無効化可）。
  - 小さな連結成分の除去、穴埋め（閾値は設定）。

### 2.3 アノテーションポリシー（プロジェクト設定）
```yaml
classes:
  - name: horse
    description: "馬。仔馬も含む"
  - name: dog
    description: "犬"
policy:
  include_tack: true        # 鞍・手綱・馬着をマスクに含める
  include_rider: false      # 騎乗者を含めない → person を検出して差し引く
  min_visible_ratio: 0.0    # これ未満の可視率の個体は無視（VLM への指示）
  extra_instructions: ""    # 自由記述
attributes: [occluded, truncated, iscrowd]
```
- `truncated` は bbox が画像端に接しているかで自動推定する。`occluded` は VLM の推定値を初期値にする。どちらもユーザーが修正できる。
- `iscrowd` は群れなど個体分離が困難な領域に付与し、COCO の `iscrowd=1` で出力する。

## 3. フィードバック機構

| 層 | 契機 | モデル挙動への影響 |
|---|---|---|
| L1 対話的修正 | 正/負クリック、bbox 修正、ブラシ消去、追加・削除・結合・分割、ラベル変更 | SAM2 を即時に再推論し、当該インスタンスのマスクを更新する |
| L2 VLM 再問合せ | 「見落としあり」「#3 は誤検出」などの指摘、または自由文 | 現在の検出に番号付き bbox を描画した画像（Set-of-Mark）と指摘文を VLM に渡し、検出リストの差分（add/remove/relabel）を受け取る |
| L3 Few-shot 記憶 | 画像を「承認」したとき | 修正履歴をプロジェクトのメモリに蓄積し、以降の検出プロンプトへ注入する |

L3 の内容:
- **ガイドライン**: 修正パターン（例: 「遠景の小さい馬を見落としがち」「柵の影を馬と誤認」）から VLM にルール案を生成させ、ユーザーが採否・編集した文をシステムプロンプトに入れる。ユーザーによる直接記述も可能。
- **例示**: 承認済み画像のうち、修正量の多いものを優先して最大 K 枚（既定 2）選び、画像と正解 bbox を few-shot として送る。`supports_multi_image=false` のプロファイルではテキスト要約のみ送る。
- 検出時に使ったプロンプトのハッシュとメモリのバージョンを記録し、どのフィードバックが効いたかを追跡できるようにする。

## 4. データモデル（SQLite）

- `projects(id, name, config_yaml, created_at)`
- `images(id, project_id, path, width, height, status[pending|predicted|in_review|approved|skipped], updated_at)`
- `instances(id, image_id, label, bbox, mask_rle, score, source[vlm|user], attrs_json, sam_prompt_json)`
- `feedback_events(id, image_id, kind, payload_json, created_at)` — すべての修正操作を記録する（L3 の素材であり、監査ログでもある）
- `guidelines(id, project_id, text, status[proposed|active|rejected], origin_event_ids)`
- `runs(id, image_id, profile, prompt_hash, memory_version, raw_response, latency_ms)`

画像は元ファイルのパスを参照し、コピーしない。

## 5. API（主要）

- `POST /projects`、`POST /projects/{id}/images:import`（ディレクトリ指定）
- `POST /projects/{id}/predict`（バッチ。バックグラウンドジョブで実行し、進捗を返す）
- `GET /images/{id}` / `GET /images/{id}/instances`
- `POST /images/{id}/instances/{iid}:refine`（点・bbox → SAM2）
- `POST /images/{id}/instances`、`PATCH`、`DELETE`、`:merge`、`:split`
- `POST /images/{id}:requery`（L2）
- `POST /images/{id}:approve`（L3 に反映）
- `GET/POST /projects/{id}/guidelines`
- `GET /projects/{id}/export/coco`

## 6. UI

- 画像一覧: ステータスで絞り込み、未承認を優先して並べる。
- エディタ: キャンバスにマスクを重ねて表示する。インスタンスパネルでラベル・属性を編集する。
  - 操作: 左クリック=正点 / 右クリック=負点 / ドラッグ=bbox / `B` ブラシ消去 / `N` 新規 / `Del` 削除 / `M` 結合 / `A` 承認して次へ
- 指摘入力欄（L2）、プロジェクト設定（クラス・ポリシー・ガイドライン）。
- フロントエンドはビルド工程を持たない素の JS と Canvas で実装する。

## 7. 実装フェーズ

1. **コア**: 設定、VLM クライアント＋プロファイル＋JSON パーサ、SAM2 ラッパ、パイプライン、CLI（`vh predict img.jpg` で可視化 PNG と JSON を出力）。座標変換とパーサはユニットテストで検証する。
2. **ストア＆バッチ**: SQLite、インポート、バッチ推論ジョブ、COCO エクスポート
3. **API＆エディタ UI**: L1 対話的修正、承認フロー
4. **フィードバック**: L2 再問合せ、L3 ガイドライン・few-shot
5. **仕上げ**: 除外クラス差分・属性、設定 UI、ドキュメント

## 8. 非対象（現時点）

- モデルの微調整（SAM2・VLM とも）
- OpenAI 互換以外の VLM API
- 動画、複数ユーザーの同時編集
