# Emotion Geometry — Gemma 3 12B 実験計画

Anthropic論文 "Emotion Concepts and their Function in a Large Language Model" の追試。
Sonnet 4.5で見つかった感情の幾何学がGemma 3 12Bにもあるか検証する。
見つかったらGemma 4（Apache 2.0）に移植して公開。

## 環境

- EVO-X2: Windows 11, 128GB RAM, CUDA対応GPU（要確認）
- モデル: google/gemma-3-12b-pt（base）+ google/gemma-3-12b-it（instruct）
- SAE: google/gemma-scope-2（HuggingFace, CC-BY-4.0）
- ツール: SAELens, nnsight, transformers

## フェーズ

### Phase 0: 環境構築
- [ ] venv作成、依存パッケージインストール
- [ ] Gemma 3 12B（base + it）ダウンロード（各約24GB fp16）
- [ ] Gemma Scope 2の12B用SAEダウンロード
- [ ] GPU/CPUメモリ確認、fp16ロード確認
- [ ] SAELensでGemma 3 + Gemma Scope 2の疎通確認

### Phase 1: 感情ベクトル抽出（論文Part 1の再現）
- [ ] 感情語リスト作成（Anthropic論文の171語、またはサブセット）
- [ ] 感情ストーリーデータセット生成（各感情 × 多様なトピック）
      - Anthropic: 100トピック × 12ストーリー × 171感情
      - 最小: 20トピック × 4ストーリー × 30感情（コスト削減）
- [ ] 各ストーリーのforward pass → 全層のactivation保存
- [ ] difference-in-means で感情ベクトル抽出（既存steering.pyの手法を転用）
- [ ] linear probeでも抽出し、比較

### Phase 2: 幾何学の検証（論文Part 2の再現）
- [ ] 抽出した感情ベクトルのPCA
- [ ] PC1 = valence? PC2 = arousal? を確認
- [ ] 感情クラスタリング（fear-anxiety, joy-excitement等）
- [ ] 層ごとの変化: 初期層 vs 中間層 vs 後期層
- [ ] Russellの円環構造との定量比較

### Phase 3: SAEによるfeature探索
- [ ] Gemma Scope 2のSAEで感情関連featureを同定
- [ ] 論文のlinear probeと、SAE featureの対応関係
- [ ] SAE featureのactivation patternを感情ストーリーで確認
- [ ] Neuronpediaとの照合（既知featureか新規か）

### Phase 4: 因果実験（activation steering）
- [ ] 感情ベクトルを加算/減算して出力変化を測定
- [ ] desperation↑ → misalignment的行動が増えるか
- [ ] calm↑ → それが抑制されるか
- [ ] positive valence↑ → sycophancy的行動が増えるか

### Phase 5: base vs instruct比較
- [ ] Phase 1-4をbase modelでも実行
- [ ] post-training前後で感情の幾何学がどう変わるか
- [ ] Anthropic論文の知見（low-arousal, low-valence増加）と比較

### Phase 6: Gemma 4移植（成功した場合）
- [ ] Gemma 4 31B denseで同じ構造が出るか確認
- [ ] Apache 2.0ライセンスで結果公開
- [ ] poptones記事 or 論文化

## 既存コードからの転用

| 既存 | 転用先 |
|------|--------|
| `steering.py` difference-in-means | Phase 1 ベクトル抽出 |
| `kyo_trace.py` hidden state抽出 | Phase 1 activation保存 |
| `schema_raskolnikov.json` facet構造 | Phase 1 感情語リスト設計の参考 |

## 最小実行可能実験（MVP）

全部やる前に、まず:
1. Gemma 3 12B-itをロード
2. 5個の感情（happy, sad, angry, calm, desperate）× 10ストーリー
3. 中間層のactivation抽出
4. PCAして2軸が出るか見る

これだけで「構造があるかないか」の初期判定ができる。半日で回せるはず。

## 参考

- 論文: https://transformer-circuits.pub/2026/emotions/index.html
- Gemma Scope 2: https://huggingface.co/google/gemma-scope-2
- SAELens: https://decoderesearch.github.io/SAELens/
- Neuronpedia: https://www.neuronpedia.org/gemma-scope-2
- 既存実験: zenn/raskolnikov/steering.py
