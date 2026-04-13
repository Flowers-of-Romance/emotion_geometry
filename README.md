# emotion_geometry

Anthropic論文 "[Emotion Concepts and their Function in a Large Language Model](https://transformer-circuits.pub/2026/emotions/index.html)" の追試。  
Gemma 3 12B (Google DeepMind) で感情の幾何学（affective circumplex）を検証。

## 結果

- **affective circumplex（valence × arousal）がGemma 3 12Bの内部に存在する** (circumplex alignment score = 1.526, permutation test p < 0.0001)
- **感情ベクトルのactivation steeringで出力が因果的に変化する**
- **感情の幾何学はbaseモデルに既に存在し、post-trainingで強化される** (base score 1.610 > instruct 1.526)
- **5感情→25感情への拡張でベストレイヤーがLayer 2→Layer 42に移動** — 浅い層は文体confound、深い層が概念的構造

## 環境

- Windows 11, AMD Ryzen, 128GB RAM, **CUDAなし**（CPU推論のみ）
- PyTorch 2.11.0+cpu, transformers 5.6.0.dev0
- google/gemma-3-12b-it + google/gemma-3-12b-pt

## 実行順序

```bash
# 1. ストーリー生成（データは data/emotion_stories_expanded.json に同梱済み）
# python generate_stories.py  # Anthropic API必要

# 2. Activation抽出（要Gemma 3 12B、CPU 1-2時間）
python extract_activations.py       # instruct model
python extract_activations_base.py  # base model

# 3. PCA + circumplex alignment分析
python analyze_geometry.py

# 4. 統計的検定
python statistical_tests.py

# 5. 因果実験（activation steering）
python steering_experiment.py

# 6. Base vs instruct比較
python compare_base_instruct.py

# 7. トークンレベル活性化ヒートマップ
python visualize_activations.py
```

## ファイル構成

```
*.py                                    # 実験スクリプト
data/
  emotion_stories_expanded.json         # 260ストーリー（25感情×10トピック + 10 neutral）
  geometry_results.json                 # PCA結果
  steering_results.json                 # steering実験結果
  base_vs_instruct.json                 # base/instruct比較
  emotion_heatmap_data.json             # トークンレベル活性化データ
  emotion_heatmap.html                  # ヒートマップ可視化
```

`.npz`ファイル（感情ベクトル、全層activations）はサイズが大きいため含まれていません。`extract_activations.py` で再生成できます。

## 関連記事

- [感情の幾何学はモデルを超えるか — Gemma 3 12Bでの追試](https://flowers-of-romance.github.io/poptones/posts/emotion-geometry-gemma3/)
- [Activation SteeringによるLLMの解剖 (Qwen3-8B)](https://flowers-of-romance.github.io/poptones/posts/activation-steering/)

## ライセンス

コード: MIT  
ストーリーデータ: CC-BY-4.0  
Gemma 3のモデル重みは [Google Gemma Terms of Use](https://ai.google.dev/gemma/terms) に従います。
