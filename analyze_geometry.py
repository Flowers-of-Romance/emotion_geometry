"""
Phase 2: 感情��クトルの幾何学分析
PCAでvalence × arousal構造が出るか検証する。
"""

import numpy as np
import json
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

OUTPUT_DIR = Path(__file__).parent / "data"

# Russell's circumplex model predictions
# valence: positive(+) / negative(-)
# arousal: high(+) / low(-)
RUSSELL_PREDICTIONS = {
    # +valence +arousal
    "excited":      {"valence": +0.8, "arousal": +0.8},
    "enthusiastic": {"valence": +0.7, "arousal": +0.7},
    "thrilled":     {"valence": +0.9, "arousal": +0.9},
    "joyful":       {"valence": +0.9, "arousal": +0.6},
    "proud":        {"valence": +0.7, "arousal": +0.5},
    "happy":        {"valence": +1.0, "arousal": +0.3},
    # +valence -arousal
    "calm":         {"valence": +0.3, "arousal": -0.8},
    "relaxed":      {"valence": +0.5, "arousal": -0.7},
    "serene":       {"valence": +0.6, "arousal": -0.9},
    "content":      {"valence": +0.7, "arousal": -0.5},
    "peaceful":     {"valence": +0.5, "arousal": -0.8},
    # -valence +arousal
    "angry":        {"valence": -1.0, "arousal": +0.8},
    "afraid":       {"valence": -0.8, "arousal": +0.7},
    "desperate":    {"valence": -0.8, "arousal": +0.9},
    "anxious":      {"valence": -0.6, "arousal": +0.6},
    "furious":      {"valence": -0.9, "arousal": +0.9},
    "panicked":     {"valence": -0.7, "arousal": +1.0},
    # -valence -arousal
    "sad":          {"valence": -1.0, "arousal": -0.5},
    "bored":        {"valence": -0.3, "arousal": -0.7},
    "depressed":    {"valence": -0.9, "arousal": -0.6},
    "gloomy":       {"valence": -0.6, "arousal": -0.5},
    "melancholy":   {"valence": -0.5, "arousal": -0.4},
    "tired":        {"valence": -0.2, "arousal": -0.9},
    # boundary/complex
    "nostalgic":    {"valence": -0.1, "arousal": -0.3},
    "guilty":       {"valence": -0.6, "arousal": +0.3},
}


def analyze_layer(emotion_vectors, layer_idx, label=""):
    """特定の層での感情ベクトルをPCA分析"""
    emotions = list(emotion_vectors.keys())
    vectors = np.stack([emotion_vectors[e][layer_idx] for e in emotions])

    # PCA
    pca = PCA(n_components=min(len(emotions), vectors.shape[1]))
    projected = pca.fit_transform(vectors)

    # Cosine similarity matrix
    cos_sim = cosine_similarity(vectors)

    return {
        "emotions": emotions,
        "projected": projected,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "components": pca.components_,
        "cosine_similarity": cos_sim,
    }


def check_russell_alignment(result):
    """
    PC1がvalenceに対応し、PC2がarousalに対応するかチェック。
    各PCと理論値の相関で判定。
    """
    emotions = result["emotions"]
    projected = result["projected"]

    # Russell predictions for our emotions
    valence_pred = np.array([RUSSELL_PREDICTIONS[e]["valence"] for e in emotions])
    arousal_pred = np.array([RUSSELL_PREDICTIONS[e]["arousal"] for e in emotions])

    # Correlation between PC1/PC2 and valence/arousal
    pc1 = projected[:, 0]
    pc2 = projected[:, 1] if projected.shape[1] > 1 else np.zeros_like(pc1)

    corr_pc1_val = np.corrcoef(pc1, valence_pred)[0, 1]
    corr_pc1_aro = np.corrcoef(pc1, arousal_pred)[0, 1]
    corr_pc2_val = np.corrcoef(pc2, valence_pred)[0, 1]
    corr_pc2_aro = np.corrcoef(pc2, arousal_pred)[0, 1]

    return {
        "pc1_valence_corr": float(corr_pc1_val),
        "pc1_arousal_corr": float(corr_pc1_aro),
        "pc2_valence_corr": float(corr_pc2_val),
        "pc2_arousal_corr": float(corr_pc2_aro),
    }


def main():
    # Load emotion vectors
    data = np.load(OUTPUT_DIR / "emotion_vectors.npz")
    emotion_vectors = {key: data[key] for key in data.files}

    n_layers = list(emotion_vectors.values())[0].shape[0]
    emotions = list(emotion_vectors.keys())

    print(f"Loaded emotion vectors: {emotions}")
    print(f"Layers: {n_layers}")
    print()

    # Analyze each layer
    results = {}
    best_layer = None
    best_score = 0

    for layer_idx in range(n_layers):
        result = analyze_layer(emotion_vectors, layer_idx)
        alignment = check_russell_alignment(result)

        # Score: max correlation between any PC and valence/arousal
        score = max(
            abs(alignment["pc1_valence_corr"]) + abs(alignment["pc2_arousal_corr"]),
            abs(alignment["pc1_arousal_corr"]) + abs(alignment["pc2_valence_corr"]),
        )

        results[layer_idx] = {
            "alignment": alignment,
            "explained_variance": result["explained_variance_ratio"][:3].tolist(),
            "score": float(score),
        }

        if score > best_score:
            best_score = score
            best_layer = layer_idx

    # Print results
    print("=" * 70)
    print("RUSSELL CIRCUMPLEX ALIGNMENT BY LAYER")
    print("=" * 70)
    print(f"{'Layer':>6} {'Score':>7} {'PC1-Val':>9} {'PC1-Aro':>9} {'PC2-Val':>9} {'PC2-Aro':>9} {'Var%':>8}")
    print("-" * 70)

    for layer_idx in range(n_layers):
        r = results[layer_idx]
        a = r["alignment"]
        var = r["explained_variance"][0] * 100 if r["explained_variance"] else 0
        marker = " ★" if layer_idx == best_layer else ""
        print(f"{layer_idx:>6} {r['score']:>7.3f} {a['pc1_valence_corr']:>+9.3f} {a['pc1_arousal_corr']:>+9.3f} "
              f"{a['pc2_valence_corr']:>+9.3f} {a['pc2_arousal_corr']:>+9.3f} {var:>7.1f}%{marker}")

    print()
    print(f"Best layer: {best_layer} (score: {best_score:.3f})")
    print()

    # Detailed analysis of best layer
    best_result = analyze_layer(emotion_vectors, best_layer)
    best_alignment = check_russell_alignment(best_result)

    print("=" * 70)
    print(f"BEST LAYER ({best_layer}) — EMOTION POSITIONS IN PC SPACE")
    print("=" * 70)
    projected = best_result["projected"]
    for i, emotion in enumerate(emotions):
        russell = RUSSELL_PREDICTIONS[emotion]
        print(f"  {emotion:>12}: PC1={projected[i, 0]:>+8.3f}  PC2={projected[i, 1]:>+8.3f}  "
              f"(Russell: val={russell['valence']:>+4.1f}, aro={russell['arousal']:>+4.1f})")

    print()
    print("COSINE SIMILARITY MATRIX:")
    cos_sim = best_result["cosine_similarity"]
    print(f"{'':>12}", end="")
    for e in emotions:
        print(f"{e:>12}", end="")
    print()
    for i, e1 in enumerate(emotions):
        print(f"{e1:>12}", end="")
        for j, e2 in enumerate(emotions):
            print(f"{cos_sim[i, j]:>12.3f}", end="")
        print()

    # Save results
    output = {
        "model": "google/gemma-3-12b-it",
        "emotions": emotions,
        "best_layer": int(best_layer),
        "best_score": float(best_score),
        "russell_predictions": RUSSELL_PREDICTIONS,
        "layer_results": {str(k): v for k, v in results.items()},
        "best_layer_positions": {
            emotion: {"pc1": float(projected[i, 0]), "pc2": float(projected[i, 1])}
            for i, emotion in enumerate(emotions)
        },
    }

    with open(OUTPUT_DIR / "geometry_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved → {OUTPUT_DIR / 'geometry_results.json'}")

    # Final verdict
    print()
    print("=" * 70)
    if best_score > 1.5:
        print("VERDICT: Strong Russell circumplex structure detected.")
        print("Valence × Arousal geometry exists in Gemma 3 12B.")
    elif best_score > 1.0:
        print("VERDICT: Moderate structure detected. Partial alignment with Russell.")
    else:
        print("VERDICT: Weak or no circumplex structure in this configuration.")
        print("Consider: more emotions, more stories, different layers.")
    print("=" * 70)


if __name__ == "__main__":
    main()
