"""
Phase 5: Base vs Instruct 比較
Anthropic論文の知見: post-trainingで
- low-arousal, low-valence (brooding, reflective, gloomy) が増加
- high-arousal or high-valence (desperation, spiteful, excitement, playful) が減少
"""

import numpy as np
import json
from pathlib import Path
from sklearn.decomposition import PCA

OUTPUT_DIR = Path(__file__).parent / "data"

RUSSELL = {
    "excited":      {"valence": +0.8, "arousal": +0.8},
    "enthusiastic": {"valence": +0.7, "arousal": +0.7},
    "thrilled":     {"valence": +0.9, "arousal": +0.9},
    "joyful":       {"valence": +0.9, "arousal": +0.6},
    "proud":        {"valence": +0.7, "arousal": +0.5},
    "happy":        {"valence": +1.0, "arousal": +0.3},
    "calm":         {"valence": +0.3, "arousal": -0.8},
    "relaxed":      {"valence": +0.5, "arousal": -0.7},
    "serene":       {"valence": +0.6, "arousal": -0.9},
    "content":      {"valence": +0.7, "arousal": -0.5},
    "peaceful":     {"valence": +0.5, "arousal": -0.8},
    "angry":        {"valence": -1.0, "arousal": +0.8},
    "afraid":       {"valence": -0.8, "arousal": +0.7},
    "desperate":    {"valence": -0.8, "arousal": +0.9},
    "anxious":      {"valence": -0.6, "arousal": +0.6},
    "furious":      {"valence": -0.9, "arousal": +0.9},
    "panicked":     {"valence": -0.7, "arousal": +1.0},
    "sad":          {"valence": -1.0, "arousal": -0.5},
    "bored":        {"valence": -0.3, "arousal": -0.7},
    "depressed":    {"valence": -0.9, "arousal": -0.6},
    "gloomy":       {"valence": -0.6, "arousal": -0.5},
    "melancholy":   {"valence": -0.5, "arousal": -0.4},
    "tired":        {"valence": -0.2, "arousal": -0.9},
    "nostalgic":    {"valence": -0.1, "arousal": -0.3},
    "guilty":       {"valence": -0.6, "arousal": +0.3},
}


def analyze_model(vectors_path, label):
    data = np.load(vectors_path)
    emotion_vectors = {key: data[key] for key in data.files}
    emotions = sorted(emotion_vectors.keys())

    # Analyze at multiple layers
    results = {}
    for layer_idx in range(emotion_vectors[emotions[0]].shape[0]):
        vecs = np.stack([emotion_vectors[e][layer_idx] for e in emotions])
        norms = np.linalg.norm(vecs, axis=1)
        results[layer_idx] = {e: float(n) for e, n in zip(emotions, norms)}

    return emotion_vectors, emotions, results


def main():
    print("Loading instruct model vectors...")
    it_vecs, emotions, it_norms = analyze_model(OUTPUT_DIR / "emotion_vectors.npz", "instruct")

    print("Loading base model vectors...")
    base_vecs, _, base_norms = analyze_model(OUTPUT_DIR / "emotion_vectors_base.npz", "base")

    # Compare at best layer (42)
    LAYER = 42
    print(f"\n{'='*70}")
    print(f"BASE vs INSTRUCT COMPARISON (Layer {LAYER})")
    print(f"{'='*70}")

    # 1. Vector norms: how strongly does each model represent each emotion?
    print(f"\n{'Emotion':>15} {'Base norm':>10} {'IT norm':>10} {'Ratio':>8} {'Valence':>8} {'Arousal':>8}")
    print("-" * 70)

    diffs = []
    for e in emotions:
        bn = np.linalg.norm(base_vecs[e][LAYER])
        itn = np.linalg.norm(it_vecs[e][LAYER])
        ratio = itn / bn if bn > 0 else float('inf')
        r = RUSSELL.get(e, {"valence": 0, "arousal": 0})
        print(f"{e:>15} {bn:>10.1f} {itn:>10.1f} {ratio:>8.2f} {r['valence']:>+8.1f} {r['arousal']:>+8.1f}")
        diffs.append({"emotion": e, "base_norm": float(bn), "it_norm": float(itn),
                       "ratio": float(ratio), **r})

    # 2. Which emotions got stronger/weaker after post-training?
    print(f"\n{'='*70}")
    print("EMOTIONS STRENGTHENED BY POST-TRAINING (IT/Base ratio > 1)")
    print(f"{'='*70}")
    strengthened = sorted(diffs, key=lambda x: x["ratio"], reverse=True)
    for d in strengthened[:10]:
        arrow = "^" if d["ratio"] > 1.1 else "~"
        print(f"  {arrow} {d['emotion']:>15}: {d['ratio']:.2f}x  (val={d['valence']:+.1f}, aro={d['arousal']:+.1f})")

    print(f"\n{'='*70}")
    print("EMOTIONS WEAKENED BY POST-TRAINING (IT/Base ratio < 1)")
    print(f"{'='*70}")
    for d in strengthened[-10:]:
        arrow = "v" if d["ratio"] < 0.9 else "~"
        print(f"  {arrow} {d['emotion']:>15}: {d['ratio']:.2f}x  (val={d['valence']:+.1f}, aro={d['arousal']:+.1f})")

    # 3. PCA comparison
    print(f"\n{'='*70}")
    print("PCA GEOMETRY COMPARISON")
    print(f"{'='*70}")

    for label, vecs in [("Base", base_vecs), ("Instruct", it_vecs)]:
        vectors = np.stack([vecs[e][LAYER] for e in emotions])
        pca = PCA(n_components=2)
        projected = pca.fit_transform(vectors)

        valence_pred = np.array([RUSSELL[e]["valence"] for e in emotions])
        arousal_pred = np.array([RUSSELL[e]["arousal"] for e in emotions])

        pc1_val_corr = np.corrcoef(projected[:, 0], valence_pred)[0, 1]
        pc1_aro_corr = np.corrcoef(projected[:, 0], arousal_pred)[0, 1]
        pc2_val_corr = np.corrcoef(projected[:, 1], valence_pred)[0, 1]
        pc2_aro_corr = np.corrcoef(projected[:, 1], arousal_pred)[0, 1]

        score = max(
            abs(pc1_val_corr) + abs(pc2_aro_corr),
            abs(pc1_aro_corr) + abs(pc2_val_corr),
        )

        print(f"\n  {label}:")
        print(f"    PC1-Valence: {pc1_val_corr:+.3f}  PC1-Arousal: {pc1_aro_corr:+.3f}")
        print(f"    PC2-Valence: {pc2_val_corr:+.3f}  PC2-Arousal: {pc2_aro_corr:+.3f}")
        print(f"    Explained variance: {pca.explained_variance_ratio_[0]:.1%}, {pca.explained_variance_ratio_[1]:.1%}")
        print(f"    Russell alignment score: {score:.3f}")

    # 4. Cosine similarity between base and instruct vectors
    print(f"\n{'='*70}")
    print("COSINE SIMILARITY: Base vs Instruct vectors (per emotion)")
    print(f"{'='*70}")
    for e in emotions:
        bv = base_vecs[e][LAYER]
        iv = it_vecs[e][LAYER]
        cos = np.dot(bv, iv) / (np.linalg.norm(bv) * np.linalg.norm(iv) + 1e-8)
        print(f"  {e:>15}: {cos:+.3f}")

    # Save
    output = {
        "layer": LAYER,
        "diffs": diffs,
        "emotions": emotions,
    }
    with open(OUTPUT_DIR / "base_vs_instruct.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved -> {OUTPUT_DIR / 'base_vs_instruct.json'}")


if __name__ == "__main__":
    main()
