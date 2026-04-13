"""
統計的検定:
1. 相関係数のp値 (scipy.stats.pearsonr)
2. Permutation test: ラベルシャッフルでcircumplex alignment scoreの帰無分布を作る
"""

import numpy as np
import json
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA

OUTPUT_DIR = Path(__file__).parent / "data"

CIRCUMPLEX = {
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


def compute_alignment(vectors_by_emotion, layer_idx, emotions, valence_pred, arousal_pred):
    """Compute circumplex alignment score for a given layer."""
    vecs = np.stack([vectors_by_emotion[e][layer_idx] for e in emotions])
    pca = PCA(n_components=2)
    projected = pca.fit_transform(vecs)

    pc1 = projected[:, 0]
    pc2 = projected[:, 1]

    r_pc1_val, p_pc1_val = stats.pearsonr(pc1, valence_pred)
    r_pc1_aro, p_pc1_aro = stats.pearsonr(pc1, arousal_pred)
    r_pc2_val, p_pc2_val = stats.pearsonr(pc2, valence_pred)
    r_pc2_aro, p_pc2_aro = stats.pearsonr(pc2, arousal_pred)

    score = max(
        abs(r_pc1_val) + abs(r_pc2_aro),
        abs(r_pc1_aro) + abs(r_pc2_val),
    )

    return {
        "score": score,
        "pc1_val": (r_pc1_val, p_pc1_val),
        "pc1_aro": (r_pc1_aro, p_pc1_aro),
        "pc2_val": (r_pc2_val, p_pc2_val),
        "pc2_aro": (r_pc2_aro, p_pc2_aro),
        "explained_variance": pca.explained_variance_ratio_.tolist(),
    }


def permutation_test(vectors_by_emotion, layer_idx, emotions, valence_pred, arousal_pred,
                      n_permutations=10000):
    """Permutation test: shuffle emotion labels and recompute score."""
    # Observed score
    observed = compute_alignment(vectors_by_emotion, layer_idx, emotions, valence_pred, arousal_pred)
    observed_score = observed["score"]

    # Null distribution
    null_scores = []
    rng = np.random.default_rng(42)
    for _ in range(n_permutations):
        # Shuffle the valence/arousal labels (not the vectors)
        perm = rng.permutation(len(emotions))
        shuffled_val = valence_pred[perm]
        shuffled_aro = arousal_pred[perm]

        vecs = np.stack([vectors_by_emotion[e][layer_idx] for e in emotions])
        pca = PCA(n_components=2)
        projected = pca.fit_transform(vecs)
        pc1, pc2 = projected[:, 0], projected[:, 1]

        r1v = np.corrcoef(pc1, shuffled_val)[0, 1]
        r1a = np.corrcoef(pc1, shuffled_aro)[0, 1]
        r2v = np.corrcoef(pc2, shuffled_val)[0, 1]
        r2a = np.corrcoef(pc2, shuffled_aro)[0, 1]

        score = max(abs(r1v) + abs(r2a), abs(r1a) + abs(r2v))
        null_scores.append(score)

    null_scores = np.array(null_scores)
    p_value = np.mean(null_scores >= observed_score)

    return observed_score, null_scores, p_value


def main():
    # Load vectors
    for model_label, vectors_path in [("instruct", "emotion_vectors.npz"), ("base", "emotion_vectors_base.npz")]:
        print(f"\n{'='*70}")
        print(f"MODEL: {model_label}")
        print(f"{'='*70}")

        data = np.load(OUTPUT_DIR / vectors_path)
        vectors = {key: data[key] for key in data.files}

        emotions = sorted(vectors.keys())
        valence_pred = np.array([CIRCUMPLEX[e]["valence"] for e in emotions])
        arousal_pred = np.array([CIRCUMPLEX[e]["arousal"] for e in emotions])

        # 1. Correlation p-values for best layer (42)
        LAYER = 42
        print(f"\n--- Pearson correlations (Layer {LAYER}, n={len(emotions)}) ---")
        result = compute_alignment(vectors, LAYER, emotions, valence_pred, arousal_pred)

        print(f"  PC1 vs valence:  r = {result['pc1_val'][0]:+.3f}, p = {result['pc1_val'][1]:.2e}")
        print(f"  PC1 vs arousal:  r = {result['pc1_aro'][0]:+.3f}, p = {result['pc1_aro'][1]:.2e}")
        print(f"  PC2 vs valence:  r = {result['pc2_val'][0]:+.3f}, p = {result['pc2_val'][1]:.2e}")
        print(f"  PC2 vs arousal:  r = {result['pc2_aro'][0]:+.3f}, p = {result['pc2_aro'][1]:.2e}")
        print(f"  Alignment score: {result['score']:.3f}")
        print(f"  Explained var:   {result['explained_variance'][0]:.1%}, {result['explained_variance'][1]:.1%}")

        # 2. Permutation test
        print(f"\n--- Permutation test (n_permutations=10000) ---")
        observed, null_dist, p_perm = permutation_test(
            vectors, LAYER, emotions, valence_pred, arousal_pred, n_permutations=10000
        )
        print(f"  Observed score:  {observed:.3f}")
        print(f"  Null mean:       {null_dist.mean():.3f}")
        print(f"  Null std:        {null_dist.std():.3f}")
        print(f"  Null 95th pctl:  {np.percentile(null_dist, 95):.3f}")
        print(f"  Null 99th pctl:  {np.percentile(null_dist, 99):.3f}")
        print(f"  Null max:        {null_dist.max():.3f}")
        print(f"  p-value:         {p_perm:.4f}")

        if p_perm == 0:
            print(f"  (p < {1/10000:.1e}, observed score exceeded all {10000} permutations)")

        # 3. Also test a few other layers for comparison
        print(f"\n--- Permutation test across layers ---")
        print(f"{'Layer':>6} {'Score':>8} {'p-value':>10} {'Null mean':>10} {'Null 95%':>10}")
        for layer in [2, 8, 12, 20, 30, 42, 48]:
            obs, null, p = permutation_test(vectors, layer, emotions, valence_pred, arousal_pred, n_permutations=5000)
            print(f"{layer:>6} {obs:>8.3f} {p:>10.4f} {null.mean():>10.3f} {np.percentile(null, 95):>10.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
