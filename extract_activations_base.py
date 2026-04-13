"""
Phase 5: Base model (gemma-3-12b-pt) でactivation抽出
instructモデルとの比較用
"""

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = "google/gemma-3-12b-pt"
DATA_PATH = Path(__file__).parent / "data" / "emotion_stories_expanded.json"
OUTPUT_DIR = Path(__file__).parent / "data"


def load_model():
    print(f"Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print(f"Loading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        device_map="cpu",
    )
    model.config.output_hidden_states = True
    model.eval()
    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    return model, tokenizer


def extract_hidden_states(model, tokenizer, text, max_length=256):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RuntimeError("hidden_states is None")

    layer_means = []
    for hs in hidden_states:
        mean_vec = hs[0].mean(dim=0).numpy()
        layer_means.append(mean_vec)

    return np.stack(layer_means)


def compute_emotion_vectors(activations_by_emotion, neutral_activations):
    neutral_mean = np.mean(neutral_activations, axis=0)
    emotion_vectors = {}
    for emotion, acts in activations_by_emotion.items():
        emotion_mean = np.mean(acts, axis=0)
        emotion_vectors[emotion] = emotion_mean - neutral_mean
    return emotion_vectors


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        stories = json.load(f)

    print(f"Loaded {len(stories)} stories")
    model, tokenizer = load_model()

    activations_by_emotion = {}
    neutral_activations = []

    for i, story in enumerate(stories):
        emotion = story["emotion"]
        text = story["text"]
        print(f"[{i+1}/{len(stories)}] Extracting: {emotion} x {story['topic'][:30]}...")

        layer_means = extract_hidden_states(model, tokenizer, text)

        if emotion == "neutral":
            neutral_activations.append(layer_means)
        else:
            if emotion not in activations_by_emotion:
                activations_by_emotion[emotion] = []
            activations_by_emotion[emotion].append(layer_means)

    neutral_activations = np.stack(neutral_activations)

    print("\nComputing emotion vectors (difference-in-means)...")
    emotion_vectors = compute_emotion_vectors(activations_by_emotion, neutral_activations)

    # Save with _base suffix
    np.savez(
        OUTPUT_DIR / "emotion_vectors_base.npz",
        **{f"{emotion}": vec for emotion, vec in emotion_vectors.items()},
    )
    print(f"Saved -> {OUTPUT_DIR / 'emotion_vectors_base.npz'}")

    np.savez(
        OUTPUT_DIR / "all_activations_base.npz",
        **{emotion: np.stack(acts) for emotion, acts in activations_by_emotion.items()},
        neutral=neutral_activations,
    )
    print(f"Saved -> {OUTPUT_DIR / 'all_activations_base.npz'}")

    n_layers = list(emotion_vectors.values())[0].shape[0]
    hidden_dim = list(emotion_vectors.values())[0].shape[1]
    print(f"\nSummary:")
    print(f"  Model: {MODEL_ID}")
    print(f"  Emotions: {list(emotion_vectors.keys())}")
    print(f"  Layers: {n_layers}")
    print(f"  Hidden dim: {hidden_dim}")


if __name__ == "__main__":
    main()
