"""
Phase 1 Step 2: Gemma 3 12B からactivation抽出
各ストーリーのforward passで全層のhidden stateを取得し、
difference-in-meansで感情ベクトルを抽出する。
"""

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = "google/gemma-3-12b-it"
DATA_PATH = Path(__file__).parent / "data" / "emotion_stories_expanded.json"
OUTPUT_DIR = Path(__file__).parent / "data"


def load_model():
    """Gemma 3 12B をCPU + float32でロード（MKL活用）"""
    print(f"Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print(f"Loading model: {MODEL_ID} (this takes a few minutes on CPU)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,  # CPU: float32 for MKL compatibility
        device_map="cpu",
    )
    model.config.output_hidden_states = True
    model.eval()
    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    return model, tokenizer


def extract_hidden_states(model, tokenizer, text, max_length=256):
    """1テキストのforward passで全層hidden stateを取得"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # hidden_states: tuple of (n_layers+1) tensors, each [1, seq_len, hidden_dim]
    # index 0 is embedding layer, 1..n are transformer layers
    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RuntimeError("hidden_states is None — model may not support output_hidden_states")

    # Mean pool over sequence length for each layer
    # → [n_layers+1, hidden_dim]
    layer_means = []
    for hs in hidden_states:
        # hs: [1, seq_len, hidden_dim]
        mean_vec = hs[0].mean(dim=0).numpy()  # [hidden_dim]
        layer_means.append(mean_vec)

    return np.stack(layer_means)  # [n_layers+1, hidden_dim]


def compute_emotion_vectors(activations_by_emotion, neutral_activations):
    """
    Difference-in-means: 各感情のmean activation - neutral mean activation
    Anthropic論文のlinear probe手法の簡易版
    """
    neutral_mean = np.mean(neutral_activations, axis=0)  # [n_layers+1, hidden_dim]

    emotion_vectors = {}
    for emotion, acts in activations_by_emotion.items():
        emotion_mean = np.mean(acts, axis=0)  # [n_layers+1, hidden_dim]
        emotion_vectors[emotion] = emotion_mean - neutral_mean  # [n_layers+1, hidden_dim]

    return emotion_vectors


def main():
    # Load stories
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        stories = json.load(f)

    print(f"Loaded {len(stories)} stories")

    # Load model
    model, tokenizer = load_model()

    # Extract activations
    activations_by_emotion = {}
    neutral_activations = []

    for i, story in enumerate(stories):
        emotion = story["emotion"]
        text = story["text"]
        print(f"[{i+1}/{len(stories)}] Extracting: {emotion} × {story['topic'][:30]}...")

        layer_means = extract_hidden_states(model, tokenizer, text)

        if emotion == "neutral":
            neutral_activations.append(layer_means)
        else:
            if emotion not in activations_by_emotion:
                activations_by_emotion[emotion] = []
            activations_by_emotion[emotion].append(layer_means)

    neutral_activations = np.stack(neutral_activations)  # [n_neutral, n_layers+1, hidden_dim]

    # Compute emotion vectors (difference-in-means)
    print("\nComputing emotion vectors (difference-in-means)...")
    emotion_vectors = compute_emotion_vectors(activations_by_emotion, neutral_activations)

    # Save raw activations and emotion vectors
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Save emotion vectors per layer
    np.savez(
        OUTPUT_DIR / "emotion_vectors.npz",
        **{f"{emotion}": vec for emotion, vec in emotion_vectors.items()},
    )
    print(f"Saved emotion vectors → {OUTPUT_DIR / 'emotion_vectors.npz'}")

    # Save all activations for detailed analysis
    all_activations = {}
    for emotion, acts in activations_by_emotion.items():
        all_activations[emotion] = np.stack(acts)
    all_activations["neutral"] = neutral_activations

    np.savez(
        OUTPUT_DIR / "all_activations.npz",
        **all_activations,
    )
    print(f"Saved all activations → {OUTPUT_DIR / 'all_activations.npz'}")

    # Print summary
    n_layers = list(emotion_vectors.values())[0].shape[0]
    hidden_dim = list(emotion_vectors.values())[0].shape[1]
    print(f"\nSummary:")
    print(f"  Emotions: {list(emotion_vectors.keys())}")
    print(f"  Layers: {n_layers} (embedding + {n_layers-1} transformer layers)")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Stories per emotion: {len(activations_by_emotion[list(activations_by_emotion.keys())[0]])}")
    print(f"  Neutral stories: {len(neutral_activations)}")


if __name__ == "__main__":
    main()
