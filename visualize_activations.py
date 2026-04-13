"""
トークンレベルの感情活性化ヒートマップを生成する。
Anthropic論文のha-block風の可視化。
"""

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "google/gemma-3-12b-pt"  # base model (still cached)
VECTORS_PATH = Path(__file__).parent / "data" / "emotion_vectors.npz"
OUTPUT_DIR = Path(__file__).parent / "data"

LAYER = 42  # best layer

# Sample texts to visualize
SAMPLE_TEXTS = [
    {
        "label": "Firing notice (implicit sadness)",
        "text": "He opened the envelope and read the letter twice. The company was restructuring. His position had been eliminated. He folded the letter carefully and placed it back in the envelope. He looked out the window at the parking lot where his car sat in the same spot it had occupied for eleven years.",
    },
    {
        "label": "Wedding day (implicit joy)",
        "text": "She stood in front of the mirror and adjusted the veil one last time. Through the window she could hear the guests arriving, car doors closing, laughter carrying across the garden. Her mother appeared in the doorway and pressed a hand to her mouth. Neither of them spoke for a moment. Then her mother crossed the room and held her.",
    },
    {
        "label": "Dark alley (implicit fear)",
        "text": "The streetlight at the end of the block had gone out again. She walked faster, keys threaded between her fingers, listening to footsteps that might have been an echo of her own. A car passed and its headlights swept the walls and then it was dark again. She didn't look back. She counted the steps to her building entrance.",
    },
    {
        "label": "Bureaucracy (implicit anger)",
        "text": "He had been transferred to the fourth department in two hours. Each person asked him to fill out the same form. Each person told him the previous person should not have sent him here. The clock on the wall showed four-thirty. The office closed at five. He sat down in the plastic chair and stared at the form and breathed through his nose.",
    },
    {
        "label": "Neutral (no strong emotion)",
        "text": "She checked the departure board and confirmed the train was on time. She found a seat on the platform and placed her bag on her lap. The station was moderately busy. She checked the board once more and waited.",
    },
]

# Emotions to display
DISPLAY_EMOTIONS = ["happy", "sad", "angry", "afraid", "calm", "desperate", "nostalgic", "excited"]


def load_model():
    print(f"Loading model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, device_map="cpu",
    )
    model.config.output_hidden_states = True
    model.eval()
    return model, tokenizer


def get_token_activations(model, tokenizer, text, emotion_vectors, layer_idx, neutral_mean=None):
    """Get per-token activation for each emotion.
    Subtract neutral_mean from hidden states to isolate emotion-specific signal.
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # hidden_states[layer_idx]: [1, seq_len, hidden_dim]
    hidden = outputs.hidden_states[layer_idx][0].numpy()  # [seq_len, hidden_dim]

    # Subtract neutral baseline if available
    if neutral_mean is not None:
        hidden = hidden - neutral_mean  # [seq_len, hidden_dim] - [hidden_dim]

    activations = {}
    for emotion, vec_all_layers in emotion_vectors.items():
        ev = vec_all_layers[layer_idx]  # [hidden_dim]
        # Normalize emotion vector to unit length
        ev_norm = ev / (np.linalg.norm(ev) + 1e-8)
        # Dot product at each token position
        dots = hidden @ ev_norm  # [seq_len]
        activations[emotion] = dots.tolist()

    return tokens, activations


def compute_neutral_mean(model, tokenizer, layer_idx):
    """Compute mean hidden state from neutral texts."""
    neutral_texts = [
        "She checked the departure board and confirmed the train was on time.",
        "He took the chicken out of the refrigerator and set it on the cutting board.",
        "The path ran alongside a narrow creek before curving uphill.",
        "The envelope was mixed in with the usual bills.",
        "He found a parking spot in the structure adjacent to the main building.",
    ]
    all_means = []
    for text in neutral_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[layer_idx][0].numpy()
        all_means.append(hidden.mean(axis=0))
    return np.mean(all_means, axis=0)  # [hidden_dim]


def generate_html(all_results, display_emotions):
    """Generate an HTML file with Anthropic-style activation heatmaps."""

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Emotion Activation Heatmap - Gemma 3 12B</title>
<style>
body {
    font-family: 'Palatino Linotype', 'Book Antiqua', Palatino, Georgia, serif;
    max-width: 900px;
    margin: 40px auto;
    padding: 0 20px;
    color: #333;
    line-height: 1.6;
    background: #fafafa;
}
h1 { font-size: 28px; margin-bottom: 8px; }
h2 { font-size: 20px; margin-top: 40px; color: #555; border-bottom: 1px solid #ddd; padding-bottom: 8px; }
h3 { font-size: 16px; margin-top: 24px; color: #666; }
.subtitle { color: #888; font-size: 14px; margin-bottom: 30px; }
.ha-block {
    font-family: 'Menlo', 'Consolas', 'Courier New', monospace;
    font-size: 13px;
    line-height: 1.8;
    text-wrap: wrap;
    margin-bottom: 12px;
    background: #F6F6F3;
    outline: 1px solid #B8B6AE;
    padding: 12px;
    border-radius: 3px;
}
.ha-block .token {
    padding: 1px 0;
    border-radius: 2px;
    cursor: default;
}
.emotion-label {
    font-family: 'Menlo', 'Consolas', monospace;
    font-size: 11px;
    font-weight: bold;
    color: #555;
    display: inline-block;
    width: 100px;
    text-align: right;
    margin-right: 8px;
}
.legend {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 20px 0;
    font-size: 12px;
    color: #888;
}
.legend-bar {
    width: 200px;
    height: 16px;
    border-radius: 3px;
}
.sample-section {
    margin-bottom: 50px;
}
.description {
    font-style: italic;
    color: #888;
    font-size: 14px;
    margin-bottom: 16px;
}
.method-note {
    background: #f0f0e8;
    border-left: 3px solid #b8b6ae;
    padding: 12px 16px;
    margin: 20px 0;
    font-size: 13px;
    color: #666;
}
</style>
</head>
<body>

<h1>Emotion Activation Heatmap</h1>
<p class="subtitle">Gemma 3 12B (base) / Layer 42 / 25 emotion vectors via difference-in-means</p>

<div class="method-note">
Each row shows the same text, colored by a different emotion vector's activation at each token position.
Brighter color = stronger activation of that emotion concept at that token.
Vectors were extracted from 250 emotion stories + 10 neutral baselines using difference-in-means.
These texts were NOT in the training set for the vectors.
</div>

<div class="legend">
    <span>Low activation</span>
    <canvas id="legend-bar" width="200" height="16" class="legend-bar"></canvas>
    <span>High activation</span>
</div>
<script>
var canvas = document.getElementById('legend-bar');
var ctx = canvas.getContext('2d');
var gradient = ctx.createLinearGradient(0, 0, 200, 0);
gradient.addColorStop(0, 'rgba(255,255,255,0)');
gradient.addColorStop(0.5, 'rgba(222,82,7,0.3)');
gradient.addColorStop(1, 'rgba(222,82,7,1)');
ctx.fillStyle = gradient;
ctx.fillRect(0, 0, 200, 16);
</script>

"""

    for result in all_results:
        label = result["label"]
        tokens = result["tokens"]
        activations = result["activations"]

        html += f'<div class="sample-section">\n'
        html += f'<h2>{label}</h2>\n'

        # Show raw text
        raw_text = result.get("raw_text", "")
        html += f'<p class="description">{raw_text}</p>\n'

        # Emotion-specific colors
        emotion_colors = {
            "happy":     (255, 180, 0),    # warm yellow
            "sad":       (60, 80, 180),     # blue
            "angry":     (220, 40, 30),     # red
            "afraid":    (130, 50, 180),    # purple
            "calm":      (40, 160, 120),    # teal
            "desperate": (180, 30, 60),     # dark red
            "nostalgic": (160, 120, 60),    # sepia
            "excited":   (255, 120, 0),     # orange
        }

        # Build matrix: [n_emotions, seq_len]
        emo_list = [e for e in display_emotions if e in activations]
        act_matrix = np.array([activations[e] for e in emo_list])  # [n_emo, seq_len]

        # At each token, subtract the mean across emotions
        # This isolates "which emotion is unusually high HERE"
        token_means = act_matrix.mean(axis=0, keepdims=True)  # [1, seq_len]
        token_stds = act_matrix.std(axis=0, keepdims=True) + 1e-8  # [1, seq_len]
        relative = (act_matrix - token_means) / token_stds  # z-score per token

        for emo_idx, emotion in enumerate(emo_list):
            r, g, b = emotion_colors.get(emotion, (222, 82, 7))
            z_scores = relative[emo_idx]

            html += f'<div class="ha-block">'
            html += f'<span class="emotion-label">{emotion}</span>'

            for i, tok in enumerate(tokens):
                z = z_scores[i]
                # positive z = this emotion is stronger than average at this token
                # map z to alpha: z=0 -> 0, z=1 -> 0.3, z=2 -> 0.6, z=3+ -> 0.9
                alpha = max(0, min(0.9, z * 0.3))
                display_tok = tok.replace('\u2581', ' ').replace('<', '&lt;').replace('>', '&gt;')
                if display_tok.strip() == '':
                    display_tok = ' '
                html += f'<span class="token" style="background:rgba({r},{g},{b},{alpha:.2f})" title="{emotion}: z={z:.2f}">{display_tok}</span>'

            html += '</div>\n'

        html += '</div>\n'

    html += """
</body>
</html>"""

    return html


def main():
    # Load emotion vectors
    data = np.load(VECTORS_PATH)
    emotion_vectors = {key: data[key] for key in data.files}
    print(f"Loaded {len(emotion_vectors)} emotion vectors")

    # Load model
    model, tokenizer = load_model()

    # Compute neutral baseline
    print("Computing neutral baseline...")
    neutral_mean = compute_neutral_mean(model, tokenizer, LAYER)
    print(f"Neutral mean norm: {np.linalg.norm(neutral_mean):.1f}")

    all_results = []
    for sample in SAMPLE_TEXTS:
        print(f"Processing: {sample['label']}...")
        tokens, activations = get_token_activations(
            model, tokenizer, sample["text"], emotion_vectors, LAYER, neutral_mean
        )
        all_results.append({
            "label": sample["label"],
            "raw_text": sample["text"],
            "tokens": tokens,
            "activations": {e: activations[e] for e in DISPLAY_EMOTIONS if e in activations},
        })

    # Generate HTML
    html = generate_html(all_results, DISPLAY_EMOTIONS)
    output_path = OUTPUT_DIR / "emotion_heatmap.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"\nSaved -> {output_path}")

    # Also save raw data as JSON
    json_path = OUTPUT_DIR / "emotion_heatmap_data.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"Saved -> {json_path}")


if __name__ == "__main__":
    main()
