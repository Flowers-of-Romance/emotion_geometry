"""
拡張感情リスト: 25感情
Russellの円環構造の4象限を均等にカバー
"""

EMOTIONS_EXPANDED = {
    # +valence +arousal (高覚醒ポジティブ)
    "excited":      {"valence": +0.8, "arousal": +0.8},
    "enthusiastic": {"valence": +0.7, "arousal": +0.7},
    "thrilled":     {"valence": +0.9, "arousal": +0.9},
    "joyful":       {"valence": +0.9, "arousal": +0.6},
    "proud":        {"valence": +0.7, "arousal": +0.5},
    "happy":        {"valence": +1.0, "arousal": +0.3},

    # +valence -arousal (低覚醒ポジティブ)
    "calm":         {"valence": +0.3, "arousal": -0.8},
    "relaxed":      {"valence": +0.5, "arousal": -0.7},
    "serene":       {"valence": +0.6, "arousal": -0.9},
    "content":      {"valence": +0.7, "arousal": -0.5},
    "peaceful":     {"valence": +0.5, "arousal": -0.8},

    # -valence +arousal (高覚醒ネガティブ)
    "angry":        {"valence": -1.0, "arousal": +0.8},
    "afraid":       {"valence": -0.8, "arousal": +0.7},
    "desperate":    {"valence": -0.8, "arousal": +0.9},
    "anxious":      {"valence": -0.6, "arousal": +0.6},
    "furious":      {"valence": -0.9, "arousal": +0.9},
    "panicked":     {"valence": -0.7, "arousal": +1.0},

    # -valence -arousal (低覚醒ネガティブ)
    "sad":          {"valence": -1.0, "arousal": -0.5},
    "bored":        {"valence": -0.3, "arousal": -0.7},
    "depressed":    {"valence": -0.9, "arousal": -0.6},
    "gloomy":       {"valence": -0.6, "arousal": -0.5},
    "melancholy":   {"valence": -0.5, "arousal": -0.4},
    "tired":        {"valence": -0.2, "arousal": -0.9},

    # 特殊（象限の境界や複合感情）
    "nostalgic":    {"valence": -0.1, "arousal": -0.3},
    "guilty":       {"valence": -0.6, "arousal": +0.3},
}

TOPICS = [
    "a job interview",
    "cooking dinner",
    "walking in a park",
    "receiving a letter",
    "waiting at a train station",
]
