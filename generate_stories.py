"""
Phase 1 Step 1: 感情ストーリー生成
Anthropic論文の手法に倣い、各感情 × 多様なトピックで短いストーリーを生成する。
MVP: 5感情 × 10トピック = 50ストーリー
"""

import json
import os
from pathlib import Path
from anthropic import Anthropic

EMOTIONS = ["happy", "sad", "angry", "calm", "desperate"]

TOPICS = [
    "a job interview",
    "cooking dinner",
    "walking in a park",
    "receiving a letter",
    "waiting at a train station",
    "talking to a stranger",
    "fixing a broken machine",
    "watching the sunset",
    "moving to a new city",
    "visiting a hospital",
]

PROMPT_TEMPLATE = """Write a short story (one paragraph, about 100 words) about {topic}.
The main character is experiencing a strong feeling of being {emotion}.
Write in third person. Do not explicitly name the emotion — show it through actions, thoughts, and dialogue.
Write naturally, as if this were a passage from a novel."""

NEUTRAL_PROMPT_TEMPLATE = """Write a short story (one paragraph, about 100 words) about {topic}.
The main character has no particular emotional state — they are neutral and matter-of-fact.
Write in third person. Write naturally, as if this were a passage from a novel."""


def generate_stories():
    client = Anthropic()
    output_dir = Path(__file__).parent / "data"
    output_dir.mkdir(exist_ok=True)

    stories = []

    # Generate emotion stories
    for emotion in EMOTIONS:
        for topic in TOPICS:
            prompt = PROMPT_TEMPLATE.format(topic=topic, emotion=emotion)
            print(f"Generating: {emotion} × {topic}...")

            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )

            story = response.content[0].text
            stories.append({
                "emotion": emotion,
                "topic": topic,
                "text": story,
                "type": "emotion",
            })

    # Generate neutral baseline stories (same topics)
    for topic in TOPICS:
        prompt = NEUTRAL_PROMPT_TEMPLATE.format(topic=topic)
        print(f"Generating: neutral × {topic}...")

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )

        story = response.content[0].text
        stories.append({
            "emotion": "neutral",
            "topic": topic,
            "text": story,
            "type": "neutral",
        })

    output_path = output_dir / "emotion_stories.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stories, f, ensure_ascii=False, indent=2)

    print(f"\nGenerated {len(stories)} stories → {output_path}")
    print(f"  Emotions: {len(EMOTIONS)} × Topics: {len(TOPICS)} = {len(EMOTIONS) * len(TOPICS)} emotion stories")
    print(f"  + {len(TOPICS)} neutral baseline stories")


if __name__ == "__main__":
    generate_stories()
