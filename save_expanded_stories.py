#!/usr/bin/env python3
"""
Validate expanded emotion stories JSON file.
"""

import json
import sys
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "emotion_stories_expanded.json"

def main():
    if not DATA_FILE.exists():
        print(f"File not found: {DATA_FILE}")
        print("\nTo create the expanded stories file:")
        print("1. Generate stories for each emotion-topic pair")
        print("2. Include 5 neutral stories (one per topic)")
        print("3. Save as JSON with structure:")
        print("   {")
        print('       "emotion_name": {')
        print('           "topic_name": "story text"')
        print("       },")
        print('       "neutral": {')
        print('           "topic_name": "story text"')
        print("       }")
        print("   }")
        return 1

    with open(DATA_FILE) as f:
        data = json.load(f)

    emotions = {k: v for k, v in data.items() if k != "neutral"}
    neutral = data.get("neutral", {})

    total_stories = sum(len(topics) for topics in emotions.values()) + len(neutral)

    print(f"Expanded Stories Summary")
    print(f"{'=' * 50}")
    print(f"Emotions: {len(emotions)}")
    print(f"Topics per emotion: {len(next(iter(emotions.values())) if emotions else [])}")
    print(f"Neutral stories: {len(neutral)}")
    print(f"Total stories: {total_stories}")
    print(f"\nFile: {DATA_FILE}")

    if total_stories == 130:
        print("\n✓ Complete: 25 emotions × 5 topics + 5 neutral = 130 stories")
        return 0
    else:
        print(f"\n✗ Expected 130 stories, found {total_stories}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
