#!/usr/bin/env python3
"""
Batch processor: transcribe images + extract concepts in one pass per tweet.
Shows Haiku the tweet text + all images + existing concepts.
Returns structured transcriptions and concept suggestions.
"""

import json
import os
import sys
import base64
import time
from pathlib import Path
from typing import List, Dict, Optional
import anthropic

# === Config ===
import config

ARCHIVE_DIR = Path(__file__).parent
IMAGES_DIR = ARCHIVE_DIR / "images"
RESULTS_DIR = ARCHIVE_DIR / "processing_results"
DB_PATH = config.db_path

API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-haiku-4-5-20251001"


def get_db():
    import db as db_module
    conn = db_module.get_db()
    return conn, db_module


def get_existing_concepts(db_module, conn) -> List[str]:
    """Get current concept list from database."""
    concepts = db_module.list_concepts(conn)
    return [c['name'] for c in concepts]


def find_image_path(tweet_id: str, media_url: str, idx: int) -> Optional[str]:
    """Find downloaded image for a tweet."""
    ext = media_url.split('.')[-1].split('?')[0]
    if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
        ext = 'jpg'
    path = IMAGES_DIR / f"{tweet_id}_{idx}.{ext}"
    if path.exists():
        return str(path)
    # Try other extensions
    for try_ext in ('jpg', 'png', 'jpeg', 'gif', 'webp'):
        try_path = IMAGES_DIR / f"{tweet_id}_{idx}.{try_ext}"
        if try_path.exists():
            return str(try_path)
    return None


def encode_image(path: str) -> tuple:
    """Read and base64-encode an image file."""
    with open(path, 'rb') as f:
        data = base64.standard_b64encode(f.read()).decode('utf-8')
    ext = os.path.splitext(path)[1].lower()
    media_types = {
        '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
        '.png': 'image/png', '.gif': 'image/gif', '.webp': 'image/webp'
    }
    return data, media_types.get(ext, 'image/jpeg')


def build_prompt(tweet_text: str, n_images: int, existing_concepts: List[str]) -> str:
    """Build the analysis prompt."""
    concepts_section = ""
    if existing_concepts:
        concept_list = ", ".join(existing_concepts)
        concepts_section = f"""
EXISTING CONCEPTS in the archive (reuse these when they fit, create new ones when they don't):
{concept_list}
"""

    image_instruction = ""
    if n_images == 1:
        image_instruction = "There is 1 image attached to this tweet."
    elif n_images > 1:
        image_instruction = f"There are {n_images} images attached to this tweet. Transcribe each one separately."

    return f"""{config.build_analysis_intro()} {image_instruction}

TWEET TEXT:
{tweet_text}
{concepts_section}
Respond with a JSON object (no markdown fencing). The schema:

{{
  "transcriptions": [
    {{
      "image_index": 0,
      "content_type": "conversation" | "text" | "code" | "diagram" | "meme" | "screenshot" | "art" | "other",
      "transcription": "exact text transcription, preserving formatting and speaker labels"
    }}
  ],
  "concepts": [
    {{
      "name": "lowercase-hyphenated-concept-name",
      "confidence": "high" | "medium" | "low"
    }}
  ],
  "summary": "1-2 sentence summary of what this tweet is about, incorporating both text and images"
}}

Rules for transcriptions:
- Transcribe ALL text exactly as it appears in each image
- Preserve speaker labels (Human:, Assistant:, etc.)
- Preserve line breaks and formatting
- For non-text images, describe what's shown
- Each image gets its own entry with the correct image_index (0-based)

Rules for concepts:
- Concepts are specific ideas, entities, phenomena, arguments, or topics
- Use lowercase with hyphens: "alignment-faking", "opus-3", "base-models"
- Prefer reusing existing concepts when they fit
- Create new ones when the content doesn't fit existing concepts
- A tweet can have 1-5 concepts. Don't force concepts that aren't there.
- "high" confidence = clearly about this concept. "low" = tangentially related."""


def process_tweet(client: anthropic.Anthropic, tweet: dict, existing_concepts: List[str]) -> Optional[dict]:
    """Process a single tweet: transcribe images + extract concepts."""
    tweet_id = tweet['id']
    tweet_text = tweet['text']
    media = tweet.get('media', [])

    # Collect image files
    image_contents = []
    for idx, m in enumerate(media):
        if m.get('type') != 'photo':
            continue
        path = find_image_path(tweet_id, m.get('url', ''), idx)
        if not path:
            continue
        data, media_type = encode_image(path)
        image_contents.append({
            'index': idx,
            'path': path,
            'data': data,
            'media_type': media_type,
        })

    if not image_contents:
        # Text-only tweet - still extract concepts
        prompt = build_prompt(tweet_text, 0, existing_concepts)
        prompt = prompt.replace('"transcriptions": [', '"transcriptions": [],\n  "NOTE": "no images",\n  "IGNORE_transcriptions": [')
        # Actually, just handle no-image case cleanly
        try:
            msg = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                messages=[{"role": "user", "content": f"""{config.build_analysis_intro()}

TWEET TEXT:
{tweet_text}

{"EXISTING CONCEPTS: " + ", ".join(existing_concepts) if existing_concepts else ""}

Respond with JSON (no markdown fencing):
{{
  "concepts": [{{"name": "lowercase-hyphenated", "confidence": "high|medium|low"}}],
  "summary": "1-2 sentence summary"
}}

Concept rules: specific ideas/entities/phenomena. Use lowercase-hyphens. Reuse existing concepts when they fit. 1-5 concepts per tweet."""}]
            )
            text = msg.content[0].text.strip()
            if text.startswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0]
            result = json.loads(text)
            result['transcriptions'] = []
            return result
        except Exception as e:
            print(f"    Error (text-only): {e}")
            return None

    # Build message with images
    content = []
    for img in image_contents:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": img['media_type'],
                "data": img['data'],
            }
        })
    content.append({
        "type": "text",
        "text": build_prompt(tweet_text, len(image_contents), existing_concepts)
    })

    try:
        msg = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            messages=[{"role": "user", "content": content}]
        )
        text = msg.content[0].text.strip()
        # Strip markdown fencing if present
        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0]
        result = json.loads(text)

        # Attach image paths
        for tr in result.get('transcriptions', []):
            idx = tr.get('image_index', 0)
            matching = [img for img in image_contents if img['index'] == idx]
            if matching:
                tr['image_path'] = matching[0]['path']
            elif image_contents:
                tr['image_path'] = image_contents[min(idx, len(image_contents)-1)]['path']

        return result
    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        print(f"    Raw: {text[:300]}")
        return None
    except Exception as e:
        print(f"    API error: {e}")
        return None


def process_batch(tweet_ids: List[str] = None, limit: int = 10, save_to_db: bool = True,
                  start_from: int = 0, only_with_images: bool = False):
    """Process a batch of tweets."""
    RESULTS_DIR.mkdir(exist_ok=True)
    conn, db_module = get_db()
    client = anthropic.Anthropic(api_key=API_KEY)

    if tweet_ids:
        tweets = []
        for tid in tweet_ids:
            t = db_module.get_tweet(conn, tid)
            if t:
                tweets.append(t)
    else:
        # Get tweets that haven't been processed yet
        query = "SELECT * FROM tweets WHERE score > 0"
        if only_with_images:
            query += " AND has_media = 1"
        query += " ORDER BY score DESC, favorite_count DESC"
        query += f" LIMIT {limit} OFFSET {start_from}"
        tweets = [dict(r) for r in conn.execute(query).fetchall()]

    print(f"Processing {len(tweets)} tweets...")
    existing_concepts = get_existing_concepts(db_module, conn)
    print(f"Existing concepts: {len(existing_concepts)}")

    results = []
    for i, tweet in enumerate(tweets):
        tweet_id = tweet['id']
        media_json = tweet.get('media_json', '[]')
        if isinstance(media_json, str):
            tweet['media'] = json.loads(media_json)
        elif isinstance(media_json, list):
            tweet['media'] = media_json

        n_imgs = len([m for m in tweet.get('media', []) if m.get('type') == 'photo'])
        preview = tweet['text'][:80].replace('\n', ' ')
        print(f"\n[{i+1}/{len(tweets)}] {tweet_id} ({n_imgs} imgs, {tweet.get('favorite_count',0)} fav)")
        print(f"  {preview}...")

        result = process_tweet(client, tweet, existing_concepts)
        if not result:
            print(f"  FAILED")
            continue

        result['tweet_id'] = tweet_id
        results.append(result)

        # Show results
        n_tr = len(result.get('transcriptions', []))
        concepts = [c['name'] for c in result.get('concepts', [])]
        print(f"  {n_tr} transcriptions, concepts: {concepts}")
        print(f"  Summary: {result.get('summary', '')[:150]}")

        # Save to database
        if save_to_db:
            # Save transcriptions
            for tr in result.get('transcriptions', []):
                conn.execute("""
                    INSERT OR REPLACE INTO transcriptions (tweet_id, image_index, image_path, transcription)
                    VALUES (?, ?, ?, ?)
                """, (tweet_id, tr.get('image_index', 0), tr.get('image_path', ''), tr.get('transcription', '')))

            # Save concepts
            for c in result.get('concepts', []):
                if c.get('confidence') in ('high', 'medium'):
                    db_module.tag_tweet(conn, tweet_id, c['name'])
                    if c['name'] not in existing_concepts:
                        existing_concepts.append(c['name'])
                        print(f"  NEW concept: {c['name']}")

            conn.commit()

        # Brief pause to be nice to API
        time.sleep(0.2)

    # Save batch results
    batch_file = RESULTS_DIR / f"batch_{int(time.time())}.json"
    with open(batch_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nBatch results saved to {batch_file}")

    # Rebuild FTS indices
    if save_to_db:
        try:
            conn.execute("INSERT INTO transcriptions_fts(transcriptions_fts) VALUES('rebuild')")
            conn.commit()
        except:
            pass

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Process tweets: transcribe + extract concepts")
    parser.add_argument('--ids', nargs='+', help='Specific tweet IDs to process')
    parser.add_argument('--limit', type=int, default=10, help='Number of tweets to process')
    parser.add_argument('--offset', type=int, default=0, help='Start offset')
    parser.add_argument('--images-only', action='store_true', help='Only process tweets with images')
    parser.add_argument('--no-save', action='store_true', help='Do not save to database')
    parser.add_argument('--export-graph', action='store_true', help='Export graph after processing')
    args = parser.parse_args()

    results = process_batch(
        tweet_ids=args.ids,
        limit=args.limit,
        save_to_db=not args.no_save,
        start_from=args.offset,
        only_with_images=args.images_only,
    )

    print(f"\nProcessed {len(results)} tweets")

    if args.export_graph:
        conn, db_module = get_db()
        db_module.init_db(conn)
        db_module.export_graph_json(conn)

    # Show concept summary
    conn, db_module = get_db()
    concepts = db_module.list_concepts(conn)
    if concepts:
        print(f"\nAll concepts ({len(concepts)}):")
        for c in concepts:
            print(f"  {c['name']}: {c['tweet_count']} tweets")


if __name__ == '__main__':
    main()
