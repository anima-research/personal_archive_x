#!/usr/bin/env python3
"""
Image transcription pass (OCR + description).

Sends tweet text + all images per tweet to Haiku 4.5 vision.
Asks only for text transcription — no concepts, no tagging.
Caches results to JSON and saves to SQLite.
Runs concurrent API calls for speed.

Usage:
    python3 transcribe.py                  # process all unfinished tweets with media
    python3 transcribe.py --limit 100      # process 100 tweets
    python3 transcribe.py --workers 20     # use 20 concurrent workers (default: 15)
    python3 transcribe.py --ids ID1 ID2    # process specific tweets
    python3 transcribe.py --stats          # show progress
"""

import json
import os
import re
import sys
import base64
import time
import threading
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import anthropic

# === Config ===
import config

ARCHIVE_DIR = Path(__file__).parent
IMAGES_DIR = ARCHIVE_DIR / "images"
CACHE_FILE = ARCHIVE_DIR / "transcription_cache.json"
DB_PATH = config.db_path

API_KEY_FILE = Path(os.environ.get("API_KEY_FILE", "API_KEYS.txt"))
MODEL = "claude-haiku-4-5-20251001"

WORKERS = 15
SAVE_EVERY = 50  # save cache to disk every N completed tweets


def load_api_key() -> str:
    text = API_KEY_FILE.read_text()
    for line in text.split('\n'):
        if 'anthropic' in line.lower() and 'sk-ant-' in line:
            match = re.search(r'(sk-ant-[A-Za-z0-9_-]+)', line)
            if match:
                return match.group(1)
    raise ValueError("Could not find Anthropic API key in API_KEYS.txt")


def get_db():
    import db as db_module
    conn = db_module.get_db()
    return conn, db_module


# === Cache ===

def load_cache() -> Dict[str, str]:
    if CACHE_FILE.exists():
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_cache(cache: Dict[str, str]):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, ensure_ascii=False)


# === Image handling ===

def find_image_path(tweet_id: str, media_url: str, idx: int) -> Optional[str]:
    ext = media_url.split('.')[-1].split('?')[0]
    if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
        ext = 'jpg'
    path = IMAGES_DIR / f"{tweet_id}_{idx}.{ext}"
    if path.exists():
        return str(path)
    for try_ext in ('jpg', 'png', 'jpeg', 'gif', 'webp'):
        try_path = IMAGES_DIR / f"{tweet_id}_{idx}.{try_ext}"
        if try_path.exists():
            return str(try_path)
    return None


def find_video_thumb_path(tweet_id: str, idx: int) -> Optional[str]:
    """Find video thumbnail path."""
    path = IMAGES_DIR / f"{tweet_id}_{idx}_thumb.jpg"
    if path.exists():
        return str(path)
    return None


def encode_image(path: str) -> tuple:
    with open(path, 'rb') as f:
        data = base64.standard_b64encode(f.read()).decode('utf-8')
    ext = os.path.splitext(path)[1].lower()
    media_types = {
        '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
        '.png': 'image/png', '.gif': 'image/gif', '.webp': 'image/webp'
    }
    return data, media_types.get(ext, 'image/jpeg')


# === Transcription ===

PROMPT = """You are transcribing an image from a research archive studying emergent properties of language models. Most images are screenshots of AI conversations, code, diagrams, or text.

Respond with a JSON object (no markdown fencing):
{
  "content_type": "conversation" | "text" | "code" | "diagram" | "meme" | "screenshot" | "art" | "other",
  "transcription": "exact text transcription, preserving formatting and speaker labels"
}

Rules:
- Transcribe ALL text exactly as it appears
- Preserve speaker labels (Human:, Assistant:, System:, etc.)
- Preserve line breaks, indentation, and formatting
- For non-text images (art, memes, diagrams), describe what's shown
- Be thorough — capture everything, including UI elements if they contain text"""


def call_api(client: anthropic.Anthropic, tweet_id: str, tweet_text: str,
             images: List[dict]) -> List[dict]:
    """Transcribe images one at a time. Pure function — no cache/DB side effects.
    images: list of {index, path}
    Returns list of {image_index, image_path, content_type, transcription}.
    Note: tweet_text is accepted for API compatibility but not used."""

    results = []
    for img in images:
        data, media_type = encode_image(img['path'])
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
            {"type": "text", "text": PROMPT},
        ]

        msg = client.messages.create(
            model=MODEL,
            max_tokens=8192,
            messages=[{"role": "user", "content": content}]
        )

        text = msg.content[0].text.strip()
        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()

        tr = json.loads(text)
        # Handle if model returns an array with one element
        if isinstance(tr, list):
            tr = tr[0] if tr else {'transcription': '', 'content_type': 'other'}

        results.append({
            'image_index': img['index'],
            'image_path': img['path'],
            'content_type': tr.get('content_type', 'other'),
            'transcription': tr.get('transcription', ''),
        })

    return results


# === Main processing ===

def get_tweets_with_media(conn, tweet_ids=None, limit=None) -> List[dict]:
    if tweet_ids:
        tweets = []
        for tid in tweet_ids:
            row = conn.execute("SELECT * FROM tweets WHERE id = ?", (tid,)).fetchone()
            if row:
                tweets.append(dict(row))
        return tweets

    query = """
        SELECT t.* FROM tweets t
        WHERE t.has_media = 1
        ORDER BY t.score DESC, t.favorite_count DESC
    """
    if limit:
        query += f" LIMIT {limit}"
    return [dict(r) for r in conn.execute(query).fetchall()]


def prepare_tweet(tweet: dict, cache: Dict[str, str]) -> Optional[dict]:
    """Parse media, resolve image paths, check cache. Returns None if no work needed."""
    media_json = tweet.get('media_json', '[]')
    media = json.loads(media_json) if isinstance(media_json, str) else (media_json or [])

    # media_json can be a dict (e.g. {"media_keys": [...]}) from v2 API tweets
    # where media wasn't resolved. Skip these.
    if not isinstance(media, list):
        return None

    images = []
    for idx, m in enumerate(media):
        mtype = m.get('type', '')
        if mtype == 'photo':
            path = find_image_path(tweet['id'], m.get('url', ''), idx)
            if path:
                images.append({'index': idx, 'path': path, 'cached': cache.get(path)})
        elif mtype == 'video':
            path = find_video_thumb_path(tweet['id'], idx)
            if path:
                images.append({'index': idx, 'path': path, 'cached': cache.get(path)})
        elif mtype == 'animated_gif':
            # Animated gif thumbnails are saved as regular images
            path = find_image_path(tweet['id'], m.get('url', ''), idx)
            if path:
                images.append({'index': idx, 'path': path, 'cached': cache.get(path)})

    if not images:
        return None

    all_cached = all(img['cached'] is not None for img in images)
    return {
        'id': tweet['id'],
        'text': tweet['text'],
        'favorite_count': tweet.get('favorite_count', 0),
        'images': images,
        'all_cached': all_cached,
    }


def count_progress(conn, cache) -> dict:
    total_media = conn.execute("SELECT COUNT(*) FROM tweets WHERE has_media = 1").fetchone()[0]
    total_transcribed = conn.execute("SELECT COUNT(DISTINCT tweet_id) FROM transcriptions").fetchone()[0]
    total_cached = len(cache)
    rows = conn.execute("SELECT media_json FROM tweets WHERE has_media = 1").fetchall()
    total_images = 0
    for r in rows:
        try:
            media = json.loads(r['media_json'])
            total_images += len([m for m in media if m.get('type') in ('photo', 'video', 'animated_gif')])
        except:
            pass
    return {
        'tweets_with_media': total_media,
        'tweets_transcribed': total_transcribed,
        'images_total': total_images,
        'images_cached': total_cached,
    }


def run(tweet_ids=None, limit=None, workers=WORKERS):
    conn, db_module = get_db()
    client = anthropic.Anthropic(api_key=load_api_key())
    cache = load_cache()

    tweets = get_tweets_with_media(conn, tweet_ids, limit)
    print(f"Tweets to process: {len(tweets)}")
    print(f"Cache: {len(cache)} images already transcribed")

    # Prepare all tweets: resolve paths, check cache
    prepared = []
    for t in tweets:
        p = prepare_tweet(t, cache)
        if p:
            prepared.append(p)

    # Split: tweets where all images cached (just need DB insert) vs need API
    cached_only = [p for p in prepared if p['all_cached']]
    needs_api = [p for p in prepared if not p['all_cached']]

    # Also check DB — skip tweets already fully in DB
    needs_db = []
    for p in cached_only:
        db_count = conn.execute(
            "SELECT COUNT(*) FROM transcriptions WHERE tweet_id = ?", (p['id'],)
        ).fetchone()[0]
        if db_count < len(p['images']):
            needs_db.append(p)

    needs_api_final = []
    for p in needs_api:
        db_count = conn.execute(
            "SELECT COUNT(*) FROM transcriptions WHERE tweet_id = ?", (p['id'],)
        ).fetchone()[0]
        all_in_db = db_count >= len(p['images'])
        all_in_cache = all(img['cached'] is not None for img in p['images'])
        if not (all_in_db and all_in_cache):
            needs_api_final.append(p)

    total_work = len(needs_db) + len(needs_api_final)
    print(f"Cached (DB write only): {len(needs_db)}")
    print(f"Need API calls: {len(needs_api_final)}")
    print(f"Already done: {len(prepared) - total_work}")
    print(f"Workers: {workers}")

    if total_work == 0:
        print("Nothing to do.")
        return

    # Phase 1: Write cached transcriptions to DB
    if needs_db:
        print(f"\nWriting {len(needs_db)} cached tweets to DB...")
        for p in needs_db:
            for img in p['images']:
                conn.execute("""
                    INSERT OR REPLACE INTO transcriptions (tweet_id, image_index, image_path, transcription)
                    VALUES (?, ?, ?, ?)
                """, (p['id'], img['index'], img['path'], img['cached']))
        conn.commit()
        print(f"  Done.")

    if not needs_api_final:
        print("No API calls needed.")
        _rebuild_fts(conn)
        return

    # Phase 2: Concurrent API calls
    print(f"\nProcessing {len(needs_api_final)} tweets with {workers} workers...")
    t_start = time.time()
    processed = 0
    errors = 0
    new_images = 0
    print_lock = threading.Lock()

    def worker(prep):
        """Worker: encode images + API call. Returns (prep, results) or (prep, Exception)."""
        try:
            imgs_for_api = [{'index': img['index'], 'path': img['path']} for img in prep['images']]
            results = call_api(client, prep['id'], prep['text'], imgs_for_api)
            return (prep, results)
        except Exception as e:
            return (prep, e)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(worker, p): p for p in needs_api_final}

        for future in as_completed(futures):
            prep, result = future.result()

            if isinstance(result, Exception):
                errors += 1
                with print_lock:
                    print(f"  ERROR {prep['id']}: {result}")

                # Rate limit: pause all workers briefly
                if isinstance(result, anthropic.RateLimitError):
                    with print_lock:
                        print(f"  RATE LIMITED — waiting 30s...")
                    time.sleep(30)
                continue

            # Write results to cache and DB (main thread via as_completed)
            for r in result:
                is_new = r['image_path'] not in cache
                if is_new:
                    cache[r['image_path']] = r['transcription']
                    new_images += 1

                conn.execute("""
                    INSERT OR REPLACE INTO transcriptions (tweet_id, image_index, image_path, transcription)
                    VALUES (?, ?, ?, ?)
                """, (prep['id'], r['image_index'], r['image_path'], r['transcription']))

            conn.commit()
            processed += 1

            # Progress
            total_done = processed + errors
            if total_done % 10 == 0 or total_done <= 5:
                elapsed = time.time() - t_start
                rate = processed / elapsed if elapsed > 0 else 0
                eta = (len(needs_api_final) - total_done) / rate / 60 if rate > 0 else 0
                with print_lock:
                    n_imgs = len(result)
                    print(f"  [{total_done}/{len(needs_api_final)}] "
                          f"{prep['id']} ({n_imgs} img) | "
                          f"{rate:.1f} tweets/s | ETA {eta:.0f}m | "
                          f"{new_images} new, {errors} err")

            # Periodic cache save
            if total_done % SAVE_EVERY == 0:
                save_cache(cache)
                with print_lock:
                    print(f"  [cache saved: {len(cache)} images]")

    # Final
    save_cache(cache)
    _rebuild_fts(conn)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Done in {elapsed/60:.1f} minutes.")
    print(f"  Processed: {processed} tweets")
    print(f"  New images: {new_images}")
    print(f"  Errors: {errors}")
    print(f"  Cache total: {len(cache)} images")
    print(f"  Rate: {processed/elapsed:.1f} tweets/s" if elapsed > 0 else "")


def _rebuild_fts(conn):
    try:
        conn.execute("INSERT INTO transcriptions_fts(transcriptions_fts) VALUES('rebuild')")
        conn.commit()
    except Exception:
        pass


def show_stats():
    conn, _ = get_db()
    cache = load_cache()
    p = count_progress(conn, cache)
    print(f"Tweets with media: {p['tweets_with_media']}")
    print(f"Tweets transcribed (DB): {p['tweets_transcribed']}")
    print(f"Images total: {p['images_total']}")
    print(f"Images cached: {p['images_cached']}")
    pct = (p['images_cached'] / p['images_total'] * 100) if p['images_total'] > 0 else 0
    print(f"Progress: {pct:.1f}%")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Transcribe images from archive")
    parser.add_argument('--ids', nargs='+', help='Specific tweet IDs')
    parser.add_argument('--limit', type=int, help='Max tweets to process')
    parser.add_argument('--workers', type=int, default=WORKERS, help=f'Concurrent workers (default: {WORKERS})')
    parser.add_argument('--stats', action='store_true', help='Show progress stats')
    args = parser.parse_args()

    if args.stats:
        show_stats()
        return

    run(tweet_ids=args.ids, limit=args.limit, workers=args.workers)


if __name__ == '__main__':
    main()
