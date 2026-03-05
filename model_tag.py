#!/usr/bin/env python3
"""
Model name tagging for tweet archive.

A focused pass that identifies which AI models are mentioned in each tweet.
Uses Haiku 4.5 with a curated model vocabulary. Results go in tweet_models
table (separate from concept tags in tweet_concepts).

Usage:
    python3 model_tag.py run                  # tag all eligible tweets
    python3 model_tag.py run --limit 50       # tag 50 tweets
    python3 model_tag.py stats                # show model tag stats
"""

import json
import os
import re
import sys
import time
import threading
from pathlib import Path
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import anthropic

# === Config ===
import config

ARCHIVE_DIR = Path(__file__).parent
DB_PATH = config.db_path
API_KEY_FILE = Path(os.environ.get("API_KEY_FILE", "API_KEYS.txt"))
PROMPT_FILE = ARCHIVE_DIR / "model_tag_prompt.md"

MODEL = 'claude-haiku-4-5-20251001'
WORKERS = 10
REFRESH_EVERY = 100  # haiku is cheaper, larger batches fine
MIN_COMPOUND_LENGTH = 500


def load_api_key() -> str:
    text = API_KEY_FILE.read_text()
    for line in text.split('\n'):
        if 'anthropic' in line.lower() and 'sk-ant-' in line:
            match = re.search(r'(sk-ant-[A-Za-z0-9_-]+)', line)
            if match:
                return match.group(1)
    raise ValueError("Could not find Anthropic API key")


def get_db():
    import db as db_module
    conn = db_module.get_db()
    return conn, db_module


def init_model_tables(conn):
    """Create tweet_models and concept_alts tables if they don't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tweet_models (
            tweet_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            UNIQUE(tweet_id, model_name)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_tweet_models_tweet ON tweet_models(tweet_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_tweet_models_model ON tweet_models(model_name)
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS concept_alts (
            alt_name TEXT PRIMARY KEY,
            canonical_name TEXT NOT NULL
        )
    """)
    conn.commit()


def load_prompt() -> str:
    """Load the system prompt from the reviewed prompt file."""
    text = PROMPT_FILE.read_text()
    # Extract content between ``` markers
    match = re.search(r'```\n(.*?)```', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    raise ValueError(f"Could not find prompt in {PROMPT_FILE}")


def build_system_prompt() -> list:
    """Build system prompt blocks with cache_control."""
    prompt_text = load_prompt()
    return [
        {
            "type": "text",
            "text": prompt_text,
            "cache_control": {"type": "ephemeral"}
        }
    ]


def format_tweet(tweet: dict) -> str:
    """Format a tweet + transcriptions for model identification."""
    parts = [f"Tweet ID: {tweet['id']}"]
    parts.append(f"Date: {tweet.get('timestamp', '')[:10]}")
    parts.append(f"\n{tweet['text']}")

    transcriptions = tweet.get('transcriptions', [])
    if transcriptions:
        for tr in transcriptions:
            parts.append(f"\n[Image {tr.get('image_index', 0)} transcription]:")
            parts.append(tr.get('transcription', ''))

    return '\n'.join(parts)


def tag_one(client, tweet: dict, system_blocks: list) -> Tuple[str, List[str]]:
    """Identify models in a single tweet. Returns (tweet_id, model_names)."""
    user_text = format_tweet(tweet)

    for attempt in range(2):
        msg = client.messages.create(
            model=MODEL,
            max_tokens=256,
            system=system_blocks,
            messages=[{"role": "user", "content": user_text}]
        )

        if not msg.content:
            if attempt == 0:
                continue
            return tweet['id'], []

        text = msg.content[0].text.strip()
        if not text:
            if attempt == 0:
                continue
            return tweet['id'], []

        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()

        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            if attempt == 0:
                continue
            return tweet['id'], []

        models = result.get('models', [])
        return tweet['id'], [m for m in models if m]

    return tweet['id'], []


def get_untagged_tweets(conn, limit=None) -> List[dict]:
    """Get tweets eligible for model tagging that haven't been tagged yet."""
    query = """
        SELECT t.* FROM tweets t
        LEFT JOIN tweet_models tm ON tm.tweet_id = t.id
        WHERE tm.tweet_id IS NULL
        AND COALESCE(t.is_external, 0) = 0
        AND COALESCE(t.compound_length, 0) >= ?
        ORDER BY t.compound_length DESC
    """
    if limit:
        query += f" LIMIT {limit}"

    rows = conn.execute(query, (MIN_COMPOUND_LENGTH,)).fetchall()
    tweets = []
    for r in rows:
        t = dict(r)
        trans = conn.execute(
            "SELECT * FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
            (t['id'],)
        ).fetchall()
        t['transcriptions'] = [dict(tr) for tr in trans]
        tweets.append(t)
    return tweets


def run(limit=None):
    conn, db_module = get_db()
    init_model_tables(conn)
    client = anthropic.Anthropic(api_key=load_api_key())

    tweets = get_untagged_tweets(conn, limit=limit)
    print(f"Tweets to model-tag: {len(tweets)}")
    print(f"Model: {MODEL}")
    print(f"Workers: {WORKERS}")
    print(f"Min compound_length: {MIN_COMPOUND_LENGTH}")

    if not tweets:
        print("Nothing to tag.")
        return

    t_start = time.time()
    total_tags = 0
    empty = 0
    errors = 0
    processed = 0
    print_lock = threading.Lock()
    system_blocks = build_system_prompt()

    for round_start in range(0, len(tweets), REFRESH_EVERY):
        round_tweets = tweets[round_start:round_start + REFRESH_EVERY]
        round_num = round_start // REFRESH_EVERY + 1
        print(f"\n--- Round {round_num} ({len(round_tweets)} tweets) ---")

        def process_one(tweet):
            return tag_one(client, tweet, system_blocks)

        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = {executor.submit(process_one, t): t for t in round_tweets}

            for future in as_completed(futures):
                tweet = futures[future]
                try:
                    tweet_id, models = future.result()

                    if not models:
                        # No models identified — record empty so we don't re-process
                        conn.execute(
                            "INSERT OR IGNORE INTO tweet_models (tweet_id, model_name) VALUES (?, ?)",
                            (tweet_id, '_none'))
                        conn.commit()
                        empty += 1
                        processed += 1
                        continue

                    for m in models:
                        conn.execute(
                            "INSERT OR IGNORE INTO tweet_models (tweet_id, model_name) VALUES (?, ?)",
                            (tweet_id, m))
                    total_tags += len(models)
                    conn.commit()
                    processed += 1

                except anthropic.RateLimitError:
                    errors += 1
                    with print_lock:
                        print(f"  RATE LIMITED — waiting 30s")
                    time.sleep(30)
                except Exception as e:
                    errors += 1
                    # Record as processed to avoid infinite retry
                    conn.execute(
                        "INSERT OR IGNORE INTO tweet_models (tweet_id, model_name) VALUES (?, ?)",
                        (tweet['id'], '_error'))
                    conn.commit()
                    with print_lock:
                        print(f"  ERR {tweet['id']}: {e}")

                total_done = processed + errors
                if total_done % 20 == 0 or total_done <= 3:
                    elapsed = time.time() - t_start
                    rate = total_done / elapsed if elapsed > 0 else 0
                    eta = (len(tweets) - total_done) / rate / 60 if rate > 0 else 0
                    with print_lock:
                        print(f"  [{total_done}/{len(tweets)}] "
                              f"{total_tags} tags, {empty} empty, "
                              f"{errors} err | {rate:.1f} tw/s | ETA {eta:.0f}m")

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Done in {elapsed/60:.1f} minutes.")
    print(f"  Model tags applied: {total_tags}")
    print(f"  Tweets with no model: {empty}")
    print(f"  Errors: {errors}")


def show_stats():
    conn, _ = get_db()
    init_model_tables(conn)

    total_tagged = conn.execute(
        "SELECT COUNT(DISTINCT tweet_id) FROM tweet_models WHERE model_name != '_none' AND model_name != '_error'"
    ).fetchone()[0]
    total_empty = conn.execute(
        "SELECT COUNT(DISTINCT tweet_id) FROM tweet_models WHERE model_name = '_none'"
    ).fetchone()[0]
    total_errors = conn.execute(
        "SELECT COUNT(DISTINCT tweet_id) FROM tweet_models WHERE model_name = '_error'"
    ).fetchone()[0]

    print(f"Tweets with model tags: {total_tagged}")
    print(f"Tweets with no model identified: {total_empty}")
    print(f"Errors: {total_errors}")

    print(f"\nModel mention counts:")
    rows = conn.execute("""
        SELECT model_name, COUNT(*) as cnt
        FROM tweet_models
        WHERE model_name NOT IN ('_none', '_error')
        GROUP BY model_name
        ORDER BY cnt DESC
    """).fetchall()
    for r in rows:
        print(f"  {r['model_name']}: {r['cnt']}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Model name tagging for tweet archive")
    sub = parser.add_subparsers(dest='cmd')

    p = sub.add_parser('run', help='Tag tweets with model mentions')
    p.add_argument('--limit', type=int, help='Max tweets to tag')

    sub.add_parser('stats', help='Show model tagging stats')

    args = parser.parse_args()

    if args.cmd == 'run':
        run(limit=args.limit)
    elif args.cmd == 'stats':
        show_stats()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
