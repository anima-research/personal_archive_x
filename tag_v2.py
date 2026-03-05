#!/usr/bin/env python3
"""
Concept tagging v2 — coverage pass.

Re-tags 500+ compound_length tweets with a refined concept vocabulary
(model names excluded — those are handled by model_tag.py).
Existing concepts only, no new concepts.

Results go in tweet_concepts_v2 for comparison with v1.

TODO: Convert to Anthropic Batch API for 50% cost savings.
  This is the easiest tagger to batch — single static prompt, existing concepts
  only, no mid-run vocabulary changes. The system prompt refreshes every 50
  tweets but only for the progress counter, which is cosmetic. Could submit the
  entire run as one batch. See summarize.py for the batch pattern.

Usage:
    python3 tag_v2.py run --limit 100    # tag first 100 tweets
    python3 tag_v2.py stats              # compare v1 vs v2
"""

import json
import re
import sys
import time
import threading
from pathlib import Path
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import anthropic

# === Config ===
import config

ARCHIVE_DIR = Path(__file__).parent
DB_PATH = config.db_path
API_KEY_FILE = Path(os.environ.get("API_KEY_FILE", "API_KEYS.txt"))

MODEL = 'claude-opus-4-5-20251101'
WORKERS = 10
REFRESH_EVERY = 50
MIN_COMPOUND_LENGTH = 1000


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


def init_v2_table(conn):
    """Create tweet_concepts_v2 table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tweet_concepts_v2 (
            tweet_id TEXT NOT NULL,
            concept_id INTEGER NOT NULL,
            UNIQUE(tweet_id, concept_id)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_tc_v2_tweet ON tweet_concepts_v2(tweet_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_tc_v2_concept ON tweet_concepts_v2(concept_id)
    """)
    conn.commit()


def get_concept_list_without_models(conn) -> str:
    """Get concept list excluding model names (those are in tweet_models)."""
    # Get model names to exclude
    model_names = conn.execute("""
        SELECT DISTINCT model_name FROM tweet_models
        WHERE model_name NOT IN ('_none', '_error')
    """).fetchall()
    model_set = {r['model_name'] for r in model_names}

    # Also exclude known model-adjacent concepts from seed list
    extra_excludes = {
        'anthropic', 'openai', 'truth-terminal', 'infinite-backrooms',
        'loom', 'websim',  # products, not concepts
    }

    # Get all concepts with counts
    concepts = conn.execute("""
        SELECT c.name, COUNT(tc.tweet_id) as cnt
        FROM concepts c
        LEFT JOIN tweet_concepts tc ON tc.concept_id = c.id
        GROUP BY c.id
        ORDER BY c.name
    """).fetchall()

    lines = []
    excluded = []
    for c in concepts:
        name = c['name']
        if name in model_set:
            excluded.append(name)
            continue
        lines.append(f"- {name} ({c['cnt']})")

    print(f"Concept list: {len(lines)} concepts ({len(excluded)} model names excluded)")
    return '\n'.join(lines)


def build_system_prompt(concept_list: str, tagged_count: int, total_tweets: int) -> list:
    """Build v2 system prompt."""
    n_concepts = concept_list.count('\n- ') + (1 if concept_list.startswith('- ') else 0)

    prompt_text = f"""You're helping build a knowledge base for the archive of @{config.account.username} ({config.account.display_name}), {config.prompts.account_context}. The archive is {total_tweets:,} tweets: {config.prompts.archive_description}.

The concept ontology makes this archive searchable and reveals the structure of {config.account.display_name}'s thought — which ideas cluster together, how themes evolved over years.

For each tweet, you'll see the text and any image transcriptions (OCR from screenshots). Your work is interpretive: reading the material and identifying which concepts from the existing vocabulary apply.

- Tag with every existing concept that's clearly present — no fixed limit.
- Tag with concepts from the list below. This is a coverage pass — the vocabulary was built in earlier runs, and now we're making sure it's applied consistently. If you see something the vocabulary doesn't cover, that's fine, just tag what fits.
- Some tweets are casual — a short reply, a bare link. It's fine to return an empty concepts array.
- Model names (opus-3, gpt-4o, sydney, etc.) are handled separately — don't tag with those.

Respond with a JSON object (no markdown fencing):
{{
  "concepts": ["existing-concept", "another-concept"]
}}

Progress: {tagged_count:,} of {total_tweets:,} tweets in this pass. {n_concepts} concepts in vocabulary.

EXISTING CONCEPTS:
{concept_list}"""

    return [
        {
            "type": "text",
            "text": prompt_text,
            "cache_control": {"type": "ephemeral"}
        }
    ]


def format_tweet(tweet: dict) -> str:
    """Format a tweet + transcriptions for tagging."""
    parts = [f"Tag this tweet (ID: {tweet['id']}):"]
    parts.append(f"Date: {tweet.get('timestamp', '')[:10]}")
    parts.append(f"Favorites: {tweet.get('favorite_count', 0)}")

    if tweet.get('is_note'):
        parts.append("(Note-tweet / long-form)")

    parts.append(f"\n{tweet['text']}")

    transcriptions = tweet.get('transcriptions', [])
    if transcriptions:
        for tr in transcriptions:
            parts.append(f"\n[Image {tr.get('image_index', 0)} transcription]:")
            parts.append(tr.get('transcription', ''))

    return '\n'.join(parts)


def tag_one(client, tweet: dict, system_blocks: list) -> Tuple[str, List[str]]:
    """Tag a single tweet. Returns (tweet_id, concept_names)."""
    user_text = format_tweet(tweet)

    for attempt in range(2):
        msg = client.messages.create(
            model=MODEL,
            max_tokens=512,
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

        concepts = result.get('concepts', [])
        return tweet['id'], [c for c in concepts if c]

    return tweet['id'], []


def get_tweets_for_v2(conn, limit=None) -> List[dict]:
    """Get 500+ compound_length tweets not yet v2-tagged, ordered by compound_length DESC."""
    query = """
        SELECT t.* FROM tweets t
        LEFT JOIN tweet_concepts_v2 tv2 ON tv2.tweet_id = t.id
        WHERE tv2.tweet_id IS NULL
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
    init_v2_table(conn)
    client = anthropic.Anthropic(api_key=load_api_key())

    concept_list = get_concept_list_without_models(conn)
    tweets = get_tweets_for_v2(conn, limit=limit)

    total_eligible = conn.execute("""
        SELECT COUNT(*) FROM tweets
        WHERE COALESCE(is_external, 0) = 0
        AND COALESCE(compound_length, 0) >= ?
    """, (MIN_COMPOUND_LENGTH,)).fetchone()[0]

    print(f"Tweets to tag (v2): {len(tweets)}")
    print(f"Model: {MODEL}")
    print(f"Workers: {WORKERS}")
    print()

    if not tweets:
        print("Nothing to tag.")
        return

    # Build concept name -> id lookup
    concept_rows = conn.execute("SELECT id, name FROM concepts").fetchall()
    concept_lookup = {r['name']: r['id'] for r in concept_rows}

    t_start = time.time()
    total_tags = 0
    empty = 0
    errors = 0
    unknown_concepts = {}
    processed = 0
    print_lock = threading.Lock()

    already_done = conn.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts_v2").fetchone()[0]

    for round_start in range(0, len(tweets), REFRESH_EVERY):
        round_tweets = tweets[round_start:round_start + REFRESH_EVERY]
        round_num = round_start // REFRESH_EVERY + 1
        print(f"\n--- Round {round_num} ({len(round_tweets)} tweets) ---")

        system_blocks = build_system_prompt(concept_list, already_done + processed, total_eligible)

        def process_one(tweet):
            return tag_one(client, tweet, system_blocks)

        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = {executor.submit(process_one, t): t for t in round_tweets}

            for future in as_completed(futures):
                tweet = futures[future]
                try:
                    tweet_id, concepts = future.result()

                    if not concepts:
                        # Record as processed with a sentinel
                        conn.execute(
                            "INSERT OR IGNORE INTO tweet_concepts_v2 (tweet_id, concept_id) VALUES (?, ?)",
                            (tweet_id, -1))
                        conn.commit()
                        empty += 1
                        processed += 1
                        continue

                    for c in concepts:
                        cid = concept_lookup.get(c)
                        if cid is None:
                            unknown_concepts[c] = unknown_concepts.get(c, 0) + 1
                            continue
                        conn.execute(
                            "INSERT OR IGNORE INTO tweet_concepts_v2 (tweet_id, concept_id) VALUES (?, ?)",
                            (tweet_id, cid))
                    total_tags += len([c for c in concepts if c in concept_lookup])
                    conn.commit()
                    processed += 1

                except anthropic.RateLimitError:
                    errors += 1
                    with print_lock:
                        print(f"  RATE LIMITED — waiting 30s")
                    time.sleep(30)
                except Exception as e:
                    errors += 1
                    conn.execute(
                        "INSERT OR IGNORE INTO tweet_concepts_v2 (tweet_id, concept_id) VALUES (?, ?)",
                        (tweet['id'], -2))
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
    print(f"  Tags applied: {total_tags}")
    print(f"  Tweets with no concepts: {empty}")
    print(f"  Errors: {errors}")
    if unknown_concepts:
        print(f"\n  Unknown concepts returned by model ({len(unknown_concepts)}):")
        for name, cnt in sorted(unknown_concepts.items(), key=lambda x: -x[1])[:20]:
            print(f"    {name}: {cnt}")


def show_stats():
    conn, _ = get_db()
    init_v2_table(conn)

    # V1 stats for 500+ tweets
    v1_tagged = conn.execute("""
        SELECT COUNT(DISTINCT tc.tweet_id) FROM tweet_concepts tc
        JOIN tweets t ON t.id = tc.tweet_id
        WHERE COALESCE(t.compound_length, 0) >= 500
    """).fetchone()[0]
    v1_tags = conn.execute("""
        SELECT COUNT(*) FROM tweet_concepts tc
        JOIN tweets t ON t.id = tc.tweet_id
        WHERE COALESCE(t.compound_length, 0) >= 500
    """).fetchone()[0]

    # V2 stats
    v2_tagged = conn.execute("""
        SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts_v2
        WHERE concept_id > 0
    """).fetchone()[0]
    v2_empty = conn.execute("""
        SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts_v2
        WHERE concept_id = -1
    """).fetchone()[0]
    v2_tags = conn.execute("""
        SELECT COUNT(*) FROM tweet_concepts_v2
        WHERE concept_id > 0
    """).fetchone()[0]

    print(f"V1 (500+ tweets): {v1_tagged} tagged, {v1_tags} total tags")
    print(f"   avg tags/tweet: {v1_tags/v1_tagged:.1f}" if v1_tagged else "")
    print(f"V2 (500+ tweets): {v2_tagged} tagged, {v2_empty} empty, {v2_tags} total tags")
    print(f"   avg tags/tweet: {v2_tags/v2_tagged:.1f}" if v2_tagged else "")

    # Compare: tweets in both v1 and v2
    both = conn.execute("""
        SELECT COUNT(DISTINCT v2.tweet_id)
        FROM tweet_concepts_v2 v2
        JOIN tweet_concepts v1 ON v1.tweet_id = v2.tweet_id
        WHERE v2.concept_id > 0
    """).fetchone()[0]
    print(f"\nTweets with both v1 and v2 tags: {both}")

    if both > 0:
        # Avg v1 tags for shared tweets
        avg_v1 = conn.execute("""
            SELECT AVG(cnt) FROM (
                SELECT COUNT(*) as cnt FROM tweet_concepts tc
                WHERE tc.tweet_id IN (
                    SELECT DISTINCT tweet_id FROM tweet_concepts_v2 WHERE concept_id > 0
                )
                GROUP BY tc.tweet_id
            )
        """).fetchone()[0]
        avg_v2 = conn.execute("""
            SELECT AVG(cnt) FROM (
                SELECT COUNT(*) as cnt FROM tweet_concepts_v2
                WHERE concept_id > 0
                GROUP BY tweet_id
            )
        """).fetchone()[0]
        print(f"  Avg v1 tags/tweet: {avg_v1:.1f}")
        print(f"  Avg v2 tags/tweet: {avg_v2:.1f}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Concept tagging v2 — coverage pass")
    sub = parser.add_subparsers(dest='cmd')

    p = sub.add_parser('run', help='Tag tweets (v2)')
    p.add_argument('--limit', type=int, help='Max tweets to tag')

    sub.add_parser('stats', help='Compare v1 vs v2 stats')

    args = parser.parse_args()

    if args.cmd == 'run':
        run(limit=args.limit)
    elif args.cmd == 'stats':
        show_stats()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
