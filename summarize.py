#!/usr/bin/env python3
"""
Generate summaries for 500+ compound_length tweets using Opus 4.5 Batch API.

Summaries normalize the embedding space — raw tweets are noisy (slang, fragments,
screenshots), but summaries describe what the tweet is about in clean language.
This improves semantic search for descriptive queries.

Uses the Anthropic Message Batches API for 50% cost reduction.
Results stored in `summaries` table, then embedded as a 'summary' component.

Usage:
    python3 summarize.py                # submit batch for all eligible tweets
    python3 summarize.py --limit 100    # limit batch size
    python3 summarize.py --stats        # show progress
    python3 summarize.py --poll         # check/import pending batch results
"""

import json
import re
import sys
import time
from pathlib import Path
import anthropic

# === Config ===
import config

ARCHIVE_DIR = Path(__file__).parent
DB_PATH = config.db_path
API_KEY_FILE = Path(os.environ.get("API_KEY_FILE", "API_KEYS.txt"))
BATCH_STATE_FILE = ARCHIVE_DIR / "summarize_batch.json"

MODEL = "claude-opus-4-5-20251101"
MIN_COMPOUND_LENGTH = 500
MAX_TOKENS = 1024

SYSTEM_PROMPT = f"""{config.build_summary_intro()}

These summaries become embeddings for semantic search. People search this archive with descriptive language — but the tweets themselves are often raw: screenshots, fragments, art. Your summary bridges that gap, making each tweet findable by what it's about.

Describe the content in clear, searchable language. A few sentences is plenty.

Be specific — use the actual names of models, techniques, and phenomena rather than generalizing. Specificity is what makes search work.

When a tweet includes transcribed screenshots of conversations, describe what the conversation reveals, not just that a conversation happened.

Respond with a summary."""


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
    return db_module.get_db(), db_module


def init_table(conn):
    """Create summaries table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS summaries (
            tweet_id TEXT PRIMARY KEY REFERENCES tweets(id),
            summary TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()


def get_tweets_to_summarize(conn, limit=None):
    """Get 500+ compound_length tweets without summaries."""
    query = """
        SELECT t.id, t.text, t.quotes_tweet_id, t.compound_length
        FROM tweets t
        LEFT JOIN summaries s ON s.tweet_id = t.id
        WHERE s.tweet_id IS NULL
        AND t.embeddable = 1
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
        # Get transcriptions
        trans = conn.execute(
            "SELECT transcription FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
            (t['id'],)
        ).fetchall()
        t['transcriptions'] = [tr['transcription'] for tr in trans if tr['transcription']]

        # Get quoted tweet text
        if t['quotes_tweet_id']:
            qt = conn.execute(
                "SELECT text FROM tweets WHERE id = ?",
                (t['quotes_tweet_id'],)
            ).fetchone()
            t['quoted_text'] = qt['text'] if qt else None

            # Quoted tweet transcriptions
            qt_trans = conn.execute(
                "SELECT transcription FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
                (t['quotes_tweet_id'],)
            ).fetchall()
            t['quoted_transcriptions'] = [tr['transcription'] for tr in qt_trans if tr['transcription']]
        else:
            t['quoted_text'] = None
            t['quoted_transcriptions'] = []

        tweets.append(t)

    return tweets


def format_tweet_for_summary(tweet: dict) -> str:
    """Format tweet content for the summarization prompt."""
    parts = [tweet['text']]

    if tweet.get('transcriptions'):
        for i, tr in enumerate(tweet['transcriptions']):
            parts.append(f"\n[Image {i} transcription]:\n{tr}")

    if tweet.get('quoted_text'):
        parts.append(f"\n[Quoted tweet]:\n{tweet['quoted_text']}")

    if tweet.get('quoted_transcriptions'):
        for i, tr in enumerate(tweet['quoted_transcriptions']):
            parts.append(f"\n[Quoted image {i} transcription]:\n{tr}")

    return '\n'.join(parts)


def submit_batch(limit=None):
    """Build and submit a batch of summarization requests."""
    conn, _ = get_db()
    init_table(conn)
    client = anthropic.Anthropic(api_key=load_api_key())

    # Check for pending batch
    if BATCH_STATE_FILE.exists():
        state = json.loads(BATCH_STATE_FILE.read_text())
        print(f"Pending batch exists: {state['batch_id']}")
        print(f"Use --poll to check status and import results.")
        return

    tweets = get_tweets_to_summarize(conn, limit=limit)
    print(f"Tweets to summarize: {len(tweets)}")
    print(f"Model: {MODEL} (Batch API, 50% discount)")

    if not tweets:
        print("Nothing to summarize.")
        return

    # Build batch requests
    requests = []
    for tweet in tweets:
        content = format_tweet_for_summary(tweet)
        requests.append(
            anthropic.types.messages.batch_create_params.Request(
                custom_id=tweet['id'],
                params=anthropic.types.message_create_params.MessageCreateParamsNonStreaming(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": content}],
                ),
            )
        )

    # Submit in chunks of 100k (API limit), though we'll likely never hit it
    print(f"Submitting batch of {len(requests)} requests...")
    batch = client.messages.batches.create(requests=requests)

    # Save state
    state = {
        "batch_id": batch.id,
        "tweet_count": len(requests),
        "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": MODEL,
    }
    BATCH_STATE_FILE.write_text(json.dumps(state, indent=2))

    print(f"Batch submitted: {batch.id}")
    print(f"Status: {batch.processing_status}")
    print(f"Requests: {len(requests)}")
    print(f"\nBatch processing is async — use --poll to check status.")


def poll_and_import():
    """Check batch status. If done, import results to DB."""
    if not BATCH_STATE_FILE.exists():
        print("No pending batch. Run without --poll to submit one.")
        return

    state = json.loads(BATCH_STATE_FILE.read_text())
    batch_id = state['batch_id']

    client = anthropic.Anthropic(api_key=load_api_key())
    batch = client.messages.batches.retrieve(batch_id)

    print(f"Batch: {batch_id}")
    print(f"Status: {batch.processing_status}")
    print(f"Requests: {json.dumps({k: v for k, v in batch.request_counts.__dict__.items() if v}, indent=2)}")

    if batch.processing_status != "ended":
        print(f"\nStill processing. Run --poll again later.")
        return

    # Import results
    conn, _ = get_db()
    init_table(conn)

    success = 0
    errors = 0
    expired = 0

    print(f"\nImporting results...")
    for result in client.messages.batches.results(batch_id):
        tweet_id = result.custom_id

        if result.result.type == "succeeded":
            msg = result.result.message
            if msg.content and msg.content[0].text.strip():
                summary = msg.content[0].text.strip()
                conn.execute(
                    "INSERT OR REPLACE INTO summaries (tweet_id, summary, model) VALUES (?, ?, ?)",
                    (tweet_id, summary, MODEL))
                success += 1
            else:
                errors += 1
        elif result.result.type == "errored":
            errors += 1
        elif result.result.type == "expired":
            expired += 1

    conn.commit()

    print(f"\nImported: {success} summaries")
    if errors:
        print(f"Errors: {errors}")
    if expired:
        print(f"Expired: {expired}")

    # Clean up state file
    BATCH_STATE_FILE.unlink()
    print(f"Batch state cleaned up.")


def show_stats():
    """Show summarization progress."""
    conn, _ = get_db()
    init_table(conn)

    total_eligible = conn.execute("""
        SELECT COUNT(*) FROM tweets
        WHERE embeddable = 1
        AND COALESCE(is_external, 0) = 0
        AND COALESCE(compound_length, 0) >= ?
    """, (MIN_COMPOUND_LENGTH,)).fetchone()[0]

    done = conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]
    remaining = total_eligible - done

    print(f"Eligible tweets (cl >= {MIN_COMPOUND_LENGTH}): {total_eligible}")
    print(f"Summarized: {done}")
    print(f"Remaining: {remaining}")

    if done > 0:
        avg_len = conn.execute("SELECT AVG(LENGTH(summary)) FROM summaries").fetchone()[0]
        print(f"Avg summary length: {avg_len:.0f} chars")

        by_model = conn.execute("""
            SELECT model, COUNT(*) as cnt FROM summaries GROUP BY model
        """).fetchall()
        if len(by_model) > 1:
            print("By model:")
            for r in by_model:
                print(f"  {r['model']}: {r['cnt']}")

    if BATCH_STATE_FILE.exists():
        state = json.loads(BATCH_STATE_FILE.read_text())
        print(f"\nPending batch: {state['batch_id']} ({state['tweet_count']} tweets, submitted {state['submitted_at']})")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Summarize tweets for embedding (Batch API)")
    parser.add_argument('--limit', type=int, help='Max tweets to summarize')
    parser.add_argument('--stats', action='store_true', help='Show progress')
    parser.add_argument('--poll', action='store_true', help='Check batch status and import results')

    args = parser.parse_args()

    if args.stats:
        show_stats()
    elif args.poll:
        poll_and_import()
    else:
        submit_batch(limit=args.limit)


if __name__ == '__main__':
    main()
