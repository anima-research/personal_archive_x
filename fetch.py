#!/usr/bin/env python3
"""
Fetch tweets from X API v2 and insert into the archive database.

Usage:
    python3 fetch.py                    # Incremental: fetch new tweets since latest in DB
    python3 fetch.py --full             # Full backfill: paginate entire history
    python3 fetch.py --since <tweet_id> # Fetch tweets newer than given ID
    python3 fetch.py --dry-run          # Show what would be fetched without writing
    python3 fetch.py --process          # After fetching, run transcribe → tag → embed → export
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

# === Config ===
import config

USER_ID = config.account.user_id
USERNAME = config.account.username
BASE_URL = "https://api.x.com/2"

DB_PATH = config.db_path
IMAGES_DIR = Path(__file__).parent / "images"
VIDEOS_DIR = Path(__file__).parent / "videos"
API_KEYS_PATH = Path(__file__).parent.parent / "sensitive_data" / "API_KEYS.txt"

TWEET_FIELDS = "created_at,public_metrics,referenced_tweets,attachments,note_tweet,entities,conversation_id,author_id"
EXPANSIONS = "attachments.media_keys,referenced_tweets.id,author_id"
MEDIA_FIELDS = "url,preview_image_url,type,variants"
USER_FIELDS = "username"


def load_bearer_token() -> str:
    """Read X bearer token from API_KEYS.txt."""
    if not API_KEYS_PATH.exists():
        print(f"ERROR: {API_KEYS_PATH} not found")
        sys.exit(1)
    with open(API_KEYS_PATH) as f:
        for line in f:
            if "bearer token" in line.lower() or "X bearer" in line:
                # Format: "X bearer token: TOKEN"
                return line.split(":", 1)[1].strip()
    print("ERROR: No X bearer token found in API_KEYS.txt")
    sys.exit(1)


BEARER_TOKEN = None  # Loaded lazily


def get_token() -> str:
    global BEARER_TOKEN
    if BEARER_TOKEN is None:
        BEARER_TOKEN = load_bearer_token()
    return BEARER_TOKEN


def api_get(endpoint: str, params: dict = None, _retries: int = 0) -> dict:
    """Make authenticated GET request to X API v2."""
    MAX_RETRIES = 5
    url = f"{BASE_URL}/{endpoint}"
    if params:
        query = "&".join(f"{k}={urllib.parse.quote(str(v))}" for k, v in params.items() if v is not None)
        url = f"{url}?{query}"

    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {get_token()}",
        "User-Agent": f"{config.archive.short_name}/1.0",
    })

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        if e.code == 429:
            if _retries >= MAX_RETRIES:
                print(f"  Rate limited {MAX_RETRIES} times, giving up.")
                raise
            # Rate limited — wait and retry
            reset = e.headers.get("x-rate-limit-reset")
            if reset:
                wait = int(reset) - int(time.time()) + 1
                print(f"  Rate limited. Waiting {wait}s... (retry {_retries + 1}/{MAX_RETRIES})")
                time.sleep(max(wait, 1))
            else:
                print(f"  Rate limited. Waiting 60s... (retry {_retries + 1}/{MAX_RETRIES})")
                time.sleep(60)
            return api_get(endpoint, params, _retries=_retries + 1)
        print(f"API error {e.code}: {body[:500]}")
        raise
    except urllib.error.URLError as e:
        print(f"Network error: {e}")
        raise


import urllib.parse


# === Fetch Timeline ===

def fetch_timeline(since_id: str = None, until_id: str = None, max_pages: int = 500) -> list:
    """
    Fetch account timeline via X API v2.
    Returns list of (tweet_data, includes) tuples per page.
    """
    pages = []
    pagination_token = None
    page = 0

    while page < max_pages:
        params = {
            "max_results": 100,
            "tweet.fields": TWEET_FIELDS,
            "expansions": EXPANSIONS,
            "media.fields": MEDIA_FIELDS,
            "user.fields": USER_FIELDS,
            "exclude": "retweets",
        }
        if since_id:
            params["since_id"] = since_id
        if until_id:
            params["until_id"] = until_id
        if pagination_token:
            params["pagination_token"] = pagination_token

        resp = api_get(f"users/{USER_ID}/tweets", params)

        data = resp.get("data", [])
        includes = resp.get("includes", {})
        meta = resp.get("meta", {})

        if not data:
            break

        pages.append((data, includes))
        page += 1
        total = sum(len(p[0]) for p in pages)
        print(f"  Page {page}: {len(data)} tweets (total: {total})")

        pagination_token = meta.get("next_token")
        if not pagination_token:
            break

        # Small delay to be polite
        time.sleep(0.2)

    return pages


def fetch_tweets_by_ids(tweet_ids: list) -> list:
    """Fetch specific tweets by ID (for quoted tweets by other users)."""
    results = []
    # API allows up to 100 IDs per request
    for i in range(0, len(tweet_ids), 100):
        batch = tweet_ids[i:i+100]
        params = {
            "ids": ",".join(batch),
            "tweet.fields": TWEET_FIELDS,
            "expansions": EXPANSIONS,
            "media.fields": MEDIA_FIELDS,
            "user.fields": USER_FIELDS,
        }
        resp = api_get("tweets", params)
        data = resp.get("data", [])
        includes = resp.get("includes", {})
        results.append((data, includes))
        if len(tweet_ids) > 100:
            time.sleep(0.2)
    return results


# === Media Download ===

def download_file(url: str, dest: Path) -> bool:
    """Download a file from URL to dest. Returns True on success."""
    if dest.exists():
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
        return True
    except Exception as e:
        print(f"    Download failed: {dest.name} - {e}")
        return False


def download_media_for_tweet(tweet_id: str, media_items: list) -> list:
    """
    Download images and videos for a tweet.
    Returns list of media dicts with local paths added.
    """
    result = []
    for idx, m in enumerate(media_items):
        media_type = m.get("type", "photo")

        if media_type == "photo":
            url = m.get("url", "")
            if not url:
                continue
            ext = url.rsplit(".", 1)[-1].split("?")[0]
            if ext not in ("jpg", "jpeg", "png", "gif", "webp"):
                ext = "jpg"
            dest = IMAGES_DIR / f"{tweet_id}_{idx}.{ext}"
            download_file(url, dest)
            result.append({**m, "local_path": str(dest)})

        elif media_type == "video" or media_type == "animated_gif":
            # Download thumbnail
            thumb_url = m.get("preview_image_url", "")
            if thumb_url:
                thumb_dest = IMAGES_DIR / f"{tweet_id}_{idx}_thumb.jpg"
                download_file(thumb_url, thumb_dest)

            # Download video — pick highest bitrate mp4 variant
            variants = m.get("variants", [])
            mp4s = [v for v in variants if v.get("content_type") == "video/mp4" and v.get("bit_rate")]
            if mp4s:
                best = max(mp4s, key=lambda v: int(v.get("bit_rate", 0)))
                video_url = best["url"].split("?")[0]  # Strip query params
                video_dest = VIDEOS_DIR / f"{tweet_id}_{idx}.mp4"
                download_file(video_url, video_dest)

            result.append({
                **m,
                "local_path": str(IMAGES_DIR / f"{tweet_id}_{idx}_thumb.jpg"),
                "video_path": str(VIDEOS_DIR / f"{tweet_id}_{idx}.mp4") if mp4s else None,
            })

    return result


# === DB Insert ===

def get_db() -> sqlite3.Connection:
    db = sqlite3.connect(str(DB_PATH))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    return db


def get_latest_tweet_id(db: sqlite3.Connection) -> Optional[str]:
    """Get the ID of the most recent tweet in the database."""
    row = db.execute(
        "SELECT id FROM tweets WHERE COALESCE(is_external, 0) = 0 ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    return row[0] if row else None


def get_existing_ids(db: sqlite3.Connection) -> set:
    """Get all tweet IDs currently in the database."""
    return set(r[0] for r in db.execute("SELECT id FROM tweets").fetchall())


def parse_api_tweet(tweet: dict, includes: dict, is_external: bool = False) -> dict:
    """
    Convert X API v2 tweet response to our DB format.
    """
    # Build media key → media object lookup from includes
    media_map = {}
    for m in includes.get("media", []):
        media_map[m["media_key"]] = m

    # Build user id → username lookup from includes
    user_map = {}
    for u in includes.get("users", []):
        user_map[u["id"]] = u.get("username", "")

    # Get full text — note_tweet has the full text for long tweets
    note = tweet.get("note_tweet", {})
    if note:
        text = note.get("text", tweet.get("text", ""))
        is_note = True
    else:
        text = tweet.get("text", "")
        is_note = False

    # Referenced tweets
    refs = tweet.get("referenced_tweets", [])
    in_reply_to_id = ""
    quotes_tweet_id = ""
    is_rt = False
    for ref in refs:
        if ref["type"] == "replied_to":
            in_reply_to_id = ref["id"]
        elif ref["type"] == "quoted":
            quotes_tweet_id = ref["id"]
        elif ref["type"] == "retweeted":
            is_rt = True

    # Public metrics
    metrics = tweet.get("public_metrics", {})

    # Media
    media_keys = tweet.get("attachments", {}).get("media_keys", [])
    media_items = [media_map[k] for k in media_keys if k in media_map]
    media_json = []
    for m in media_items:
        entry = {"type": m.get("type", "photo")}
        if m.get("url"):
            entry["url"] = m["url"]
        if m.get("preview_image_url"):
            entry["preview_image_url"] = m["preview_image_url"]
        if m.get("variants"):
            entry["variants"] = m["variants"]
        media_json.append(entry)

    # Thread ID = conversation_id from API
    thread_id = tweet.get("conversation_id", tweet["id"])

    # Detect link-only tweets (just a URL, no real text)
    clean_text = re.sub(r'https?://\S+', '', text).strip()
    is_link_only = len(clean_text) < 5 and 'http' in text

    # Embeddable: not RT, not link-only, not external (by default)
    embeddable = not is_rt and not is_link_only and not is_external

    timestamp = tweet.get("created_at", "")

    return {
        "id": tweet["id"],
        "text": text,
        "timestamp": timestamp,
        "created_at": timestamp,
        "is_rt": int(is_rt),
        "is_note": int(is_note),
        "in_reply_to_id": in_reply_to_id,
        "in_reply_to_user": "",  # v2 doesn't directly give screen name
        "quotes_tweet_id": quotes_tweet_id,
        "thread_id": thread_id,
        "favorite_count": metrics.get("like_count", 0),
        "retweet_count": metrics.get("retweet_count", 0),
        "text_length": len(text),
        "has_media": int(len(media_items) > 0),
        "media_json": json.dumps(media_json),
        "score": 0,
        "score_reasons": "",
        "is_retweet": int(is_rt),
        "is_link_only": int(is_link_only),
        "author": user_map.get(tweet.get("author_id", ""), USERNAME),
        "is_external": int(is_external),
        "embeddable": int(embeddable),
        "_media_items": media_items,  # Transient, for download
    }


def insert_tweet(db: sqlite3.Connection, tweet: dict):
    """Insert or update a tweet in the database."""
    # Remove transient fields
    media_items = tweet.pop("_media_items", [])

    db.execute("""
        INSERT OR REPLACE INTO tweets
        (id, text, timestamp, created_at, is_rt, is_note,
         in_reply_to_id, in_reply_to_user, quotes_tweet_id, thread_id,
         favorite_count, retweet_count, text_length,
         has_media, media_json, score, score_reasons,
         is_retweet, is_link_only, author, is_external, embeddable)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        tweet["id"], tweet["text"], tweet["timestamp"], tweet["created_at"],
        tweet["is_rt"], tweet["is_note"],
        tweet["in_reply_to_id"], tweet["in_reply_to_user"],
        tweet["quotes_tweet_id"], tweet["thread_id"],
        tweet["favorite_count"], tweet["retweet_count"], tweet["text_length"],
        tweet["has_media"], tweet["media_json"],
        tweet["score"], tweet["score_reasons"],
        tweet["is_retweet"], tweet["is_link_only"],
        tweet["author"], tweet["is_external"], tweet["embeddable"],
    ))

    # Re-attach for media download
    tweet["_media_items"] = media_items


def process_pages(db: sqlite3.Connection, pages: list, dry_run: bool = False,
                  is_external: bool = False) -> int:
    """
    Process fetched pages: parse tweets, download media, insert into DB.
    Returns count of new tweets inserted.
    """
    existing_ids = get_existing_ids(db)
    new_count = 0
    skipped = 0

    for data, includes in pages:
        for raw_tweet in data:
            tweet = parse_api_tweet(raw_tweet, includes, is_external=is_external)

            # Skip RTs (shouldn't arrive since we exclude=retweets, but safety check)
            if tweet["is_rt"]:
                skipped += 1
                continue

            if tweet["id"] in existing_ids:
                # Update metrics for existing tweets
                if not dry_run:
                    db.execute(
                        "UPDATE tweets SET favorite_count=?, retweet_count=? WHERE id=?",
                        (tweet["favorite_count"], tweet["retweet_count"], tweet["id"])
                    )
                skipped += 1
                continue

            if dry_run:
                preview = tweet["text"][:80].replace("\n", " ")
                media_str = f" [{len(tweet['_media_items'])} media]" if tweet["_media_items"] else ""
                print(f"  NEW: {tweet['id']} {tweet['timestamp'][:10]}{media_str} {preview}")
                new_count += 1
                continue

            # Download media
            if tweet["_media_items"]:
                IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
                download_media_for_tweet(tweet["id"], tweet["_media_items"])

            insert_tweet(db, tweet)
            new_count += 1

    if not dry_run:
        db.commit()

    if skipped:
        print(f"  Skipped {skipped} (existing/RT)")

    return new_count


# === External tweets (quoted by account owner but authored by others) ===

def fetch_missing_quoted_tweets(db: sqlite3.Connection, dry_run: bool = False) -> int:
    """
    Find quotes_tweet_id values that aren't in the DB and fetch them.
    These are tweets by other users that the account owner quoted.
    """
    rows = db.execute("""
        SELECT DISTINCT quotes_tweet_id FROM tweets
        WHERE quotes_tweet_id IS NOT NULL AND quotes_tweet_id != ''
        AND quotes_tweet_id NOT IN (SELECT id FROM tweets)
    """).fetchall()

    missing_ids = [r[0] for r in rows]
    if not missing_ids:
        print("  No missing quoted tweets.")
        return 0

    print(f"  Fetching {len(missing_ids)} missing quoted tweets...")

    if dry_run:
        for tid in missing_ids[:20]:
            print(f"  WOULD FETCH: {tid}")
        if len(missing_ids) > 20:
            print(f"  ... and {len(missing_ids) - 20} more")
        return len(missing_ids)

    pages = fetch_tweets_by_ids(missing_ids)
    count = process_pages(db, pages, dry_run=False, is_external=True)
    print(f"  Fetched {count} external tweets.")
    return count


# === FTS Rebuild ===

def rebuild_fts(db: sqlite3.Connection):
    """Rebuild full-text search indexes."""
    print("  Rebuilding FTS indexes...")
    db.execute("INSERT INTO tweets_fts(tweets_fts) VALUES('rebuild')")
    db.commit()


# === Main ===

def main():
    parser = argparse.ArgumentParser(description="Fetch tweets from X API v2")
    parser.add_argument("--full", action="store_true", help="Full backfill (entire history)")
    parser.add_argument("--since", type=str, help="Fetch tweets newer than this ID")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be fetched")
    parser.add_argument("--process", action="store_true", help="Run downstream pipeline after fetch")
    parser.add_argument("--external-only", action="store_true", help="Only fetch missing quoted tweets")
    args = parser.parse_args()

    db = get_db()

    if args.external_only:
        count = fetch_missing_quoted_tweets(db, dry_run=args.dry_run)
        if count and not args.dry_run:
            rebuild_fts(db)
        print(f"\nDone. {count} external tweets.")
        return

    # Determine fetch range
    if args.full:
        print("Full backfill mode — fetching entire timeline...")
        since_id = None
    elif args.since:
        since_id = args.since
        print(f"Fetching tweets since {since_id}...")
    else:
        since_id = get_latest_tweet_id(db)
        if since_id:
            print(f"Incremental mode — fetching tweets since {since_id}")
        else:
            print("Empty database — fetching entire timeline...")

    # Fetch
    pages = fetch_timeline(since_id=since_id)
    total_fetched = sum(len(p[0]) for p in pages)
    print(f"\nFetched {total_fetched} tweets from API.")

    if not total_fetched:
        print("No new tweets.")
        return

    # Process
    new_count = process_pages(db, pages, dry_run=args.dry_run)
    print(f"\n{'Would insert' if args.dry_run else 'Inserted'} {new_count} new tweets.")

    if not args.dry_run and new_count > 0:
        # Fetch missing quoted tweets
        print("\nChecking for missing quoted tweets...")
        ext_count = fetch_missing_quoted_tweets(db)

        # Rebuild FTS
        rebuild_fts(db)

        # Update author for external tweets where we can determine it
        # (The API gives us author info through includes, but for batch-fetched
        #  external tweets we'd need to look at the response. For now, leave blank
        #  and the frontend shows them as "unknown".)

        print(f"\nSummary: {new_count} new tweets, {ext_count} external tweets.")

    if args.process and not args.dry_run:
        print("\n=== Running downstream pipeline ===")
        run_pipeline()


def run_pipeline():
    """Run transcribe → tag → embed → export pipeline on new tweets."""
    # These are all separate scripts that can be invoked
    import subprocess
    scripts = [
        ("Transcribe images", [sys.executable, "transcribe.py"]),
        ("Tag tweets", [sys.executable, "tag.py"]),
        ("Compute embeddings", [sys.executable, "embeddings.py"]),
        ("Export graph data", [sys.executable, "db.py", "graph"]),
        ("Export tweets index", [sys.executable, "db.py", "export-index"]),
    ]
    for name, cmd in scripts:
        print(f"\n--- {name} ---")
        result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
        if result.returncode != 0:
            print(f"  WARNING: {name} exited with code {result.returncode}")


if __name__ == "__main__":
    main()
