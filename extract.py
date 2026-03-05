#!/usr/bin/env python3
"""
Extract media and material from Twitter archive.

Phase 1: Parse, score, filter, and extract media URLs.
Phase 2: Download images from Twitter CDN.
Phase 3: Transcribe screenshots via Claude vision.
Phase 4: Build organized corpus.
"""

import json
import os
import sys
import re
import hashlib
import time
import base64
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
import urllib.error

# === Config ===
ARCHIVE_PATH = None  # Set via --archive flag or config
OUTPUT_DIR = Path(__file__).parent
IMAGES_DIR = OUTPUT_DIR / "images"
VIDEOS_DIR = OUTPUT_DIR / "videos"
CACHE_FILE = OUTPUT_DIR / "transcription_cache.json"
FILTERED_FILE = OUTPUT_DIR / "filtered_tweets.json"
CORPUS_FILE = OUTPUT_DIR / "corpus.md"
STATS_FILE = OUTPUT_DIR / "stats.json"

import config

ACCOUNT_ID = config.account.user_id
USERNAME = config.account.username

# === Phase 1: Parse & Filter ===

def load_archive(path: str) -> dict:
    print(f"Loading archive ({os.path.getsize(path) / 1e6:.0f}MB)...")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def parse_note_tweets(notes_data: list) -> Dict[str, str]:
    """Build a map of timestamp -> full note text."""
    notes = {}
    for item in notes_data:
        nt = item.get('noteTweet', item)
        created_at = nt.get('createdAt', '')
        text = nt.get('core', {}).get('text', '')
        note_id = nt.get('noteTweetId', '')
        if created_at and text:
            notes[created_at] = text
        if note_id:
            notes[f"id:{note_id}"] = text
    return notes


def parse_timestamp(created_at: str) -> Optional[datetime]:
    """Parse Twitter's timestamp format."""
    if not created_at:
        return None
    try:
        return datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
    except (ValueError, TypeError):
        return None


def tweet_to_iso(created_at: str) -> Optional[str]:
    """Convert tweet timestamp to ISO format to match note-tweets."""
    dt = parse_timestamp(created_at)
    if dt:
        return dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return None


def extract_media(tweet: dict) -> List[dict]:
    """Extract media info from a tweet."""
    media_list = []
    # Check extended_entities first (more complete), then entities
    for source_key in ['extended_entities', 'entities']:
        source = tweet.get(source_key, {})
        if source and 'media' in source:
            for m in source['media']:
                url = m.get('media_url_https') or m.get('media_url', '')
                if url and not any(existing['url'] == url for existing in media_list):
                    media_list.append({
                        'url': url,
                        'type': m.get('type', 'photo'),
                        'id': m.get('id_str', ''),
                        'expanded_url': m.get('expanded_url', ''),
                    })
    return media_list


def parse_all_tweets(data: dict) -> List[dict]:
    """Parse all tweets, joining note-tweet text."""
    raw_tweets = data.get('tweets', [])
    notes = parse_note_tweets(data.get('note-tweet', []))
    print(f"  {len(raw_tweets)} raw tweets, {len(notes)//2} note-tweets")

    tweets = []
    for tw in raw_tweets:
        t = tw.get('tweet', tw) if isinstance(tw, dict) else tw
        if not isinstance(t, dict):
            continue

        tweet_id = t.get('id_str', t.get('id', ''))
        created_at = t.get('created_at', '')
        full_text = t.get('full_text', '')
        is_rt = full_text.startswith('RT @')

        # Join note-tweet text if available
        iso_ts = tweet_to_iso(created_at)
        note_text = None
        if iso_ts and iso_ts in notes:
            note_text = notes[iso_ts]
            full_text = note_text

        media = extract_media(t)

        tweets.append({
            'id': tweet_id,
            'created_at': created_at,
            'timestamp': parse_timestamp(created_at).isoformat() if parse_timestamp(created_at) else '',
            'text': full_text,
            'text_length': len(full_text),
            'is_rt': is_rt,
            'is_note': note_text is not None,
            'in_reply_to_id': t.get('in_reply_to_status_id_str', ''),
            'in_reply_to_user': t.get('in_reply_to_screen_name', ''),
            'favorite_count': int(t.get('favorite_count', 0)),
            'retweet_count': int(t.get('retweet_count', 0)),
            'media': media,
            'has_media': len(media) > 0,
            'lang': t.get('lang', ''),
        })

    return tweets


def build_threads(tweets: List[dict]) -> Dict[str, List[str]]:
    """
    Build conversation threads. Returns mapping of root_id -> [tweet_ids in thread].
    """
    tweet_map = {t['id']: t for t in tweets}
    tweet_ids = set(tweet_map.keys())

    def find_root(tid: str, visited: set = None) -> str:
        if visited is None:
            visited = set()
        if tid in visited:
            return tid
        visited.add(tid)
        t = tweet_map.get(tid)
        if not t:
            return tid
        parent = t.get('in_reply_to_id', '')
        if not parent or parent not in tweet_ids:
            return tid
        return find_root(parent, visited)

    threads = defaultdict(list)
    for t in tweets:
        root = find_root(t['id'])
        threads[root].append(t['id'])

    return threads


def score_tweets(tweets: List[dict], threads: Dict[str, List[str]]) -> List[dict]:
    """
    Score each tweet for extraction priority.
    Returns tweets with added 'score' and 'score_reasons' fields.
    """
    tweet_map = {t['id']: t for t in tweets}

    # Identify threads where the account owner actively engaged (2+ tweets by the account owner)
    active_threads = set()  # root_ids of threads with owner engagement
    for root_id, member_ids in threads.items():
        owner_count = 0
        for mid in member_ids:
            t = tweet_map.get(mid)
            if t and not t['is_rt']:
                # It's the account owner's tweet (it's in the archive and not RT)
                owner_count += 1
        if owner_count >= 2 and len(member_ids) >= 2:
            active_threads.add(root_id)

    # Build reverse map: tweet_id -> root_id
    tweet_to_root = {}
    for root_id, member_ids in threads.items():
        for mid in member_ids:
            tweet_to_root[mid] = root_id

    for t in tweets:
        score = 0
        reasons = []

        # Long text (>280 chars)
        if t['text_length'] > 280:
            score += 3
            reasons.append('long')

        # Note-tweet (always substantial)
        if t['is_note']:
            score += 4
            reasons.append('note')

        # Has images (likely screenshots)
        if t['has_media']:
            score += 3
            reasons.append('media')

        # Part of active thread
        root = tweet_to_root.get(t['id'])
        if root and root in active_threads:
            score += 2
            reasons.append('thread')

        # Engagement signal (mild boost, not primary)
        if t['favorite_count'] >= 50:
            score += 1
            reasons.append('engagement')

        t['score'] = score
        t['score_reasons'] = reasons
        t['thread_root'] = root

    return tweets


def filter_high_value(tweets: List[dict]) -> Tuple[List[dict], dict]:
    """
    Filter to high-value tweets. Returns (filtered_tweets, stats).
    A tweet is high-value if score > 0 (matches any criterion).
    """
    high_value = [t for t in tweets if t['score'] > 0]

    # Also include all tweets in threads that contain high-value tweets
    hv_roots = set()
    for t in high_value:
        if t.get('thread_root'):
            hv_roots.add(t['thread_root'])

    # Add thread context tweets
    thread_context = [t for t in tweets if t.get('thread_root') in hv_roots and t['score'] == 0]
    all_selected = high_value + thread_context
    for t in thread_context:
        t['score_reasons'] = ['thread_context']

    # Deduplicate
    seen = set()
    unique = []
    for t in all_selected:
        if t['id'] not in seen:
            seen.add(t['id'])
            unique.append(t)

    # Stats
    stats = {
        'total_tweets': len(tweets),
        'high_value': len(high_value),
        'thread_context': len(thread_context),
        'total_selected': len(unique),
        'with_media': sum(1 for t in unique if t['has_media']),
        'notes': sum(1 for t in unique if t['is_note']),
        'long_text': sum(1 for t in unique if t['text_length'] > 280),
        'retweets': sum(1 for t in unique if t['is_rt']),
        'media_urls': sum(len(t['media']) for t in unique if t['has_media']),
        'reason_counts': {},
    }
    for t in unique:
        for r in t.get('score_reasons', []):
            stats['reason_counts'][r] = stats['reason_counts'].get(r, 0) + 1

    return unique, stats


# === Phase 2: Download Images ===

def download_image(url: str, tweet_id: str, idx: int) -> Tuple[str, bool, str]:
    """Download a single image. Returns (local_path, success, error)."""
    ext = url.split('.')[-1].split('?')[0]
    if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
        ext = 'jpg'
    filename = f"{tweet_id}_{idx}.{ext}"
    local_path = IMAGES_DIR / filename

    if local_path.exists():
        return str(local_path), True, ''

    try:
        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0'
        })
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        local_path.write_bytes(data)
        return str(local_path), True, ''
    except Exception as e:
        return str(local_path), False, str(e)


def download_all_images(tweets: List[dict], max_workers: int = 10) -> dict:
    """Download all images from filtered tweets. Returns download stats."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    for t in tweets:
        for idx, m in enumerate(t.get('media', [])):
            if m['type'] == 'photo':
                tasks.append((m['url'], t['id'], idx))

    if not tasks:
        print("  No images to download.")
        return {'total': 0, 'success': 0, 'failed': 0}

    print(f"  Downloading {len(tasks)} images with {max_workers} workers...")
    success = 0
    failed = 0
    failed_urls = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(download_image, url, tid, idx): (url, tid)
                   for url, tid, idx in tasks}
        for i, future in enumerate(as_completed(futures)):
            path, ok, err = future.result()
            if ok:
                success += 1
            else:
                failed += 1
                url, tid = futures[future]
                failed_urls.append({'url': url, 'tweet_id': tid, 'error': err})
            if (i + 1) % 100 == 0 or (i + 1) == len(tasks):
                print(f"    [{i+1}/{len(tasks)}] {success} ok, {failed} failed")

    stats = {'total': len(tasks), 'success': success, 'failed': failed,
             'failed_urls': failed_urls[:20]}
    return stats


# === Phase 2b: Download Videos ===

def download_video_thumbnail(url: str, tweet_id: str, idx: int) -> Tuple[str, bool, str]:
    """Download video thumbnail image. Returns (local_path, success, error)."""
    # Video thumbnails go in images dir with _thumb suffix
    ext = url.split('.')[-1].split('?')[0]
    if ext not in ('jpg', 'jpeg', 'png'):
        ext = 'jpg'
    filename = f"{tweet_id}_{idx}_thumb.{ext}"
    local_path = IMAGES_DIR / filename

    if local_path.exists():
        return str(local_path), True, ''

    try:
        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0'
        })
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        local_path.write_bytes(data)
        return str(local_path), True, ''
    except Exception as e:
        return str(local_path), False, str(e)


def download_video(tweet_url: str, tweet_id: str, idx: int) -> Tuple[str, bool, str]:
    """Download video using yt-dlp. Returns (local_path, success, error)."""
    import subprocess

    filename = f"{tweet_id}_{idx}.mp4"
    local_path = VIDEOS_DIR / filename

    if local_path.exists():
        return str(local_path), True, ''

    try:
        # Use yt-dlp to download the video
        result = subprocess.run([
            'yt-dlp',
            '-f', 'best[ext=mp4]/best',
            '-o', str(local_path),
            '--no-warnings',
            '-q',
            tweet_url
        ], capture_output=True, text=True, timeout=120)

        if result.returncode == 0 and local_path.exists():
            return str(local_path), True, ''
        else:
            return str(local_path), False, result.stderr or 'Unknown error'
    except FileNotFoundError:
        return str(local_path), False, 'yt-dlp not installed'
    except subprocess.TimeoutExpired:
        return str(local_path), False, 'Download timed out'
    except Exception as e:
        return str(local_path), False, str(e)


def download_all_videos(tweets: List[dict], max_workers: int = 4) -> dict:
    """Download all videos from filtered tweets. Returns download stats."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    # Collect video tasks, filtering out existing files
    thumb_tasks = []  # (thumbnail_url, tweet_id, idx)
    video_tasks = []  # (tweet_url, tweet_id, idx)
    thumb_existing = 0
    video_existing = 0

    for t in tweets:
        for idx, m in enumerate(t.get('media', [])):
            if m['type'] == 'video':
                # Check thumbnail
                if m.get('url'):
                    ext = m['url'].split('.')[-1].split('?')[0]
                    if ext not in ('jpg', 'jpeg', 'png'):
                        ext = 'jpg'
                    thumb_path = IMAGES_DIR / f"{t['id']}_{idx}_thumb.{ext}"
                    if thumb_path.exists():
                        thumb_existing += 1
                    else:
                        thumb_tasks.append((m['url'], t['id'], idx))

                # Check video
                video_path = VIDEOS_DIR / f"{t['id']}_{idx}.mp4"
                if video_path.exists():
                    video_existing += 1
                else:
                    tweet_url = config.tweet_url(t['id'])
                    video_tasks.append((tweet_url, t['id'], idx))

    stats = {
        'thumbnails': {'total': len(thumb_tasks) + thumb_existing, 'existing': thumb_existing, 'success': 0, 'failed': 0},
        'videos': {'total': len(video_tasks) + video_existing, 'existing': video_existing, 'success': 0, 'failed': 0, 'failed_urls': []}
    }

    print(f"  Thumbnails: {thumb_existing} existing, {len(thumb_tasks)} to download")
    print(f"  Videos: {video_existing} existing, {len(video_tasks)} to download")

    if not thumb_tasks and not video_tasks:
        print("  Nothing new to download.")
        return stats

    # Download thumbnails (fast, concurrent)
    if thumb_tasks:
        print(f"  Downloading {len(thumb_tasks)} video thumbnails...")
        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = {pool.submit(download_video_thumbnail, url, tid, idx): (url, tid)
                       for url, tid, idx in thumb_tasks}
            for future in as_completed(futures):
                _, ok, _ = future.result()
                if ok:
                    stats['thumbnails']['success'] += 1
                else:
                    stats['thumbnails']['failed'] += 1
        print(f"    Thumbnails: {stats['thumbnails']['success']} ok, {stats['thumbnails']['failed']} failed")

    # Download videos (slower, fewer workers)
    if video_tasks:
        print(f"  Downloading {len(video_tasks)} videos with {max_workers} workers...")
        success = 0
        failed = 0
        failed_urls = []

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(download_video, url, tid, idx): (url, tid)
                       for url, tid, idx in video_tasks}
            for i, future in enumerate(as_completed(futures)):
                path, ok, err = future.result()
                if ok:
                    success += 1
                else:
                    failed += 1
                    url, tid = futures[future]
                    failed_urls.append({'url': url, 'tweet_id': tid, 'error': err})
                if (i + 1) % 10 == 0 or (i + 1) == len(video_tasks):
                    print(f"    [{i+1}/{len(video_tasks)}] {success} ok, {failed} failed")

        stats['videos']['success'] = success
        stats['videos']['failed'] = failed
        stats['videos']['failed_urls'] = failed_urls[:20]

    return stats


# === Phase 3: Transcribe Images ===

def load_transcription_cache() -> dict:
    if CACHE_FILE.exists():
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_transcription_cache(cache: dict):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def transcribe_image_file(image_path: str, client, cache: dict) -> str:
    """Transcribe a single image using Claude vision."""
    if image_path in cache:
        return cache[image_path]

    with open(image_path, 'rb') as f:
        image_data = base64.standard_b64encode(f.read()).decode('utf-8')

    ext = os.path.splitext(image_path)[1].lower()
    media_types = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                   '.png': 'image/png', '.gif': 'image/gif', '.webp': 'image/webp'}
    media_type = media_types.get(ext, 'image/jpeg')

    try:
        msg = client.messages.create(
            model="claude-3-5-haiku-20241022",
            max_tokens=2048,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                    {"type": "text", "text": (
                        f"This image is from a Twitter post by @{config.account.username} ({config.account.display_name}), "
                        f"{config.prompts.account_context}. It's likely a screenshot of a conversation with "
                        "an AI model, a philosophical text, or research-related content.\n\n"
                        "Transcribe ALL text in the image exactly as it appears. Preserve formatting, line breaks, "
                        "and speaker labels (e.g., 'Human:', 'Assistant:'). If there are multiple screenshots or "
                        "panels, transcribe each one. If the image is not text-based, describe what it shows."
                    )}
                ]
            }]
        )
        result = msg.content[0].text
    except Exception as e:
        result = f"[Transcription error: {e}]"

    cache[image_path] = result
    save_transcription_cache(cache)
    return result


def transcribe_all(tweets: List[dict]) -> List[dict]:
    """Transcribe all downloaded images for filtered tweets."""
    try:
        import anthropic
    except ImportError:
        print("  ERROR: anthropic package not installed. Run: pip install anthropic")
        return tweets

    # Load API key
    api_key_path = os.environ.get("API_KEY_FILE", "API_KEYS.txt")
    api_key = None
    if os.path.exists(api_key_path):
        with open(api_key_path, 'r') as f:
            for line in f:
                if 'ANTHROPIC' in line.upper():
                    # Handle both KEY=value and "key": "value" formats
                    if '=' in line:
                        api_key = line.split('=', 1)[1].strip().strip('"').strip("'")
                        break
                    elif ':' in line:
                        api_key = line.split(':', 1)[1].strip().strip('"').strip("'").rstrip(',')
                        break
    if not api_key:
        api_key = os.environ.get('ANTHROPIC_API_KEY', '')
    if not api_key:
        print("  ERROR: No Anthropic API key found.")
        return tweets

    client = anthropic.Anthropic(api_key=api_key)
    cache = load_transcription_cache()
    print(f"  Transcription cache: {len(cache)} entries")

    total = 0
    new = 0
    for t in tweets:
        transcriptions = []
        for idx, m in enumerate(t.get('media', [])):
            if m['type'] == 'photo':
                ext = m['url'].split('.')[-1].split('?')[0]
                if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
                    ext = 'jpg'
                local_path = str(IMAGES_DIR / f"{t['id']}_{idx}.{ext}")
            elif m['type'] == 'video':
                # Video thumbnail
                local_path = str(IMAGES_DIR / f"{t['id']}_{idx}_thumb.jpg")
            else:
                continue

            if os.path.exists(local_path):
                total += 1
                was_cached = local_path in cache
                text = transcribe_image_file(local_path, client, cache)
                if not was_cached:
                    new += 1
                    if new % 10 == 0:
                        print(f"    Transcribed {new} new images ({total} total)...")
                transcriptions.append(text)
        t['transcriptions'] = transcriptions

    print(f"  Done: {total} images processed, {new} newly transcribed")
    return tweets


# === Phase 4: Build Corpus ===

def build_corpus(tweets: List[dict]) -> str:
    """Build a markdown corpus organized by threads."""
    tweet_map = {t['id']: t for t in tweets}

    # Group by thread
    threads = defaultdict(list)
    standalone = []
    for t in tweets:
        root = t.get('thread_root')
        if root and root != t['id']:
            threads[root].append(t)
        elif root and root == t['id']:
            threads[root].append(t)  # root tweet
        else:
            standalone.append(t)

    # Sort threads by first tweet date
    for root in threads:
        threads[root].sort(key=lambda t: t.get('timestamp', ''))

    sorted_roots = sorted(threads.keys(),
        key=lambda r: threads[r][0].get('timestamp', '') if threads[r] else '')

    lines = [f"# {config.account.display_name} (@{config.account.username}) Archive - Extracted Material\n"]
    lines.append(f"Generated: {datetime.now().isoformat()}\n")
    lines.append(f"Total items: {len(tweets)}\n")
    lines.append("---\n")

    def format_tweet(t: dict) -> str:
        parts = []
        dt = parse_timestamp(t['created_at'])
        date_str = dt.strftime("%Y-%m-%d %H:%M") if dt else t['created_at']

        is_rt = t.get('is_rt', False)
        prefix = "[RT] " if is_rt else ""
        reply_to = t.get('in_reply_to_user', '')
        if reply_to and reply_to != USERNAME:
            prefix += f"(replying to @{reply_to}) "

        score_tags = ' '.join(f'`{r}`' for r in t.get('score_reasons', []))
        parts.append(f"**@{USERNAME}** - {date_str} {score_tags}")
        parts.append(f"{prefix}{t['text']}")

        for i, tr in enumerate(t.get('transcriptions', [])):
            label = f"Image {i+1}" if len(t.get('transcriptions', [])) > 1 else "Image"
            parts.append(f"\n> **[{label} transcription]**")
            for line in tr.split('\n'):
                parts.append(f"> {line}")

        return '\n\n'.join(parts)

    # Threads
    for root_id in sorted_roots:
        thread_tweets = threads[root_id]
        if len(thread_tweets) < 2:
            standalone.extend(thread_tweets)
            continue

        first = thread_tweets[0]
        dt = parse_timestamp(first['created_at'])
        date_str = dt.strftime("%Y-%m-%d") if dt else "unknown"
        lines.append(f"\n## Thread ({date_str}, {len(thread_tweets)} tweets)\n")

        for t in thread_tweets:
            lines.append(format_tweet(t))
            lines.append("")

        lines.append("---\n")

    # Standalone tweets, sorted by score desc then date
    standalone.sort(key=lambda t: (-t.get('score', 0), t.get('timestamp', '')))

    if standalone:
        lines.append("\n## Standalone Posts\n")
        for t in standalone:
            lines.append(format_tweet(t))
            lines.append("\n---\n")

    return '\n'.join(lines)


# === Main ===

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract material from Twitter archive")
    parser.add_argument('--phase', type=int, choices=[1, 2, 3, 4], default=1,
                        help='Which phase to run (1=filter, 2=download, 3=transcribe, 4=corpus)')
    parser.add_argument('--all', action='store_true', help='Run all phases')
    parser.add_argument('--workers', type=int, default=10, help='Download concurrency')
    args = parser.parse_args()

    phases = [args.phase] if not args.all else [1, 2, 3, 4]

    tweets = None
    filtered = None

    for phase in phases:
        if phase == 1:
            print("\n=== Phase 1: Parse & Filter ===")
            data = load_archive(ARCHIVE_PATH)
            tweets = parse_all_tweets(data)
            print(f"  Parsed {len(tweets)} tweets")

            print("  Building threads...")
            thread_map = build_threads(tweets)
            print(f"  {len(thread_map)} threads")

            print("  Scoring...")
            tweets = score_tweets(tweets, thread_map)

            print("  Filtering...")
            filtered, stats = filter_high_value(tweets)
            filtered.sort(key=lambda t: t.get('timestamp', ''))

            print(f"\n  === Results ===")
            print(f"  Total tweets:     {stats['total_tweets']}")
            print(f"  Selected:         {stats['total_selected']}")
            print(f"    High-value:     {stats['high_value']}")
            print(f"    Thread context: {stats['thread_context']}")
            print(f"    With media:     {stats['with_media']}")
            print(f"    Notes:          {stats['notes']}")
            print(f"    Long text:      {stats['long_text']}")
            print(f"    Retweets:       {stats['retweets']}")
            print(f"    Image URLs:     {stats['media_urls']}")
            print(f"  Reasons: {stats['reason_counts']}")

            # Save
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            with open(FILTERED_FILE, 'w') as f:
                json.dump(filtered, f, indent=2, ensure_ascii=False)
            with open(STATS_FILE, 'w') as f:
                json.dump(stats, f, indent=2)
            print(f"\n  Saved to {FILTERED_FILE}")

        elif phase == 2:
            print("\n=== Phase 2: Download Media ===")
            if filtered is None:
                if FILTERED_FILE.exists():
                    with open(FILTERED_FILE, 'r') as f:
                        filtered = json.load(f)
                    print(f"  Loaded {len(filtered)} filtered tweets")
                else:
                    print("  ERROR: Run phase 1 first.")
                    sys.exit(1)

            # Download images
            print("\n  --- Images ---")
            dl_stats = download_all_images(filtered, max_workers=args.workers)
            print(f"  Images: {dl_stats['success']}/{dl_stats['total']} succeeded")
            if dl_stats['failed']:
                print(f"  Failed: {dl_stats['failed']}")

            # Download videos
            print("\n  --- Videos ---")
            vid_stats = download_all_videos(filtered, max_workers=min(4, args.workers))
            print(f"  Thumbnails: {vid_stats['thumbnails']['success']}/{vid_stats['thumbnails']['total']} succeeded")
            print(f"  Videos: {vid_stats['videos']['success']}/{vid_stats['videos']['total']} succeeded")
            if vid_stats['videos']['failed']:
                print(f"  Failed videos: {vid_stats['videos']['failed']}")

        elif phase == 3:
            print("\n=== Phase 3: Transcribe Images ===")
            if filtered is None:
                if FILTERED_FILE.exists():
                    with open(FILTERED_FILE, 'r') as f:
                        filtered = json.load(f)
                    print(f"  Loaded {len(filtered)} filtered tweets")
                else:
                    print("  ERROR: Run phase 1 first.")
                    sys.exit(1)

            filtered = transcribe_all(filtered)

            # Save updated data with transcriptions
            with open(FILTERED_FILE, 'w') as f:
                json.dump(filtered, f, indent=2, ensure_ascii=False)

        elif phase == 4:
            print("\n=== Phase 4: Build Corpus ===")
            if filtered is None:
                if FILTERED_FILE.exists():
                    with open(FILTERED_FILE, 'r') as f:
                        filtered = json.load(f)
                    print(f"  Loaded {len(filtered)} filtered tweets")
                else:
                    print("  ERROR: Run phases 1-3 first.")
                    sys.exit(1)

            corpus = build_corpus(filtered)
            with open(CORPUS_FILE, 'w') as f:
                f.write(corpus)
            print(f"  Corpus written to {CORPUS_FILE}")
            print(f"  Size: {len(corpus)/1e6:.1f}MB")

    print("\nDone.")


if __name__ == '__main__':
    main()
