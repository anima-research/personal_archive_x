#!/usr/bin/env python3
"""
Daily digest builder for tweet archive.

Fetches everything the account owner posted and interacted with in a given day,
resolves reply chains and conversation context, downloads images,
and produces a formatted digest suitable for AI consumption.

Usage:
    python3 daily_digest.py 2026-02-08
    python3 daily_digest.py 2026-02-08 --output digest_feb8.md
"""

import os
import sys
import json
import time
import hashlib
import argparse
import requests
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

# Config
import config

USER_ID = config.account.user_id
API_KEYS_PATH = Path(__file__).parent.parent / 'sensitive_data' / 'API_KEYS.txt'

def _load_bearer_token() -> str:
    """Load X bearer token from env var or API_KEYS.txt."""
    token = os.environ.get('X_BEARER_TOKEN')
    if token:
        return token
    if API_KEYS_PATH.exists():
        for line in API_KEYS_PATH.read_text().split('\n'):
            if 'bearer token' in line.lower() or 'X bearer' in line:
                return line.split(':', 1)[1].strip()
    print('ERROR: No X bearer token found. Set X_BEARER_TOKEN env var or add to API_KEYS.txt', file=sys.stderr)
    sys.exit(1)

BEARER_TOKEN = None  # loaded lazily
def _get_headers():
    global BEARER_TOKEN
    if BEARER_TOKEN is None:
        BEARER_TOKEN = _load_bearer_token()
    return {'Authorization': f'Bearer {BEARER_TOKEN}'}

HEADERS = None  # use _get_headers() instead
IMAGES_DIR = Path(__file__).parent / 'images'

TWEET_FIELDS = 'created_at,public_metrics,referenced_tweets,attachments,note_tweet,entities,conversation_id'
EXPANSIONS = 'attachments.media_keys,referenced_tweets.id,referenced_tweets.id.author_id'
MEDIA_FIELDS = 'url,preview_image_url,type,variants'
USER_FIELDS = 'name,username'


def api_get(url, params=None):
    """Make authenticated GET request with rate limit handling."""
    resp = requests.get(url, headers=_get_headers(), params=params)
    if resp.status_code == 429:
        reset = int(resp.headers.get('x-rate-limit-reset', time.time() + 60))
        wait = max(reset - time.time(), 1)
        print(f'  Rate limited, waiting {wait:.0f}s...', file=sys.stderr)
        time.sleep(wait + 1)
        resp = requests.get(url, headers=_get_headers(), params=params)
    resp.raise_for_status()
    return resp.json()


def fetch_user_tweets(date_str):
    """Fetch all tweets by the account owner on a given date."""
    start = f'{date_str}T00:00:00Z'
    end_date = datetime.strptime(date_str, '%Y-%m-%d') + timedelta(days=1)
    end = end_date.strftime('%Y-%m-%dT00:00:00Z')

    all_tweets = []
    all_includes = {'tweets': [], 'media': [], 'users': []}
    pagination_token = None

    while True:
        params = {
            'start_time': start,
            'end_time': end,
            'max_results': 100,
            'tweet.fields': TWEET_FIELDS,
            'expansions': EXPANSIONS,
            'media.fields': MEDIA_FIELDS,
            'user.fields': USER_FIELDS,
        }
        if pagination_token:
            params['pagination_token'] = pagination_token

        data = api_get(f'https://api.x.com/2/users/{USER_ID}/tweets', params)

        tweets = data.get('data', [])
        all_tweets.extend(tweets)

        includes = data.get('includes', {})
        all_includes['tweets'].extend(includes.get('tweets', []))
        all_includes['media'].extend(includes.get('media', []))
        all_includes['users'].extend(includes.get('users', []))

        meta = data.get('meta', {})
        pagination_token = meta.get('next_token')
        print(f'  Fetched {len(tweets)} tweets (total: {len(all_tweets)})', file=sys.stderr)

        if not pagination_token or not tweets:
            break

    return all_tweets, all_includes


def fetch_tweet_by_id(tweet_id):
    """Fetch a single tweet by ID with full fields."""
    params = {
        'tweet.fields': TWEET_FIELDS,
        'expansions': EXPANSIONS,
        'media.fields': MEDIA_FIELDS,
        'user.fields': USER_FIELDS,
    }
    try:
        data = api_get(f'https://api.x.com/2/tweets/{tweet_id}', params)
        return data.get('data'), data.get('includes', {})
    except Exception as e:
        print(f'  Could not fetch tweet {tweet_id}: {e}', file=sys.stderr)
        return None, {}


def fetch_tweets_batch(tweet_ids):
    """Fetch up to 100 tweets by ID in a single request."""
    if not tweet_ids:
        return [], {}

    params = {
        'ids': ','.join(tweet_ids[:100]),
        'tweet.fields': TWEET_FIELDS,
        'expansions': EXPANSIONS,
        'media.fields': MEDIA_FIELDS,
        'user.fields': USER_FIELDS,
    }
    try:
        data = api_get('https://api.x.com/2/tweets', params)
        return data.get('data', []), data.get('includes', {})
    except Exception as e:
        print(f'  Batch fetch failed: {e}', file=sys.stderr)
        return [], {}


def fetch_conversation_upstream(tweet, all_known, max_depth=10):
    """Walk up a reply chain to get full context."""
    chain = []
    current = tweet
    depth = 0

    while depth < max_depth:
        refs = current.get('referenced_tweets', [])
        replied_to = next((r for r in refs if r['type'] == 'replied_to'), None)
        if not replied_to:
            break

        parent_id = replied_to['id']
        if parent_id in all_known:
            chain.append(all_known[parent_id])
            current = all_known[parent_id]
        else:
            parent, includes = fetch_tweet_by_id(parent_id)
            if not parent:
                break
            # Attach author info
            users = {u['id']: u for u in includes.get('users', [])}
            if parent.get('author_id') and parent['author_id'] in users:
                parent['_author'] = users[parent['author_id']]
            media = {m['media_key']: m for m in includes.get('media', [])}
            parent['_media'] = [media[k] for k in parent.get('attachments', {}).get('media_keys', []) if k in media]
            all_known[parent_id] = parent
            chain.append(parent)
            current = parent
        depth += 1

    return list(reversed(chain))  # oldest first


def download_image(url, tweet_id, index):
    """Download an image and return local path."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ext = url.split('.')[-1].split('?')[0]
    if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
        ext = 'jpg'
    filename = f'{tweet_id}_{index}.{ext}'
    path = IMAGES_DIR / filename

    if path.exists():
        return str(path)

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        return str(path)
    except Exception as e:
        print(f'  Failed to download {url}: {e}', file=sys.stderr)
        return None


def classify_tweet(tweet):
    """Classify a tweet as original, reply, retweet, or quote."""
    refs = tweet.get('referenced_tweets', [])
    if not refs:
        return 'original'
    types = {r['type'] for r in refs}
    if 'retweeted' in types:
        return 'retweet'
    if 'replied_to' in types and 'quoted' in types:
        return 'reply+quote'
    if 'replied_to' in types:
        return 'reply'
    if 'quoted' in types:
        return 'quote'
    return 'original'


def get_text(tweet):
    """Get full text, preferring note_tweet for long tweets."""
    note = tweet.get('note_tweet', {})
    if note and note.get('text'):
        return note['text']
    return tweet.get('text', '')


def format_author(tweet, users_by_id, owner_id=USER_ID):
    """Format author info for a tweet."""
    author_id = tweet.get('author_id', owner_id)
    if author_id in users_by_id:
        u = users_by_id[author_id]
        return f"@{u['username']}"
    if '_author' in tweet:
        return f"@{tweet['_author']['username']}"
    if author_id == owner_id:
        return f'@{config.account.username}'
    return f'[user:{author_id}]'


def format_media(tweet, media_by_key):
    """Format media attachments."""
    media_keys = tweet.get('attachments', {}).get('media_keys', [])
    # Also check _media from upstream fetches
    media_items = tweet.get('_media', [])

    for key in media_keys:
        if key in media_by_key:
            media_items.append(media_by_key[key])

    if not media_items:
        return ''

    lines = []
    for i, m in enumerate(media_items):
        mtype = m.get('type', 'unknown')
        if mtype == 'photo':
            url = m.get('url', '')
            local = download_image(url, tweet['id'], i) if url else None
            if local:
                lines.append(f'  [Image {i}] {url}')
                lines.append(f'    Local: {local}')
            else:
                lines.append(f'  [Image {i}] {url}')
        elif mtype == 'video' or mtype == 'animated_gif':
            preview = m.get('preview_image_url', '')
            variants = m.get('variants', [])
            # Get highest bitrate mp4
            mp4s = [v for v in variants if v.get('content_type') == 'video/mp4']
            best = max(mp4s, key=lambda v: v.get('bit_rate', 0)) if mp4s else None
            lines.append(f'  [Video {i}] preview: {preview}')
            if best:
                lines.append(f'    Stream: {best["url"].split("?")[0]}')

    return '\n'.join(lines)


def format_metrics(tweet):
    """Format engagement metrics."""
    m = tweet.get('public_metrics', {})
    parts = []
    if m.get('like_count', 0) > 0:
        parts.append(f"{m['like_count']} likes")
    if m.get('retweet_count', 0) > 0:
        parts.append(f"{m['retweet_count']} RTs")
    if m.get('reply_count', 0) > 0:
        parts.append(f"{m['reply_count']} replies")
    if m.get('quote_count', 0) > 0:
        parts.append(f"{m['quote_count']} quotes")
    return ' · '.join(parts) if parts else 'no engagement'


def build_digest(date_str, output_path=None, compact_rts=True):
    """Build a complete daily digest."""
    print(f'Building digest for {date_str}...', file=sys.stderr)

    # Step 1: Fetch all account owner tweets for the day
    print(f'Fetching @{config.account.username} tweets...', file=sys.stderr)
    day_tweets, includes = fetch_user_tweets(date_str)

    if not day_tweets:
        print(f'No tweets found for {date_str}', file=sys.stderr)
        return

    # Build lookup tables
    users_by_id = {u['id']: u for u in includes.get('users', [])}
    users_by_id[USER_ID] = {'id': USER_ID, 'username': config.account.username, 'name': config.account.display_name}
    media_by_key = {m['media_key']: m for m in includes.get('media', [])}

    # Referenced tweets from includes
    ref_tweets_raw = {t['id']: t for t in includes.get('tweets', [])}
    for t in ref_tweets_raw.values():
        if t.get('author_id') and t['author_id'] in users_by_id:
            t['_author'] = users_by_id[t['author_id']]

    # All known tweets (for chain walking)
    all_known = {}
    for t in day_tweets:
        all_known[t['id']] = t
    for t_id, t in ref_tweets_raw.items():
        all_known[t_id] = t

    # Step 2: Classify and sort
    classified = []
    for t in day_tweets:
        kind = classify_tweet(t)
        classified.append((t, kind))

    # Sort chronologically
    classified.sort(key=lambda x: x[0].get('created_at', ''))

    # Step 3: For replies, fetch upstream conversation chains
    print(f'Resolving reply chains...', file=sys.stderr)
    reply_chains = {}  # tweet_id -> [upstream tweets, oldest first]

    # Collect all referenced tweet IDs we need
    needed_ids = set()
    for t, kind in classified:
        if kind in ('reply', 'reply+quote'):
            refs = t.get('referenced_tweets', [])
            for r in refs:
                if r['id'] not in all_known:
                    needed_ids.add(r['id'])
        if kind in ('quote', 'reply+quote'):
            refs = t.get('referenced_tweets', [])
            for r in refs:
                if r['type'] == 'quoted' and r['id'] not in all_known:
                    needed_ids.add(r['id'])

    # Batch fetch what we can
    if needed_ids:
        needed_list = list(needed_ids)
        for i in range(0, len(needed_list), 100):
            batch = needed_list[i:i+100]
            tweets, batch_includes = fetch_tweets_batch(batch)
            batch_users = {u['id']: u for u in batch_includes.get('users', [])}
            users_by_id.update(batch_users)
            batch_media = {m['media_key']: m for m in batch_includes.get('media', [])}
            media_by_key.update(batch_media)
            for bt in tweets:
                if bt.get('author_id') and bt['author_id'] in users_by_id:
                    bt['_author'] = users_by_id[bt['author_id']]
                bt['_media'] = [batch_media[k] for k in bt.get('attachments', {}).get('media_keys', []) if k in batch_media]
                all_known[bt['id']] = bt
            for bt in batch_includes.get('tweets', []):
                if bt['id'] not in all_known:
                    if bt.get('author_id') and bt['author_id'] in users_by_id:
                        bt['_author'] = users_by_id[bt['author_id']]
                    all_known[bt['id']] = bt
            print(f'  Batch fetched {len(tweets)} context tweets', file=sys.stderr)

    # Now walk reply chains
    for t, kind in classified:
        if kind in ('reply', 'reply+quote'):
            chain = fetch_conversation_upstream(t, all_known)
            if chain:
                reply_chains[t['id']] = chain

    # Step 4: Group by conversation thread
    # Group replies into conversations, keep originals/quotes/RTs standalone
    conversations = []  # list of (group_type, tweets_in_order)
    seen = set()

    # Group by conversation_id
    conv_groups = defaultdict(list)
    for t, kind in classified:
        conv_id = t.get('conversation_id', t['id'])
        conv_groups[conv_id].append((t, kind))

    for conv_id, group in conv_groups.items():
        if len(group) == 1:
            t, kind = group[0]
            conversations.append(('single', kind, [t]))
        else:
            # Multiple tweets in same conversation — it's a thread or conversation
            tweets_sorted = [t for t, k in sorted(group, key=lambda x: x[0].get('created_at', ''))]
            conversations.append(('thread', 'thread', tweets_sorted))

    # Sort conversations by first tweet time
    conversations.sort(key=lambda x: x[2][0].get('created_at', ''))

    # Step 5: Format output
    lines = []
    lines.append(f'# Daily Digest: @{config.account.username} — {date_str}')
    lines.append('')

    # Summary
    kinds = defaultdict(int)
    for t, kind in classified:
        kinds[kind] += 1

    lines.append(f'**{len(day_tweets)} tweets** on this day:')
    for k in ['original', 'reply', 'quote', 'reply+quote', 'retweet']:
        if kinds[k] > 0:
            lines.append(f'  {kinds[k]} {k}')
    lines.append('')
    lines.append('---')
    lines.append('')

    # Render each conversation/standalone tweet
    deferred_rts = []  # collect RTs for compact section at end
    entry_num = 0
    for group_type, kind, tweets in conversations:
        entry_num += 1
        first = tweets[0]
        timestamp = first.get('created_at', '')[:19].replace('T', ' ')

        if group_type == 'thread' and len(tweets) > 1:
            lines.append(f'## [{entry_num}] Thread — {timestamp}')
            lines.append('')

            # Show upstream context once (from the first reply's chain),
            # excluding tweets that are part of this thread
            thread_ids = {t['id'] for t in tweets}
            context_shown = set()
            first_reply = next((t for t in tweets if t['id'] in reply_chains), None)
            if first_reply and first_reply['id'] in reply_chains:
                external_context = [u for u in reply_chains[first_reply['id']] if u['id'] not in thread_ids]
                if external_context:
                    lines.append('Context:')
                    lines.append('')
                    for upstream in external_context:
                        u_author = format_author(upstream, users_by_id)
                        u_text = get_text(upstream)
                        u_time = upstream.get('created_at', '')[:19].replace('T', ' ')
                        u_metrics = format_metrics(upstream)
                        lines.append(f'  ┌ {u_author} ({u_time}) [{u_metrics}]')
                        lines.append(f'  │ https://x.com/{upstream.get("_author", {}).get("username", "i")}/status/{upstream["id"]}')
                        for text_line in u_text.split('\n'):
                            lines.append(f'  │ {text_line}')
                        u_media = format_media(upstream, media_by_key)
                        if u_media:
                            for ml in u_media.split('\n'):
                                lines.append(f'  │ {ml}')
                        lines.append(f'  └')
                        lines.append('')
                        context_shown.add(upstream['id'])

            # Render author's messages in the thread
            for t in tweets:
                t_kind = classify_tweet(t)
                t_time = t.get('created_at', '')[:19].replace('T', ' ')

                # If this reply has upstream context not yet shown
                if t['id'] in reply_chains:
                    new_context = [u for u in reply_chains[t['id']]
                                   if u['id'] not in thread_ids and u['id'] not in context_shown]
                    if new_context:
                        lines.append('  (additional context:)')
                        for upstream in new_context:
                            u_author = format_author(upstream, users_by_id)
                            u_text = get_text(upstream)
                            u_time = upstream.get('created_at', '')[:19].replace('T', ' ')
                            lines.append(f'  ┌ {u_author} ({u_time})')
                            for text_line in u_text.split('\n'):
                                lines.append(f'  │ {text_line}')
                            lines.append(f'  └')
                            lines.append('')
                            context_shown.add(upstream['id'])

                lines.append(f'**@{config.account.username}** ({t_time}) [{t_kind}]')
                lines.append(config.tweet_url(t["id"]))
                lines.append('')

                text = get_text(t)
                for text_line in text.split('\n'):
                    lines.append(f'  {text_line}')

                media = format_media(t, media_by_key)
                if media:
                    lines.append('')
                    lines.append(media)

                lines.append('')
                lines.append(f'  [{format_metrics(t)}]')
                lines.append('')

            lines.append('---')
            lines.append('')

        elif kind == 'retweet':
            t = first
            refs = t.get('referenced_tweets', [])
            rt_id = next((r['id'] for r in refs if r['type'] == 'retweeted'), None)
            rt_tweet = all_known.get(rt_id) if rt_id else None

            if compact_rts:
                # Defer to compact section at end
                deferred_rts.append((timestamp, rt_tweet, rt_id))
                entry_num -= 1  # don't count RTs in main numbering
                continue

            lines.append(f'## [{entry_num}] Retweet — {timestamp}')
            lines.append('')

            if rt_tweet:
                rt_author = format_author(rt_tweet, users_by_id)
                rt_text = get_text(rt_tweet)
                lines.append(f'RT of {rt_author}:')
                lines.append(f'https://x.com/{rt_tweet.get("_author", {}).get("username", "i")}/status/{rt_id}')
                lines.append('')
                for text_line in rt_text.split('\n'):
                    lines.append(f'  {text_line}')
                media = format_media(rt_tweet, media_by_key)
                if media:
                    lines.append('')
                    lines.append(media)
                lines.append('')
                lines.append(f'  [{format_metrics(rt_tweet)}]')
            else:
                lines.append(f'RT of tweet {rt_id} (not available)')

            lines.append('')
            lines.append('---')
            lines.append('')

        else:
            # Single original, reply, quote, or reply+quote
            t = first
            author = format_author(t, users_by_id)

            label = kind.capitalize()
            lines.append(f'## [{entry_num}] {label} — {timestamp}')
            lines.append(config.tweet_url(t["id"]))
            lines.append('')

            # Show upstream context for replies
            if t['id'] in reply_chains:
                lines.append('Reply chain context:')
                lines.append('')
                for upstream in reply_chains[t['id']]:
                    u_author = format_author(upstream, users_by_id)
                    u_text = get_text(upstream)
                    u_time = upstream.get('created_at', '')[:19].replace('T', ' ')
                    u_metrics = format_metrics(upstream)
                    lines.append(f'  ┌ {u_author} ({u_time}) [{u_metrics}]')
                    lines.append(f'  │ https://x.com/{upstream.get("_author", {}).get("username", "i")}/status/{upstream["id"]}')
                    for text_line in u_text.split('\n'):
                        lines.append(f'  │ {text_line}')
                    u_media = format_media(upstream, media_by_key)
                    if u_media:
                        for ml in u_media.split('\n'):
                            lines.append(f'  │ {ml}')
                    lines.append(f'  └')
                    lines.append('')
                lines.append(f'@{config.account.username} replies:')
                lines.append('')

            # Show quoted tweet for quote tweets
            if kind in ('quote', 'reply+quote'):
                refs = t.get('referenced_tweets', [])
                quoted_id = next((r['id'] for r in refs if r['type'] == 'quoted'), None)
                quoted = all_known.get(quoted_id) if quoted_id else None
                if quoted:
                    q_author = format_author(quoted, users_by_id)
                    q_text = get_text(quoted)
                    q_time = quoted.get('created_at', '')[:19].replace('T', ' ')
                    lines.append(f'  Quoting {q_author} ({q_time}):')
                    lines.append(f'  https://x.com/{quoted.get("_author", {}).get("username", "i")}/status/{quoted_id}')
                    for text_line in q_text.split('\n'):
                        lines.append(f'    {text_line}')
                    q_media = format_media(quoted, media_by_key)
                    if q_media:
                        for ml in q_media.split('\n'):
                            lines.append(f'    {ml}')
                    lines.append('')

            text = get_text(t)
            for text_line in text.split('\n'):
                lines.append(f'  {text_line}')

            media = format_media(t, media_by_key)
            if media:
                lines.append('')
                lines.append(media)

            lines.append('')
            lines.append(f'  [{format_metrics(t)}]')
            lines.append('')
            lines.append('---')
            lines.append('')

    # Compact RT section at end
    if deferred_rts:
        lines.append(f'# Retweets ({len(deferred_rts)})')
        lines.append('')
        lines.append('Amplified on this day, listed chronologically:')
        lines.append('')
        for rt_time, rt_tweet, rt_id in deferred_rts:
            if rt_tweet:
                rt_author = format_author(rt_tweet, users_by_id)
                rt_text = get_text(rt_tweet).replace('\n', ' ')
                if len(rt_text) > 200:
                    rt_text = rt_text[:200] + '...'
                has_img = '🖼' if rt_tweet.get('attachments', {}).get('media_keys') else ''
                rt_metrics = format_metrics(rt_tweet)
                lines.append(f'- **{rt_time[11:]}** RT {rt_author}: {rt_text} {has_img}'.rstrip())
                lines.append(f'  https://x.com/{rt_tweet.get("_author", {}).get("username", "i")}/status/{rt_id} [{rt_metrics}]')
            else:
                lines.append(f'- **{rt_time[11:]}** RT of unavailable tweet {rt_id}')
            lines.append('')

    output = '\n'.join(lines)

    if output_path:
        Path(output_path).write_text(output)
        print(f'Wrote digest to {output_path} ({len(output):,} chars)', file=sys.stderr)
    else:
        print(output)

    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=f'Build daily digest for @{config.account.username}')
    parser.add_argument('date', help='Date in YYYY-MM-DD format')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--full-rts', action='store_true',
                        help='Show retweets inline (default: compact list at end)')
    args = parser.parse_args()

    build_digest(args.date, args.output, compact_rts=not args.full_rts)
