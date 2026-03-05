#!/usr/bin/env python3
"""
SQLite database for tweet archive.

Handles: import, full-text search, concept tagging, graph export.
"""

import sqlite3
import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple

import config as _cfg
DB_PATH = _cfg.db_path
FILTERED_FILE = Path(__file__).parent / "filtered_tweets.json"
IMAGES_DIR = Path(__file__).parent / "images"

def get_db(path: str = None, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection.

    read_only=False: writable (for admin/local scripts). Sets WAL mode.
    read_only=True:  read-only, falls back to immutable if WAL sidecar files
                     can't be created (e.g. Railway's read-only volume).
    """
    db_path = path or str(DB_PATH)
    if read_only:
        # Try read-only first; if WAL sidecar creation fails, use immutable.
        # mode=ro needs WAL sidecar files (-wal, -shm) which fail on read-only FS.
        try:
            uri = f"file:{db_path}?mode=ro"
            db = sqlite3.connect(uri, uri=True)
            db.execute("SELECT count(*) FROM sqlite_master")  # Triggers WAL access
        except sqlite3.OperationalError:
            uri = f"file:{db_path}?immutable=1"
            db = sqlite3.connect(uri, uri=True)
    else:
        db = sqlite3.connect(db_path)
        try:
            db.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass  # May fail if DB was opened elsewhere in WAL mode
    db.row_factory = sqlite3.Row
    if not read_only:
        db.execute("PRAGMA foreign_keys=ON")
    try:
        db.execute("PRAGMA cache_size=-65536")  # 64MB
        db.execute("PRAGMA mmap_size=268435456")  # 256MB
    except sqlite3.OperationalError:
        pass
    return db


def init_db(db: sqlite3.Connection):
    """Create all tables."""
    db.executescript("""
        CREATE TABLE IF NOT EXISTS tweets (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            timestamp TEXT,
            created_at TEXT,
            is_rt INTEGER DEFAULT 0,
            is_note INTEGER DEFAULT 0,
            in_reply_to_id TEXT,
            in_reply_to_user TEXT,
            quotes_tweet_id TEXT,
            thread_id TEXT,
            favorite_count INTEGER DEFAULT 0,
            retweet_count INTEGER DEFAULT 0,
            text_length INTEGER DEFAULT 0,
            has_media INTEGER DEFAULT 0,
            media_json TEXT,
            score INTEGER DEFAULT 0,
            score_reasons TEXT
        );

        CREATE TABLE IF NOT EXISTS transcriptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tweet_id TEXT NOT NULL REFERENCES tweets(id),
            image_index INTEGER NOT NULL,
            image_path TEXT,
            transcription TEXT,
            UNIQUE(tweet_id, image_index)
        );

        CREATE TABLE IF NOT EXISTS concepts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            description TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS tweet_concepts (
            tweet_id TEXT NOT NULL REFERENCES tweets(id),
            concept_id INTEGER NOT NULL REFERENCES concepts(id),
            PRIMARY KEY (tweet_id, concept_id)
        );

        CREATE INDEX IF NOT EXISTS idx_tweets_thread ON tweets(thread_id);
        CREATE INDEX IF NOT EXISTS idx_tweets_timestamp ON tweets(timestamp);
        CREATE INDEX IF NOT EXISTS idx_tweets_score ON tweets(score DESC);
        CREATE INDEX IF NOT EXISTS idx_tweets_quotes ON tweets(quotes_tweet_id);
        CREATE INDEX IF NOT EXISTS idx_transcriptions_tweet ON transcriptions(tweet_id);
        CREATE INDEX IF NOT EXISTS idx_tweet_concepts_concept ON tweet_concepts(concept_id);
        CREATE INDEX IF NOT EXISTS idx_tweet_concepts_tweet ON tweet_concepts(tweet_id);

        CREATE TABLE IF NOT EXISTS tag_skips (
            tweet_id TEXT PRIMARY KEY REFERENCES tweets(id),
            reason TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );

        -- Embeddings for semantic search and concept positioning
        -- Component-based: each tweet can have multiple embeddings (text, transcript, quoted)
        CREATE TABLE IF NOT EXISTS embeddings (
            tweet_id TEXT NOT NULL REFERENCES tweets(id),
            component TEXT NOT NULL,  -- 'text', 'transcript', 'quoted', 'combined' (legacy)
            vector BLOB NOT NULL,  -- float32 array as bytes
            model TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now')),
            PRIMARY KEY (tweet_id, component)
        );
        CREATE INDEX IF NOT EXISTS idx_embeddings_component ON embeddings(component);

        CREATE TABLE IF NOT EXISTS concept_embeddings (
            concept_id INTEGER PRIMARY KEY REFERENCES concepts(id),
            vector BLOB NOT NULL,  -- centroid of tweet embeddings
            x REAL,  -- 3D position from UMAP
            y REAL,
            z REAL,
            model TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        );

        -- HDBSCAN tweet clusters (emergent patterns in embedding space)
        CREATE TABLE IF NOT EXISTS tweet_clusters (
            tweet_id TEXT PRIMARY KEY REFERENCES tweets(id),
            cluster_id INTEGER NOT NULL,  -- -1 = noise
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS cluster_meta (
            cluster_id INTEGER PRIMARY KEY,
            size INTEGER NOT NULL,
            x REAL,  -- 3D centroid position
            y REAL,
            z REAL,
            top_concepts TEXT,  -- JSON array of top concept names
            sample_text TEXT,   -- Representative tweet text
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_tweet_clusters ON tweet_clusters(cluster_id);

        -- Curator edits: non-destructive overlay for tag curation
        CREATE TABLE IF NOT EXISTS curator_edits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tweet_id TEXT NOT NULL,
            action TEXT NOT NULL,
            target TEXT NOT NULL,
            status TEXT DEFAULT 'pending',
            curator_ip TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            resolved_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_curator_edits_status ON curator_edits(status);
        CREATE INDEX IF NOT EXISTS idx_curator_edits_tweet ON curator_edits(tweet_id);
    """)

    # Full-text search across tweets and transcriptions
    db.executescript("""
        CREATE VIRTUAL TABLE IF NOT EXISTS tweets_fts USING fts5(
            id UNINDEXED,
            text,
            content=tweets,
            content_rowid=rowid
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS transcriptions_fts USING fts5(
            tweet_id UNINDEXED,
            transcription,
            content=transcriptions,
            content_rowid=rowid
        );
    """)

    db.commit()


def migrate_embeddings_to_components(db: sqlite3.Connection):
    """Migrate old single-embedding table to component-based schema.

    Existing embeddings become component='combined' (legacy).
    Safe to run multiple times - checks schema first.
    """
    # Check current schema
    cols = [r[1] for r in db.execute("PRAGMA table_info(embeddings)").fetchall()]

    if 'component' in cols:
        print("Embeddings table already has component column, skipping migration.")
        return

    print("Migrating embeddings table to component-based schema...")

    # Count existing embeddings
    count = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    print(f"  Found {count} existing embeddings")

    # Rename old table
    db.execute("ALTER TABLE embeddings RENAME TO embeddings_legacy")

    # Create new table with component column
    db.execute("""
        CREATE TABLE embeddings (
            tweet_id TEXT NOT NULL REFERENCES tweets(id),
            component TEXT NOT NULL,
            vector BLOB NOT NULL,
            model TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now')),
            PRIMARY KEY (tweet_id, component)
        )
    """)
    db.execute("CREATE INDEX idx_embeddings_component ON embeddings(component)")

    # Migrate existing embeddings as 'combined'
    db.execute("""
        INSERT INTO embeddings (tweet_id, component, vector, model, created_at)
        SELECT tweet_id, 'combined', vector, model, created_at FROM embeddings_legacy
    """)

    db.commit()
    print(f"  Migrated {count} embeddings as component='combined'")
    print("  Legacy table preserved as embeddings_legacy (can be dropped later)")


def import_tweets(db: sqlite3.Connection, json_path: str = None):
    """Import filtered tweets from JSON into the database."""
    path = json_path or str(FILTERED_FILE)
    with open(path, 'r') as f:
        tweets = json.load(f)

    print(f"Importing {len(tweets)} tweets...")

    # Build thread mapping
    thread_map = {}
    tweet_lookup = {t['id']: t for t in tweets}

    def find_root(tid, visited=None):
        if visited is None:
            visited = set()
        if tid in visited:
            return tid
        visited.add(tid)
        t = tweet_lookup.get(tid)
        if not t:
            return tid
        parent = t.get('in_reply_to_id', '')
        if not parent or parent not in tweet_lookup:
            return tid
        return find_root(parent, visited)

    for t in tweets:
        thread_map[t['id']] = find_root(t['id'])

    count = 0
    for t in tweets:
        db.execute("""
            INSERT OR REPLACE INTO tweets
            (id, text, timestamp, created_at, is_rt, is_note,
             in_reply_to_id, in_reply_to_user, thread_id,
             favorite_count, retweet_count, text_length,
             has_media, media_json, score, score_reasons)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            t['id'], t['text'], t.get('timestamp', ''), t.get('created_at', ''),
            int(t.get('is_rt', False)), int(t.get('is_note', False)),
            t.get('in_reply_to_id', ''), t.get('in_reply_to_user', ''),
            thread_map.get(t['id'], t['id']),
            t.get('favorite_count', 0), t.get('retweet_count', 0),
            t.get('text_length', len(t.get('text', ''))),
            int(t.get('has_media', False)),
            json.dumps(t.get('media', [])),
            t.get('score', 0),
            ','.join(t.get('score_reasons', []))
        ))
        count += 1

    db.commit()

    # Rebuild FTS index
    db.execute("INSERT INTO tweets_fts(tweets_fts) VALUES('rebuild')")
    db.commit()

    print(f"  Imported {count} tweets")
    return count


def import_transcriptions(db: sqlite3.Connection, cache_path: str = None):
    """Import transcriptions from cache file."""
    path = cache_path or str(Path(__file__).parent / "transcription_cache.json")
    if not os.path.exists(path):
        print("  No transcription cache found.")
        return 0

    with open(path, 'r') as f:
        cache = json.load(f)

    # Get existing tweet IDs to avoid foreign key errors
    existing_tweets = set(r[0] for r in db.execute("SELECT id FROM tweets").fetchall())

    count = 0
    skipped = 0
    for image_path, transcription in cache.items():
        filename = os.path.basename(image_path)
        # Handle both regular images (id_0.jpg) and video thumbnails (id_0_thumb.jpg)
        basename = filename.split('.')[0]  # Remove extension
        if basename.endswith('_thumb'):
            basename = basename[:-6]  # Remove _thumb suffix
        parts = basename.rsplit('_', 1)
        if len(parts) != 2:
            continue
        tweet_id = parts[0]
        idx_str = parts[1]
        try:
            idx = int(idx_str)
        except ValueError:
            continue

        # Skip if tweet doesn't exist in database
        if tweet_id not in existing_tweets:
            skipped += 1
            continue

        db.execute("""
            INSERT OR REPLACE INTO transcriptions (tweet_id, image_index, image_path, transcription)
            VALUES (?, ?, ?, ?)
        """, (tweet_id, idx, image_path, transcription))
        count += 1

    db.commit()
    if skipped > 0:
        print(f"  Skipped {skipped} transcriptions (tweets not in database)")

    if count > 0:
        db.execute("INSERT INTO transcriptions_fts(transcriptions_fts) VALUES('rebuild')")
        db.commit()

    print(f"  Imported {count} transcriptions")
    return count


def compute_compound_length(db: sqlite3.Connection, only_missing: bool = True):
    """Compute compound_length for tweets.

    Formula: text_length + transcription_lengths + quoted_text_length + quoted_transcription_lengths

    Args:
        only_missing: If True, only compute for tweets where compound_length is NULL or 0.
                      If False, recompute for all tweets.
    """
    where = "WHERE (t.compound_length IS NULL OR t.compound_length = 0)" if only_missing else ""

    rows = db.execute(f"""
        SELECT t.id, t.text_length, t.quotes_tweet_id
        FROM tweets t
        {where}
    """).fetchall()

    if not rows:
        print("  All tweets already have compound_length")
        return 0

    # Batch-load transcription lengths
    trans_lengths = {}
    for r in db.execute("""
        SELECT tweet_id, SUM(LENGTH(transcription)) as total
        FROM transcriptions
        WHERE transcription IS NOT NULL
        GROUP BY tweet_id
    """).fetchall():
        trans_lengths[r[0]] = r[1]

    # Batch-load quoted tweet text lengths
    quoted_text_lengths = {}
    for r in db.execute("SELECT id, text_length FROM tweets").fetchall():
        quoted_text_lengths[r[0]] = r[1]

    count = 0
    for tweet_id, text_length, quotes_id in rows:
        cl = text_length or 0
        cl += trans_lengths.get(tweet_id, 0)
        if quotes_id:
            cl += quoted_text_lengths.get(quotes_id, 0)
            cl += trans_lengths.get(quotes_id, 0)

        db.execute("UPDATE tweets SET compound_length = ? WHERE id = ?", (cl, tweet_id))
        count += 1

    db.commit()
    print(f"  Computed compound_length for {count} tweets")

    # Show distribution
    for threshold in [0, 100, 200, 500, 1000, 2000]:
        n = db.execute("SELECT COUNT(*) FROM tweets WHERE compound_length >= ?", (threshold,)).fetchone()[0]
        print(f"    >= {threshold}: {n}")

    return count


# === Search ===

def sanitize_fts_query(query: str) -> str:
    """Sanitize a query string for FTS5 MATCH.

    Wraps each term in double quotes to prevent FTS5 metacharacters
    (apostrophes, colons, parentheses, etc.) from causing syntax errors.
    Preserves user-intended phrase searches (already quoted terms).
    """
    import re
    # If the query is already a valid FTS5 expression with operators, try it as-is
    # Otherwise, quote individual terms to be safe
    # Split on whitespace, but keep quoted phrases together
    tokens = re.findall(r'"[^"]*"|\S+', query)
    safe_tokens = []
    fts_operators = {'AND', 'OR', 'NOT', 'NEAR'}
    for token in tokens:
        if token.startswith('"') and token.endswith('"'):
            safe_tokens.append(token)  # already quoted
        elif token.upper() in fts_operators:
            safe_tokens.append(token)  # FTS5 operator
        else:
            # Quote the term to escape metacharacters
            escaped = token.replace('"', '""')
            safe_tokens.append(f'"{escaped}"')
    return ' '.join(safe_tokens)


def search(db: sqlite3.Connection, query: str, limit: int = 50, exclude_retweets: bool = True) -> List[dict]:
    """Full-text search across tweet text and transcriptions."""
    results = []
    seen = set()

    rt_filter = "AND t.is_retweet = 0 AND COALESCE(t.is_external, 0) = 0" if exclude_retweets else ""
    safe_query = sanitize_fts_query(query)

    # Search tweet text
    try:
        rows = db.execute(f"""
            SELECT t.* FROM tweets_fts f
            JOIN tweets t ON t.rowid = f.rowid
            WHERE tweets_fts MATCH ? {rt_filter}
            ORDER BY t.score DESC
            LIMIT ?
        """, (safe_query, limit)).fetchall()
    except Exception:
        rows = []

    for r in rows:
        if r['id'] not in seen:
            seen.add(r['id'])
            results.append(dict(r))

    # Search transcriptions
    try:
        rows = db.execute(f"""
            SELECT DISTINCT t.* FROM transcriptions_fts f
            JOIN transcriptions tr ON tr.rowid = f.rowid
            JOIN tweets t ON t.id = tr.tweet_id
            WHERE transcriptions_fts MATCH ? {rt_filter}
            ORDER BY t.score DESC
            LIMIT ?
        """, (safe_query, limit)).fetchall()
    except Exception:
        rows = []

    for r in rows:
        if r['id'] not in seen:
            seen.add(r['id'])
            results.append(dict(r))

    return results[:limit]


def get_tweet(db: sqlite3.Connection, tweet_id: str) -> Optional[dict]:
    """Get a tweet with its transcriptions, concepts, and model tags."""
    row = db.execute("SELECT * FROM tweets WHERE id = ?", (tweet_id,)).fetchone()
    if not row:
        return None
    result = dict(row)
    trans = db.execute(
        "SELECT * FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
        (tweet_id,)
    ).fetchall()
    result['transcriptions'] = [dict(t) for t in trans]
    tags = get_tweet_tags(db, tweet_id)
    # Keep 'concepts' as list of dicts for backwards compat
    result['concepts'] = [{'name': n} for n in tags['concepts']]
    result['models'] = tags['models']
    return result


def get_thread(db: sqlite3.Connection, thread_id: str) -> List[dict]:
    """Get all tweets in a thread, ordered chronologically."""
    rows = db.execute("""
        SELECT * FROM tweets WHERE thread_id = ? ORDER BY timestamp
    """, (thread_id,)).fetchall()
    results = []
    for r in rows:
        t = dict(r)
        trans = db.execute(
            "SELECT * FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
            (r['id'],)
        ).fetchall()
        t['transcriptions'] = [dict(tr) for tr in trans]
        results.append(t)
    return results


# === Tags (unified concepts + models) ===

_model_names_cache = None
_model_names_cache_time = 0

def get_model_names(db: sqlite3.Connection) -> set:
    """Get set of all model names from tweet_models (for filtering concepts).
    Cached for 5 minutes since model tags change only during pipeline runs."""
    global _model_names_cache, _model_names_cache_time
    import time
    now = time.monotonic()
    if _model_names_cache is not None and now - _model_names_cache_time < 300:
        return _model_names_cache
    try:
        rows = db.execute("""
            SELECT DISTINCT model_name FROM tweet_models
            WHERE model_name NOT IN ('_none', '_error')
        """).fetchall()
        _model_names_cache = {r['model_name'] for r in rows}
        _model_names_cache_time = now
        return _model_names_cache
    except Exception:
        return set()


def get_tweet_tags(db: sqlite3.Connection, tweet_id: str) -> dict:
    """Get all tags for a tweet: concepts (v1 union v2, minus model names) + model tags.

    Returns {'concepts': [name, ...], 'models': [name, ...]}
    """
    model_names = get_model_names(db)

    # Concepts: union of v1 and v2, excluding model names
    concept_rows = db.execute("""
        SELECT DISTINCT c.name FROM concepts c
        JOIN tweet_concepts tc ON tc.concept_id = c.id
        WHERE tc.tweet_id = ?
        UNION
        SELECT DISTINCT c.name FROM concepts c
        JOIN tweet_concepts_v2 tv ON tv.concept_id = c.id
        WHERE tv.tweet_id = ? AND tv.concept_id > 0
    """, (tweet_id, tweet_id)).fetchall()
    concepts = [r['name'] for r in concept_rows if r['name'] not in model_names]

    # Model tags
    model_rows = db.execute("""
        SELECT model_name FROM tweet_models
        WHERE tweet_id = ? AND model_name NOT IN ('_none', '_error')
    """, (tweet_id,)).fetchall()
    models = [r['model_name'] for r in model_rows]

    return {'concepts': sorted(concepts), 'models': sorted(models)}


# === Concepts ===

def add_concept(db: sqlite3.Connection, name: str, description: str = '') -> int:
    """Create a concept. Returns its id."""
    db.execute(
        "INSERT OR IGNORE INTO concepts (name, description) VALUES (?, ?)",
        (name, description)
    )
    db.commit()
    row = db.execute("SELECT id FROM concepts WHERE name = ?", (name,)).fetchone()
    return row['id']


def tag_tweet(db: sqlite3.Connection, tweet_id: str, concept_name: str):
    """Tag a tweet with a concept (creates concept if needed)."""
    concept_id = add_concept(db, concept_name)
    db.execute(
        "INSERT OR IGNORE INTO tweet_concepts (tweet_id, concept_id) VALUES (?, ?)",
        (tweet_id, concept_id)
    )
    db.commit()


def tag_thread(db: sqlite3.Connection, thread_id: str, concept_name: str):
    """Tag all tweets in a thread with a concept."""
    concept_id = add_concept(db, concept_name)
    tweet_ids = db.execute(
        "SELECT id FROM tweets WHERE thread_id = ?", (thread_id,)
    ).fetchall()
    for row in tweet_ids:
        db.execute(
            "INSERT OR IGNORE INTO tweet_concepts (tweet_id, concept_id) VALUES (?, ?)",
            (row['id'], concept_id)
        )
    db.commit()


def untag_tweet(db: sqlite3.Connection, tweet_id: str, concept_name: str):
    """Remove a concept tag from a tweet."""
    row = db.execute("SELECT id FROM concepts WHERE name = ?", (concept_name,)).fetchone()
    if row:
        db.execute(
            "DELETE FROM tweet_concepts WHERE tweet_id = ? AND concept_id = ?",
            (tweet_id, row['id'])
        )
        db.commit()


# === Curator edits ===

def create_curator_edit(db: sqlite3.Connection, tweet_id: str, action: str,
                        target: str, curator_ip: str = '') -> int:
    """Create a pending curator edit. Returns the edit id."""
    # Check for duplicate pending edit
    existing = db.execute(
        "SELECT id FROM curator_edits WHERE tweet_id = ? AND action = ? AND target = ? AND status = 'pending'",
        (tweet_id, action, target)
    ).fetchone()
    if existing:
        return existing['id']

    cursor = db.execute(
        "INSERT INTO curator_edits (tweet_id, action, target, curator_ip) VALUES (?, ?, ?, ?)",
        (tweet_id, action, target, curator_ip)
    )
    db.commit()
    return cursor.lastrowid


def get_pending_edits(db: sqlite3.Connection, tweet_id: str = None) -> List[dict]:
    """Get pending curator edits, optionally filtered by tweet."""
    if tweet_id:
        rows = db.execute(
            "SELECT * FROM curator_edits WHERE status = 'pending' AND tweet_id = ? ORDER BY created_at DESC",
            (tweet_id,)
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT * FROM curator_edits WHERE status = 'pending' ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_pending_removals(db: sqlite3.Connection) -> dict:
    """Get all pending removals as {tweet_id: {'concepts': set(), 'models': set()}}.

    Efficient for filtering in format_tweet() — load once, look up per tweet.
    """
    rows = db.execute(
        "SELECT tweet_id, action, target FROM curator_edits WHERE status = 'pending'"
    ).fetchall()
    result = {}
    for r in rows:
        tid = r['tweet_id']
        if tid not in result:
            result[tid] = {'concepts': set(), 'models': set()}
        if r['action'] == 'remove_concept':
            result[tid]['concepts'].add(r['target'])
        elif r['action'] == 'remove_model':
            result[tid]['models'].add(r['target'])
    return result


def resolve_curator_edit(db: sqlite3.Connection, edit_id: int, status: str):
    """Mark a curator edit as merged or dismissed."""
    db.execute(
        "UPDATE curator_edits SET status = ?, resolved_at = datetime('now') WHERE id = ?",
        (status, edit_id)
    )
    db.commit()


def merge_curator_edit(db: sqlite3.Connection, edit_id: int):
    """Merge a curator edit: execute the actual DB change and mark as merged."""
    edit = db.execute("SELECT * FROM curator_edits WHERE id = ?", (edit_id,)).fetchone()
    if not edit or edit['status'] != 'pending':
        return False

    if edit['action'] == 'remove_concept':
        concept_row = db.execute(
            "SELECT id FROM concepts WHERE name = ?", (edit['target'],)
        ).fetchone()
        if concept_row:
            cid = concept_row['id']
            db.execute("DELETE FROM tweet_concepts WHERE tweet_id = ? AND concept_id = ?",
                       (edit['tweet_id'], cid))
            db.execute("DELETE FROM tweet_concepts_v2 WHERE tweet_id = ? AND concept_id = ?",
                       (edit['tweet_id'], cid))
    elif edit['action'] == 'remove_model':
        db.execute("DELETE FROM tweet_models WHERE tweet_id = ? AND model_name = ?",
                   (edit['tweet_id'], edit['target']))

    db.execute(
        "UPDATE curator_edits SET status = 'merged', resolved_at = datetime('now') WHERE id = ?",
        (edit_id,)
    )
    db.commit()
    return True


def list_concepts(db: sqlite3.Connection, exclude_retweets: bool = True) -> List[dict]:
    """List all concepts with tweet counts."""
    if exclude_retweets:
        rows = db.execute("""
            SELECT c.id, c.name, c.description, COUNT(t.id) as tweet_count
            FROM concepts c
            LEFT JOIN tweet_concepts tc ON tc.concept_id = c.id
            LEFT JOIN tweets t ON t.id = tc.tweet_id AND t.is_retweet = 0
            GROUP BY c.id
            ORDER BY tweet_count DESC
        """).fetchall()
    else:
        rows = db.execute("""
            SELECT c.id, c.name, c.description, COUNT(tc.tweet_id) as tweet_count
            FROM concepts c
            LEFT JOIN tweet_concepts tc ON tc.concept_id = c.id
            GROUP BY c.id
            ORDER BY tweet_count DESC
        """).fetchall()
    return [dict(r) for r in rows]


def resolve_model_aliases(db: sqlite3.Connection, name: str) -> List[str]:
    """Resolve a model name to all its aliases (including itself) via concept_alts."""
    names = [name]
    # If name is a canonical, find all alts that point to it
    alt_rows = db.execute(
        "SELECT alt_name FROM concept_alts WHERE canonical_name = ?", (name,)
    ).fetchall()
    names.extend(r['alt_name'] for r in alt_rows)
    # If name is an alt, resolve to canonical and get all sibling alts
    canon_row = db.execute(
        "SELECT canonical_name FROM concept_alts WHERE alt_name = ?", (name,)
    ).fetchone()
    if canon_row:
        canonical = canon_row['canonical_name']
        if canonical not in names:
            names.append(canonical)
        sibling_rows = db.execute(
            "SELECT alt_name FROM concept_alts WHERE canonical_name = ?", (canonical,)
        ).fetchall()
        for r in sibling_rows:
            if r['alt_name'] not in names:
                names.append(r['alt_name'])
    return names


def concept_tweet_count(db: sqlite3.Connection, concept_name: str, exclude_retweets: bool = True) -> int:
    """Count total tweets for a concept (unified v1+v2 + model tags), without LIMIT."""
    rt_filter = "AND t.is_retweet = 0 AND COALESCE(t.is_external, 0) = 0" if exclude_retweets else ""
    all_names = resolve_model_aliases(db, concept_name)
    placeholders = ','.join('?' * len(all_names))
    row = db.execute(f"""
        SELECT COUNT(DISTINCT t.id) FROM tweets t
        WHERE t.id IN (
            SELECT tc.tweet_id FROM tweet_concepts tc
            JOIN concepts c ON c.id = tc.concept_id
            WHERE c.name IN ({placeholders})
            UNION
            SELECT tv.tweet_id FROM tweet_concepts_v2 tv
            JOIN concepts c ON c.id = tv.concept_id
            WHERE c.name IN ({placeholders}) AND tv.concept_id > 0
            UNION
            SELECT tm.tweet_id FROM tweet_models tm
            WHERE tm.model_name IN ({placeholders})
        ) {rt_filter}
    """, (*all_names, *all_names, *all_names)).fetchone()
    return row[0]


def concept_tweets(db: sqlite3.Connection, concept_name: str, limit: int = 100, exclude_retweets: bool = True) -> List[dict]:
    """Get all tweets for a concept (unified v1+v2 tags) or model name (from tweet_models)."""
    rt_filter = "AND t.is_retweet = 0 AND COALESCE(t.is_external, 0) = 0" if exclude_retweets else ""

    # Resolve aliases for model name lookup
    all_names = resolve_model_aliases(db, concept_name)
    placeholders = ','.join('?' * len(all_names))

    # Union of v1 concepts, v2 concepts, and model tags
    rows = db.execute(f"""
        SELECT DISTINCT t.* FROM tweets t
        WHERE t.id IN (
            SELECT tc.tweet_id FROM tweet_concepts tc
            JOIN concepts c ON c.id = tc.concept_id
            WHERE c.name IN ({placeholders})
            UNION
            SELECT tv.tweet_id FROM tweet_concepts_v2 tv
            JOIN concepts c ON c.id = tv.concept_id
            WHERE c.name IN ({placeholders}) AND tv.concept_id > 0
            UNION
            SELECT tm.tweet_id FROM tweet_models tm
            WHERE tm.model_name IN ({placeholders})
        ) {rt_filter}
        ORDER BY t.timestamp
        LIMIT ?
    """, (*all_names, *all_names, *all_names, limit)).fetchall()
    return [dict(r) for r in rows]


# === Graph Export ===

def export_graph(db: sqlite3.Connection) -> dict:
    """
    Export concept co-occurrence graph as JSON for 3d-force-graph.

    Nodes = concepts + model names (sized by tweet count)
    Edges = co-occurrence (weighted by shared tweets/threads)

    Model names are treated as graph nodes just like concepts.
    Their tweet associations come from tweet_models instead of tweet_concepts.
    """
    from collections import defaultdict

    model_name_set = get_model_names(db)

    # --- Build unified tweet→concept_id associations ---
    # This combines: v1 concepts + v2 concepts + model tags (mapped to concept IDs)

    # Ensure all canonical model names have concept entries
    model_concept_ids = {}  # model_name -> concept_id
    for name in sorted(model_name_set):
        row = db.execute("SELECT id FROM concepts WHERE name = ?", (name,)).fetchone()
        if row:
            model_concept_ids[name] = row['id']
        else:
            db.execute("INSERT OR IGNORE INTO concepts (name, description) VALUES (?, '')", (name,))
            db.commit()
            row = db.execute("SELECT id FROM concepts WHERE name = ?", (name,)).fetchone()
            model_concept_ids[name] = row['id']

    # Build tweet -> set of concept_ids (unified)
    tweet_tags = defaultdict(set)  # tweet_id -> {concept_id, ...}

    # V1 concepts (excluding model names — those come from tweet_models)
    for r in db.execute("""
        SELECT tc.tweet_id, tc.concept_id, c.name FROM tweet_concepts tc
        JOIN concepts c ON c.id = tc.concept_id
        JOIN tweets t ON t.id = tc.tweet_id AND t.is_retweet = 0
    """).fetchall():
        if r['name'] not in model_name_set:
            tweet_tags[r['tweet_id']].add(r['concept_id'])

    # V2 concepts
    try:
        for r in db.execute("""
            SELECT tv.tweet_id, tv.concept_id, c.name FROM tweet_concepts_v2 tv
            JOIN concepts c ON c.id = tv.concept_id
            JOIN tweets t ON t.id = tv.tweet_id AND t.is_retweet = 0
            WHERE tv.concept_id > 0
        """).fetchall():
            if r['name'] not in model_name_set:
                tweet_tags[r['tweet_id']].add(r['concept_id'])
    except Exception:
        pass

    # Model tags → mapped to concept IDs
    for r in db.execute("""
        SELECT tm.tweet_id, tm.model_name FROM tweet_models tm
        JOIN tweets t ON t.id = tm.tweet_id AND t.is_retweet = 0
        WHERE tm.model_name NOT IN ('_none', '_error')
    """).fetchall():
        cid = model_concept_ids.get(r['model_name'])
        if cid:
            tweet_tags[r['tweet_id']].add(cid)

    # --- Compute node sizes (tweet counts per concept/model) ---
    concept_counts = defaultdict(int)
    for tweet_id, cids in tweet_tags.items():
        for cid in cids:
            concept_counts[cid] += 1

    # --- Compute co-occurrence from unified associations ---
    cooccurrence = defaultdict(float)

    # Direct tweet co-occurrence
    for tweet_id, cids in tweet_tags.items():
        cid_list = sorted(cids)
        for i in range(len(cid_list)):
            for j in range(i + 1, len(cid_list)):
                cooccurrence[(cid_list[i], cid_list[j])] += 1

    # Thread co-occurrence (concepts in same thread but different tweets)
    thread_tweets = defaultdict(set)  # thread_id -> {tweet_id, ...}
    for r in db.execute("""
        SELECT id, thread_id FROM tweets
        WHERE is_retweet = 0 AND thread_id != '' AND thread_id IS NOT NULL
    """).fetchall():
        if r['id'] in tweet_tags:
            thread_tweets[r['thread_id']].add(r['id'])

    for thread_id, tids in thread_tweets.items():
        if len(tids) < 2:
            continue
        # Collect all concept IDs across tweets in this thread
        thread_cids = defaultdict(set)  # concept_id -> set of tweet_ids
        for tid in tids:
            for cid in tweet_tags.get(tid, set()):
                thread_cids[cid].add(tid)
        # Cross-tweet co-occurrence (weighted less)
        cid_list = sorted(thread_cids.keys())
        for i in range(len(cid_list)):
            for j in range(i + 1, len(cid_list)):
                c1, c2 = cid_list[i], cid_list[j]
                # Only count cross-tweet pairs (not same-tweet, which is already counted above)
                cross = 0
                for t1 in thread_cids[c1]:
                    for t2 in thread_cids[c2]:
                        if t1 != t2:
                            cross += 1
                if cross > 0:
                    cooccurrence[(c1, c2)] += cross * 0.1  # thread co-occurrence weighted less

    # Fetch embedding coordinates for concepts (3D UMAP positions)
    coords = {}
    for row in db.execute("SELECT concept_id, x, y, z FROM concept_embeddings WHERE x IS NOT NULL"):
        coords[row['concept_id']] = (row['x'], row['y'], row['z'])

    # Build concept info lookup
    all_concepts = {r['id']: dict(r) for r in db.execute("SELECT id, name, description FROM concepts").fetchall()}

    # Build graph JSON — filter to nodes with 3+ tweets (unified V1+V2+models count)
    included_ids = set()
    nodes = []
    for cid, count in concept_counts.items():
        if count >= 3 and cid in all_concepts:
            c = all_concepts[cid]
            node = {
                "id": cid,
                "name": c['name'],
                "description": c['description'] or '',
                "size": count,
            }
            if cid in coords:
                node['fx'] = coords[cid][0]
                node['fy'] = coords[cid][1]
                node['fz'] = coords[cid][2]
            nodes.append(node)
            included_ids.add(cid)

    links = []
    for (c1, c2), weight in cooccurrence.items():
        if weight >= 2 and c1 in included_ids and c2 in included_ids:
            links.append({
                "source": c1,
                "target": c2,
                "weight": round(weight, 2),
            })

    # Compute Louvain communities for clustering
    try:
        import networkx as nx
        from networkx.algorithms.community import louvain_communities

        G = nx.Graph()
        node_id_to_idx = {n['id']: i for i, n in enumerate(nodes)}
        for n in nodes:
            G.add_node(n['id'])
        for link in links:
            G.add_edge(link['source'], link['target'], weight=link['weight'])

        communities = louvain_communities(G, weight='weight', resolution=2.0, seed=42)
        for cluster_idx, community in enumerate(communities):
            for node_id in community:
                if node_id in node_id_to_idx:
                    nodes[node_id_to_idx[node_id]]['cluster'] = cluster_idx

        print(f"  Computed {len(communities)} clusters via Louvain")
    except ImportError:
        print("  Warning: networkx not available, skipping cluster computation")

    # Compact tweet index for client-side graph filtering
    # Uses unified tags: concepts (v1 union v2, minus model names) + model tags
    from collections import defaultdict
    model_name_set = get_model_names(db)

    tweet_concepts_map = defaultdict(set)
    tweet_models_map = defaultdict(list)

    # V1 concepts (minus model names)
    for r in db.execute("""
        SELECT tc.tweet_id, c.name FROM tweet_concepts tc
        JOIN concepts c ON c.id = tc.concept_id
    """).fetchall():
        if r['name'] not in model_name_set:
            tweet_concepts_map[r['tweet_id']].add(r['name'])

    # V2 concepts
    try:
        for r in db.execute("""
            SELECT tv.tweet_id, c.name FROM tweet_concepts_v2 tv
            JOIN concepts c ON c.id = tv.concept_id
            WHERE tv.concept_id > 0
        """).fetchall():
            if r['name'] not in model_name_set:
                tweet_concepts_map[r['tweet_id']].add(r['name'])
    except Exception:
        pass  # v2 table may not exist yet

    # Model tags
    try:
        for r in db.execute("""
            SELECT tweet_id, model_name FROM tweet_models
            WHERE model_name NOT IN ('_none', '_error')
        """).fetchall():
            tweet_models_map[r['tweet_id']].append(r['model_name'])
    except Exception:
        pass

    # All tweet IDs that have any tag
    tagged_ids = set(tweet_concepts_map.keys()) | set(tweet_models_map.keys())

    tweet_index = []
    for t in db.execute("""
        SELECT DISTINCT t.id, t.timestamp, t.is_rt, t.in_reply_to_id, t.quotes_tweet_id, t.is_note, t.has_media
        FROM tweets t
        WHERE t.is_retweet = 0
    """).fetchall():
        if t['id'] not in tagged_ids:
            continue
        tweet_index.append({
            'y': int((t['timestamp'] or '2020')[:4]),
            'rt': t['is_rt'] or 0,
            'rp': 1 if t['in_reply_to_id'] else 0,
            'qt': 1 if t['quotes_tweet_id'] else 0,
            'nt': t['is_note'] or 0,
            'im': t['has_media'] or 0,
            'c': sorted(tweet_concepts_map.get(t['id'], set())),
            'm': tweet_models_map.get(t['id'], []),
        })

    return {"nodes": nodes, "links": links, "tweets": tweet_index}


def export_graph_json(db: sqlite3.Connection, path: str = None):
    """Export graph to JSON file + per-concept tweet files."""
    graph = export_graph(db)
    out_path = path or str(Path(__file__).parent / "graph_data.json")
    with open(out_path, 'w') as f:
        json.dump(graph, f, indent=2)
    print(f"Graph exported: {len(graph['nodes'])} nodes, {len(graph['links'])} links -> {out_path}")

    # Export per-concept tweet files for the viewer panel
    concept_dir = Path(__file__).parent / "concept_tweets"
    concept_dir.mkdir(exist_ok=True)
    for node in graph['nodes']:
        name = node['name']
        tweets = concept_tweets(db, name, limit=2500)
        # Enrich with transcriptions and concepts
        enriched = []
        for t in tweets:
            full = get_tweet(db, t['id'])
            if full:
                enriched.append({
                    'id': full['id'],
                    'url': _cfg.tweet_url(full['id']),
                    'text': full['text'],
                    'timestamp': full['timestamp'],
                    'favorite_count': full['favorite_count'],
                    'is_note': full['is_note'],
                    'is_rt': full.get('is_rt', 0),
                    'in_reply_to_id': full.get('in_reply_to_id', ''),
                    'quotes_tweet_id': full.get('quotes_tweet_id', ''),
                    'thread_id': full.get('thread_id', ''),
                    'has_media': full['has_media'],
                    'transcriptions': full.get('transcriptions', []),
                    'concepts': full.get('concepts', []),
                    'models': full.get('models', []),
                })
        safe_name = name.replace('/', '_').replace('\\', '_')
        with open(concept_dir / f"{safe_name}.json", 'w') as f:
            json.dump(enriched, f, indent=2, ensure_ascii=False)

    print(f"  Per-concept tweet files: {concept_dir}/")
    return out_path


def export_tweets_index(db: sqlite3.Connection, path: str = None):
    """
    Export all tweets to tweets_index.json for client-side use.
    Includes video data for tweets with video media.
    """
    out_path = path or str(Path(__file__).parent / "tweets_index.json")

    # Get all non-RT tweets
    rows = db.execute("""
        SELECT id, text, timestamp, in_reply_to_id, quotes_tweet_id, thread_id,
               has_media, favorite_count, is_retweet, is_note, media_json, author,
               COALESCE(is_external, 0) as is_external
        FROM tweets WHERE is_retweet = 0
        ORDER BY timestamp
    """).fetchall()

    # Build quote relationships
    quoted_by = {}  # tweet_id -> [quoter_ids]
    replies = {}    # tweet_id -> [reply_ids]

    for r in rows:
        if r['quotes_tweet_id']:
            qid = r['quotes_tweet_id']
            if qid not in quoted_by:
                quoted_by[qid] = []
            quoted_by[qid].append(r['id'])
        if r['in_reply_to_id']:
            pid = r['in_reply_to_id']
            if pid not in replies:
                replies[pid] = []
            replies[pid].append(r['id'])

    # Batch-load all tags (much faster than per-tweet queries)
    model_names = get_model_names(db)

    # V1 concepts (minus model names)
    all_concepts_v1 = {}
    for row_c in db.execute("""
        SELECT tc.tweet_id, c.name FROM concepts c
        JOIN tweet_concepts tc ON tc.concept_id = c.id
    """).fetchall():
        if row_c['name'] not in model_names:
            all_concepts_v1.setdefault(row_c['tweet_id'], set()).add(row_c['name'])

    # V2 concepts (minus model names)
    all_concepts_v2 = {}
    try:
        for row_c in db.execute("""
            SELECT tv.tweet_id, c.name FROM concepts c
            JOIN tweet_concepts_v2 tv ON tv.concept_id = c.id
            WHERE tv.concept_id > 0
        """).fetchall():
            if row_c['name'] not in model_names:
                all_concepts_v2.setdefault(row_c['tweet_id'], set()).add(row_c['name'])
    except Exception:
        pass

    # Model tags
    all_models = {}
    try:
        for row_m in db.execute("""
            SELECT tweet_id, model_name FROM tweet_models
            WHERE model_name NOT IN ('_none', '_error')
        """).fetchall():
            all_models.setdefault(row_m['tweet_id'], []).append(row_m['model_name'])
    except Exception:
        pass

    # Build index
    index = {}
    for r in rows:
        tid = r['id']

        # Merge v1 + v2 concepts
        merged = (all_concepts_v1.get(tid, set()) | all_concepts_v2.get(tid, set()))
        concepts = sorted(merged)
        models = sorted(all_models.get(tid, []))

        # Get transcriptions
        transcriptions = [dict(t) for t in db.execute("""
            SELECT image_index, image_path, transcription
            FROM transcriptions WHERE tweet_id = ?
            ORDER BY image_index
        """, (tid,)).fetchall()]

        # Build image paths (exclude video thumbnails - they're in videos array)
        images = []
        for t in transcriptions:
            if t.get('image_path'):
                img_path = t['image_path']
                if '_thumb.' in img_path:
                    continue  # Skip video thumbnails
                if '/images/' in img_path:
                    img_path = 'images/' + img_path.split('/images/')[-1]
                images.append(img_path)

        # Parse media_json for videos
        videos = []
        media_json = r['media_json']
        if media_json:
            try:
                media_list = json.loads(media_json) if isinstance(media_json, str) else media_json
                for idx, m in enumerate(media_list):
                    if m.get('type') == 'video':
                        videos.append({
                            'thumbnail': f"images/{tid}_{idx}_thumb.jpg",
                            'video': f"videos/{tid}_{idx}.mp4"
                        })
            except (json.JSONDecodeError, TypeError, KeyError, AttributeError):
                pass

        index[tid] = {
            'id': tid,
            'text': r['text'],
            'timestamp': r['timestamp'],
            'author': r['author'] or _cfg.account.username,
            'is_external': bool(r['is_external']),
            'in_reply_to_id': r['in_reply_to_id'] or '',
            'quotes_tweet_id': r['quotes_tweet_id'] or '',
            'thread_id': r['thread_id'] or '',
            'has_media': bool(r['has_media']),
            'favorite_count': r['favorite_count'] or 0,
            'is_rt': bool(r['is_retweet']),
            'is_note': bool(r['is_note']),
            'replies': replies.get(tid, []),
            'quoted_by': quoted_by.get(tid, []),
            'concepts': concepts,
            'models': models,
            'transcriptions': transcriptions,
            'images': images,
            'videos': videos
        }

    with open(out_path, 'w') as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    video_count = sum(1 for t in index.values() if t['videos'])
    print(f"Exported {len(index)} tweets to {out_path}")
    print(f"  {video_count} tweets with video")


# === Quote Relationships ===

def import_quote_relationships(db: sqlite3.Connection, archive_path: str = None):
    """
    Extract quote relationships from raw Twitter archive.
    Populates quotes_tweet_id field by parsing URLs in tweet entities.
    """
    import re

    path = archive_path or str(Path.home() / "Downloads" / f"{_cfg.account.username}_twitter_archive.json")
    if not os.path.exists(path):
        print(f"Raw archive not found: {path}")
        return 0

    with open(path, 'r') as f:
        data = json.load(f)

    tweets = data.get('tweets', [])
    archive_ids = set(t['tweet']['id_str'] for t in tweets)

    # Add column if it doesn't exist (migration)
    try:
        db.execute("ALTER TABLE tweets ADD COLUMN quotes_tweet_id TEXT")
        db.commit()
    except sqlite3.OperationalError:
        pass  # Column already exists

    # Create index if it doesn't exist
    db.execute("CREATE INDEX IF NOT EXISTS idx_tweets_quotes ON tweets(quotes_tweet_id)")
    db.commit()

    # Extract quote relationships
    count = 0
    for t in tweets:
        tw = t['tweet']
        src_id = tw['id_str']
        urls = tw.get('entities', {}).get('urls', [])

        quoted_id = None
        for u in urls:
            expanded = u.get('expanded_url', '')
            match = re.search(r'(?:twitter|x)\.com/\w+/status/(\d+)', expanded)
            if match:
                target_id = match.group(1)
                if target_id != src_id:
                    quoted_id = target_id
                    break  # Take first quote link

        if quoted_id:
            db.execute(
                "UPDATE tweets SET quotes_tweet_id = ? WHERE id = ?",
                (quoted_id, src_id)
            )
            count += 1

    db.commit()

    # Count internal vs external quotes
    internal = db.execute("""
        SELECT COUNT(*) FROM tweets t1
        WHERE t1.quotes_tweet_id IS NOT NULL
        AND t1.quotes_tweet_id IN (SELECT id FROM tweets)
    """).fetchone()[0]

    external = db.execute("""
        SELECT COUNT(*) FROM tweets
        WHERE quotes_tweet_id IS NOT NULL
        AND quotes_tweet_id NOT IN (SELECT id FROM tweets)
    """).fetchone()[0]

    print(f"Quote relationships imported: {count}")
    print(f"  Internal (quoted tweet in archive): {internal}")
    print(f"  External (quoted tweet not in archive): {external}")

    return count


def get_quotes_of(db: sqlite3.Connection, tweet_id: str) -> List[dict]:
    """Get tweets that quote the given tweet."""
    rows = db.execute("""
        SELECT * FROM tweets WHERE quotes_tweet_id = ? ORDER BY timestamp
    """, (tweet_id,)).fetchall()
    return [dict(r) for r in rows]


def get_quoted_by(db: sqlite3.Connection, tweet_id: str) -> Optional[dict]:
    """Get the tweet that this tweet quotes, if any."""
    row = db.execute("SELECT quotes_tweet_id FROM tweets WHERE id = ?", (tweet_id,)).fetchone()
    if row and row['quotes_tweet_id']:
        return get_tweet(db, row['quotes_tweet_id'])
    return None


# === Stats ===

def stats(db: sqlite3.Connection) -> dict:
    """Get database statistics."""
    s = {}
    s['tweets_total'] = db.execute("SELECT COUNT(*) FROM tweets").fetchone()[0]
    s['tweets_original'] = db.execute(
        "SELECT COUNT(*) FROM tweets WHERE is_retweet = 0 AND COALESCE(is_external, 0) = 0"
    ).fetchone()[0]
    s['tweets_external'] = db.execute(
        "SELECT COUNT(*) FROM tweets WHERE COALESCE(is_external, 0) = 1"
    ).fetchone()[0]
    s['tweets_retweets'] = db.execute(
        "SELECT COUNT(*) FROM tweets WHERE is_retweet = 1"
    ).fetchone()[0]

    # Time range (original account tweets only)
    earliest_row = db.execute(
        "SELECT id, timestamp FROM tweets WHERE is_retweet = 0 AND COALESCE(is_external, 0) = 0 ORDER BY timestamp ASC LIMIT 1"
    ).fetchone()
    latest_row = db.execute(
        "SELECT id, timestamp FROM tweets WHERE is_retweet = 0 AND COALESCE(is_external, 0) = 0 ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    s['earliest'] = earliest_row['timestamp'] if earliest_row else ''
    s['earliest_id'] = earliest_row['id'] if earliest_row else ''
    s['latest'] = latest_row['timestamp'] if latest_row else ''
    s['latest_id'] = latest_row['id'] if latest_row else ''

    # Media
    s['with_media'] = db.execute("SELECT COUNT(*) FROM tweets WHERE has_media = 1").fetchone()[0]
    s['transcriptions'] = db.execute("SELECT COUNT(*) FROM transcriptions").fetchone()[0]

    # Tags
    s['concepts'] = db.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
    s['tagged_v1'] = db.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts").fetchone()[0]
    s['tagged_v2'] = db.execute(
        "SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts_v2 WHERE concept_id > 0"
    ).fetchone()[0]
    s['tagged_models'] = db.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_models").fetchone()[0]
    s['tagged_any'] = db.execute("""SELECT COUNT(DISTINCT tweet_id) FROM (
        SELECT tweet_id FROM tweet_concepts
        UNION SELECT tweet_id FROM tweet_concepts_v2 WHERE concept_id > 0
        UNION SELECT tweet_id FROM tweet_models
    )""").fetchone()[0]
    # Model count: resolve aliases, exclude RTs and sentinels
    alias_map = {r['alt_name']: r['canonical_name']
                 for r in db.execute("SELECT alt_name, canonical_name FROM concept_alts").fetchall()}
    raw_models = db.execute("""
        SELECT DISTINCT tm.model_name FROM tweet_models tm
        JOIN tweets t ON t.id = tm.tweet_id
        WHERE tm.model_name NOT IN ('_none', '_error') AND t.is_retweet = 0
    """).fetchall()
    s['model_names'] = len({alias_map.get(r['model_name'], r['model_name']) for r in raw_models})

    # Embeddings
    s['embeddings'] = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]

    # Structure
    s['notes'] = db.execute("SELECT COUNT(*) FROM tweets WHERE is_note = 1").fetchone()[0]
    s['threads'] = db.execute(
        "SELECT COUNT(DISTINCT thread_id) FROM tweets WHERE thread_id != id"
    ).fetchone()[0]
    s['quotes'] = db.execute(
        "SELECT COUNT(*) FROM tweets WHERE quotes_tweet_id IS NOT NULL"
    ).fetchone()[0]

    return s


# === Genesis Data ===

def build_genesis_data(db: sqlite3.Connection, path: str = None):
    """Build genesis_data.json for the time-lapse animation.

    For each concept and model, finds its first-seen date (earliest tagged tweet).
    Models are alias-resolved so each real model appears once under its canonical name.
    Node positions come from graph_data.json.
    """
    from collections import defaultdict

    model_name_set = get_model_names(db)

    # Build alias map: alt_name -> canonical_name
    alias_map = {r['alt_name']: r['canonical_name']
                 for r in db.execute("SELECT alt_name, canonical_name FROM concept_alts").fetchall()}

    # --- Concept first-seen dates (v1 + v2, excluding model names) ---
    concept_first = {}  # name -> earliest timestamp
    for r in db.execute("""
        SELECT c.name, MIN(t.timestamp) as first_seen
        FROM concepts c
        JOIN tweet_concepts tc ON tc.concept_id = c.id
        JOIN tweets t ON t.id = tc.tweet_id AND t.is_retweet = 0
        GROUP BY c.id
    """).fetchall():
        if r['name'] not in model_name_set:
            concept_first[r['name']] = r['first_seen']

    # V2 concepts — merge, keeping earliest
    try:
        for r in db.execute("""
            SELECT c.name, MIN(t.timestamp) as first_seen
            FROM concepts c
            JOIN tweet_concepts_v2 tv ON tv.concept_id = c.id
            JOIN tweets t ON t.id = tv.tweet_id AND t.is_retweet = 0
            WHERE tv.concept_id > 0
            GROUP BY c.id
        """).fetchall():
            if r['name'] not in model_name_set:
                existing = concept_first.get(r['name'])
                if not existing or r['first_seen'] < existing:
                    concept_first[r['name']] = r['first_seen']
    except Exception:
        pass

    # --- Model birth dates: use official release dates, skip hallucinated models ---
    model_first = {}  # canonical_name -> date string (YYYY-MM-DD)
    release_dates = {}
    for r in db.execute("""
        SELECT model_name, release_date FROM model_release_dates
        WHERE release_date IS NOT NULL
    """).fetchall():
        release_dates[r['model_name']] = r['release_date']

    # Get all tagged model names (alias-resolved)
    for r in db.execute("""
        SELECT DISTINCT tm.model_name
        FROM tweet_models tm
        WHERE tm.model_name NOT IN ('_none', '_error')
    """).fetchall():
        canonical = alias_map.get(r['model_name'], r['model_name'])
        if canonical in model_first:
            continue  # already have this canonical name
        if canonical in release_dates:
            model_first[canonical] = release_dates[canonical]

    # Exclude models released before the first archived tweet (they add empty years)
    earliest_concept = min(concept_first.values())[:10] if concept_first else '2022-05-12'
    model_first = {k: v for k, v in model_first.items() if v >= earliest_concept}

    # --- Load node positions from graph_data.json ---
    graph_path = Path(__file__).parent / "graph_data.json"
    positions = {}  # name -> {x, y, z, cluster, size}
    if graph_path.exists():
        with open(graph_path) as f:
            graph = json.load(f)
        for node in graph['nodes']:
            pos = {'size': node.get('size', 1)}
            if 'cluster' in node:
                pos['cluster'] = node['cluster']
            if 'fx' in node:
                pos['x'] = round(node['fx'], 1)
                pos['y'] = round(node['fy'], 1)
                pos['z'] = round(node['fz'], 1)
            positions[node['name']] = pos

        # Also index edges by name for the animation
        # Build id->name lookup
        id_to_name = {n['id']: n['name'] for n in graph['nodes']}
        edges = []
        for link in graph['links']:
            src = link['source'] if isinstance(link['source'], int) else link['source']
            tgt = link['target'] if isinstance(link['target'], int) else link['target']
            src_name = id_to_name.get(src)
            tgt_name = id_to_name.get(tgt)
            if src_name and tgt_name:
                edges.append({'s': src_name, 't': tgt_name, 'w': link.get('weight', 1)})
    else:
        edges = []
        print("  Warning: graph_data.json not found, nodes will have no positions")

    # --- Group by day ---
    day_events = defaultdict(lambda: {'concepts': [], 'models': []})

    for name, ts in concept_first.items():
        if name not in positions:
            continue  # Skip concepts not in the graph (too small, filtered out)
        day = ts[:10]
        day_events[day]['concepts'].append(name)

    for name, ts in model_first.items():
        if name not in positions:
            continue
        day = ts[:10]
        day_events[day]['models'].append(name)

    # Sort days chronologically
    days = []
    for date in sorted(day_events.keys()):
        evt = day_events[date]
        days.append({
            'date': date,
            'concepts': sorted(evt['concepts']),
            'models': sorted(evt['models']),
        })

    # --- Build output ---
    # Only include nodes that appear in the timeline
    all_names = set()
    for d in days:
        all_names.update(d['concepts'])
        all_names.update(d['models'])

    # Filter edges: apply 5% threshold on the FULL graph (same as concepts.html default),
    # then keep only edges between genesis-visible nodes.
    all_weights = sorted(e['w'] for e in edges if e['w'] > 0)
    if all_weights:
        cutoff_idx = int(len(all_weights) * (100 - 5) / 100)
        weight_threshold = all_weights[min(cutoff_idx, len(all_weights) - 1)]
    else:
        weight_threshold = 0
    top_edges = [e for e in edges if e['w'] >= weight_threshold]

    # Build 3d-force-graph compatible nodes and links
    name_to_idx = {}
    graph_nodes = []
    for i, name in enumerate(sorted(all_names)):
        pos = positions.get(name, {})
        name_to_idx[name] = i
        node = {'id': i, 'name': name, 'size': pos.get('size', 1)}
        if 'cluster' in pos:
            node['cluster'] = pos['cluster']
        if 'x' in pos:
            node['fx'] = pos['x']
            node['fy'] = pos['y']
            node['fz'] = pos['z']
            node['x'] = pos['x']
            node['y'] = pos['y']
            node['z'] = pos['z']
        graph_nodes.append(node)

    graph_links = []
    for e in top_edges:
        if e['s'] in name_to_idx and e['t'] in name_to_idx:
            graph_links.append({
                'source': name_to_idx[e['s']],
                'target': name_to_idx[e['t']],
                'weight': e['w'],
            })

    genesis = {
        'days': days,
        'graph': {'nodes': graph_nodes, 'links': graph_links},
        'totals': {
            'concepts': sum(len(d['concepts']) for d in days),
            'models': sum(len(d['models']) for d in days),
            'days': len(days),
        }
    }

    out_path = path or str(Path(__file__).parent / "genesis_data.json")
    with open(out_path, 'w') as f:
        json.dump(genesis, f)

    size_kb = os.path.getsize(out_path) / 1024
    print(f"Genesis data: {genesis['totals']['concepts']} concepts, "
          f"{genesis['totals']['models']} models across {genesis['totals']['days']} days "
          f"({len(graph_links)} edges, {len(graph_nodes)} nodes) -> {out_path} ({size_kb:.0f}KB)")
    return out_path


# === CLI ===

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tweet archive database")
    sub = parser.add_subparsers(dest='cmd')

    sub.add_parser('init', help='Initialize database and import tweets')

    p = sub.add_parser('search', help='Full-text search')
    p.add_argument('query')
    p.add_argument('-n', type=int, default=20)

    p = sub.add_parser('tweet', help='Show a tweet')
    p.add_argument('id')

    p = sub.add_parser('thread', help='Show a thread')
    p.add_argument('id')

    p = sub.add_parser('tag', help='Tag a tweet with a concept')
    p.add_argument('tweet_id')
    p.add_argument('concept')

    p = sub.add_parser('tag-thread', help='Tag entire thread with a concept')
    p.add_argument('thread_id')
    p.add_argument('concept')

    p = sub.add_parser('untag', help='Remove tag from tweet')
    p.add_argument('tweet_id')
    p.add_argument('concept')

    sub.add_parser('concepts', help='List all concepts')

    p = sub.add_parser('concept', help='Show tweets for a concept')
    p.add_argument('name')

    sub.add_parser('graph', help='Export graph JSON')
    sub.add_parser('export-index', help='Export tweets_index.json for client-side use')
    sub.add_parser('genesis', help='Export genesis_data.json for time-lapse animation')
    sub.add_parser('stats', help='Show database stats')
    sub.add_parser('compound-length', help='Compute compound_length for tweets missing it')
    sub.add_parser('import-quotes', help='Import quote relationships from raw archive')

    args = parser.parse_args()
    db = get_db()

    if args.cmd == 'init':
        init_db(db)
        import_tweets(db)
        import_transcriptions(db)
        print("\nStats:")
        for k, v in stats(db).items():
            print(f"  {k}: {v}")

    elif args.cmd == 'search':
        results = search(db, args.query, args.n)
        for t in results:
            preview = t['text'][:200].replace('\n', ' ')
            print(f"[{t['id']}] {t['timestamp'][:10]} ({t['favorite_count']}fav) {preview}")

    elif args.cmd == 'tweet':
        t = get_tweet(db, args.id)
        if t:
            print(f"@{_cfg.account.username} - {t['timestamp']}")
            print(t['text'])
            for tr in t.get('transcriptions', []):
                print(f"\n[Image {tr['image_index']}]:")
                print(tr['transcription'])
            if t.get('concepts'):
                print(f"\nConcepts: {', '.join(c['name'] for c in t['concepts'])}")
        else:
            print("Tweet not found")

    elif args.cmd == 'thread':
        thread = get_thread(db, args.id)
        if thread:
            for t in thread:
                print(f"\n{'='*60}")
                user = t.get('in_reply_to_user', '')
                prefix = f"(-> @{user}) " if user and user != _cfg.account.username else ""
                print(f"@{_cfg.account.username} {prefix}- {t['timestamp']}")
                print(t['text'])
                for tr in t.get('transcriptions', []):
                    print(f"\n[Image {tr['image_index']}]:")
                    print(tr['transcription'])
        else:
            print("Thread not found")

    elif args.cmd == 'tag':
        tag_tweet(db, args.tweet_id, args.concept)
        print(f"Tagged {args.tweet_id} with '{args.concept}'")

    elif args.cmd == 'tag-thread':
        tag_thread(db, args.thread_id, args.concept)
        print(f"Tagged thread {args.thread_id} with '{args.concept}'")

    elif args.cmd == 'untag':
        untag_tweet(db, args.tweet_id, args.concept)
        print(f"Untagged {args.tweet_id} from '{args.concept}'")

    elif args.cmd == 'concepts':
        for c in list_concepts(db):
            print(f"  {c['name']}: {c['tweet_count']} tweets - {c['description']}")

    elif args.cmd == 'concept':
        for t in concept_tweets(db, args.name):
            preview = t['text'][:200].replace('\n', ' ')
            print(f"[{t['id']}] {t['timestamp'][:10]} {preview}")

    elif args.cmd == 'graph':
        init_db(db)
        export_graph_json(db)

    elif args.cmd == 'genesis':
        build_genesis_data(db)

    elif args.cmd == 'export-index':
        export_tweets_index(db)

    elif args.cmd == 'stats':
        for k, v in stats(db).items():
            print(f"  {k}: {v}")

    elif args.cmd == 'compound-length':
        compute_compound_length(db)

    elif args.cmd == 'import-quotes':
        import_quote_relationships(db)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
