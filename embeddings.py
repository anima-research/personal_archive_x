#!/usr/bin/env python3
"""
Embedding pipeline for tweet archive.

1. Embed all tweets via Gemini embedding model (through OpenRouter)
2. Compute concept centroids from tweet embeddings
3. Run UMAP to get 3D positions for visualization
4. Store everything in the database
"""

import os
import re
import math
import sqlite3
import struct
from array import array
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple
import time
import json

try:
    import numpy as np
except ImportError:
    np = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from db import get_db, init_db

# Gemini embedding model via OpenRouter
EMBEDDING_MODEL = "google/gemini-embedding-001"
EMBEDDING_DIM = 3072
BATCH_SIZE = 100  # OpenRouter limit for Gemini embeddings
MAX_TEXT_LENGTH = 30000  # Gemini supports up to 20k tokens per input

# Load API key
API_KEYS_PATH = Path(__file__).parent.parent / "sensitive_data" / "API_KEYS.txt"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_embedding_client():
    """Load OpenAI-compatible client pointed at OpenRouter."""
    if OpenAI is None:
        raise ImportError("openai package is required for embedding API calls")
    key = os.environ.get('OPENROUTER_API_KEY')
    if key:
        return OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL)
    with open(API_KEYS_PATH) as f:
        content = f.read()
    for line in content.split('\n'):
        if line.strip().startswith('Open Router:'):
            key = line.split(':', 1)[1].strip().strip('"')
            return OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL)
    raise ValueError("OpenRouter key not found in OPENROUTER_API_KEY env var or API_KEYS.txt")


# Backward compatibility alias
get_openai_client = get_embedding_client


def vector_to_blob(vec) -> bytes:
    """Convert vector (numpy array or sequence of floats) to float32 bytes for storage."""
    if np is not None:
        return np.asarray(vec, dtype=np.float32).tobytes()
    return array('f', (float(x) for x in vec)).tobytes()


def blob_to_vector(blob: bytes):
    """Convert float32 bytes back to a vector (numpy ndarray if available, else list[float])."""
    if np is not None:
        return np.frombuffer(blob, dtype=np.float32)
    arr = array('f')
    arr.frombytes(blob)
    return list(arr)


def l2_normalize(vec):
    """Return L2-normalized unit vector (or unchanged zero vector if norm == 0)."""
    if np is not None:
        arr = np.asarray(vec, dtype=np.float64)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr.astype(np.float32)
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in vals))
    if norm > 0.0:
        return [x / norm for x in vals]
    return vals


def pool_vectors(vectors, normalize: bool = True):
    """Compute elementwise mean of vectors and optionally L2-normalize to unit length."""
    if not vectors:
        raise ValueError("vectors must be non-empty")
    if np is not None:
        stacked = np.asarray(vectors, dtype=np.float64)
        mean_vec = np.mean(stacked, axis=0)
        return l2_normalize(mean_vec) if normalize else mean_vec.astype(np.float32)
    dim = len(vectors[0])
    n = float(len(vectors))
    mean_vec = [sum(float(v[i]) for v in vectors) / n for i in range(dim)]
    return l2_normalize(mean_vec) if normalize else mean_vec


def strip_mentions(text: str) -> str:
    """Strip leading @mentions from tweet text."""
    return re.sub(r'^(@\w+\s*)+', '', text).strip()


def get_tweet_transcriptions(db: sqlite3.Connection, tweet_id: str) -> str:
    """Get concatenated transcriptions for a tweet."""
    trans = db.execute("""
        SELECT transcription FROM transcriptions
        WHERE tweet_id = ? ORDER BY image_index
    """, (tweet_id,)).fetchall()
    return '\n\n'.join(t['transcription'] for t in trans if t['transcription'])


def get_quoted_content(db: sqlite3.Connection, quoted_id: str) -> str:
    """Get full content of a quoted tweet (text + transcriptions)."""
    quoted = db.execute("SELECT text FROM tweets WHERE id = ?", (quoted_id,)).fetchone()
    if not quoted:
        return ''

    parts = [strip_mentions(quoted['text'])]
    trans = get_tweet_transcriptions(db, quoted_id)
    if trans:
        parts.append(trans)
    return '\n\n'.join(parts)


def get_embedding_components(db: sqlite3.Connection, tweet_id: str) -> List[Tuple[str, str]]:
    """Get embedding components for a single tweet.

    Returns list of (component_name, text) tuples:
    - 'text': the author's words (always present if non-empty)
    - 'transcript': image content (if tweet has transcriptions)
    - 'quoted': quoted tweet content (if tweet quotes another)
    """
    tweet = db.execute(
        "SELECT text, quotes_tweet_id FROM tweets WHERE id = ?",
        (tweet_id,)
    ).fetchone()

    if not tweet:
        return []

    components = []

    # 1. Tweet text
    text = strip_mentions(tweet['text'])
    if text.strip():
        components.append(('text', text))

    # 2. Image transcriptions
    trans = get_tweet_transcriptions(db, tweet_id)
    if trans.strip():
        components.append(('transcript', trans))

    # 3. Quoted content
    if tweet['quotes_tweet_id']:
        quoted = get_quoted_content(db, tweet['quotes_tweet_id'])
        if quoted.strip():
            components.append(('quoted', quoted))

    # 4. Summary (if one exists)
    summary = db.execute(
        "SELECT summary FROM summaries WHERE tweet_id = ?",
        (tweet_id,)
    ).fetchone()
    if summary and summary['summary'].strip():
        components.append(('summary', summary['summary']))

    return components


def get_components_to_embed(db: sqlite3.Connection) -> List[Tuple[str, str, str]]:
    """Get all components that need embeddings.

    Returns list of (tweet_id, component, text) tuples.
    Only returns components not yet embedded.
    """
    # Get all embeddable tweets
    tweets = db.execute("""
        SELECT id FROM tweets WHERE embeddable = 1 ORDER BY timestamp
    """).fetchall()

    # Get existing embeddings
    existing = set()
    for r in db.execute("SELECT tweet_id, component FROM embeddings"):
        existing.add((r['tweet_id'], r['component']))

    results = []
    for tweet in tweets:
        tid = tweet['id']
        for component, text in get_embedding_components(db, tid):
            if (tid, component) not in existing:
                results.append((tid, component, text))

    return results


# Legacy function for backward compatibility
def get_tweets_to_embed(db: sqlite3.Connection, include_transcriptions: bool = True, include_quoted: bool = True) -> List[Tuple[str, str]]:
    """Get all tweets that need embeddings (excluding retweets).

    DEPRECATED: Use get_components_to_embed() for component-based embeddings.
    """
    rows = db.execute("""
        SELECT t.id, t.text, t.quotes_tweet_id
        FROM tweets t
        LEFT JOIN embeddings e ON e.tweet_id = t.id AND e.component = 'combined'
        WHERE t.embeddable = 1 AND e.tweet_id IS NULL
        ORDER BY t.timestamp
    """).fetchall()

    results = []
    for r in rows:
        text = strip_mentions(r['text'])

        if include_quoted and r['quotes_tweet_id']:
            quoted = db.execute("SELECT text FROM tweets WHERE id = ?", (r['quotes_tweet_id'],)).fetchone()
            if quoted:
                text = f"{text}\n\n[Quoting]\n{quoted['text']}"

        if include_transcriptions:
            trans = get_tweet_transcriptions(db, r['id'])
            if trans:
                text = f"{text}\n\n[Image content]\n{trans}"

        results.append((r['id'], text))

    return results


def embed_components(db: sqlite3.Connection, force: bool = False):
    """Embed all tweet components (text, transcript, quoted) separately."""
    client = get_embedding_client()

    if force:
        # Only delete component-based embeddings, preserve 'combined' for rollback
        db.execute("DELETE FROM embeddings WHERE component != 'combined'")
        db.commit()

    components = get_components_to_embed(db)
    print(f"Components to embed: {len(components)}")

    # Show breakdown
    by_type = {}
    for _, comp, _ in components:
        by_type[comp] = by_type.get(comp, 0) + 1
    for comp, count in sorted(by_type.items()):
        print(f"  {comp}: {count}")

    if not components:
        print("All components already embedded.")
        return

    total_batches = (len(components) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(components))
        batch = components[start:end]

        print(f"Batch {batch_idx + 1}/{total_batches}: embedding {len(batch)} components...")

        texts = [text[:MAX_TEXT_LENGTH] for _, _, text in batch]

        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts
            )

            for i, embedding_obj in enumerate(response.data):
                tweet_id, component, _ = batch[i]
                vector = np.array(embedding_obj.embedding)

                db.execute(
                    "INSERT OR REPLACE INTO embeddings (tweet_id, component, vector, model) VALUES (?, ?, ?, ?)",
                    (tweet_id, component, vector_to_blob(vector), EMBEDDING_MODEL)
                )

            db.commit()
            print(f"  Stored {len(batch)} embeddings")

            if batch_idx < total_batches - 1:
                time.sleep(0.5)

        except Exception as e:
            print(f"  Error: {e}")
            raise

    print(f"Done! Embedded {len(components)} components.")


def embed_tweets(db: sqlite3.Connection, force: bool = False):
    """Embed all tweets using combined text (legacy mode)."""
    client = get_embedding_client()

    if force:
        db.execute("DELETE FROM embeddings WHERE component = 'combined'")
        db.commit()

    tweets = get_tweets_to_embed(db)
    print(f"Tweets to embed (combined): {len(tweets)}")

    if not tweets:
        print("All tweets already embedded.")
        return

    total_batches = (len(tweets) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(tweets))
        batch = tweets[start:end]

        print(f"Batch {batch_idx + 1}/{total_batches}: embedding {len(batch)} tweets...")

        texts = [text[:MAX_TEXT_LENGTH] for _, text in batch]

        try:
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts
            )

            for i, embedding_obj in enumerate(response.data):
                tweet_id = batch[i][0]
                vector = np.array(embedding_obj.embedding)

                db.execute(
                    "INSERT OR REPLACE INTO embeddings (tweet_id, component, vector, model) VALUES (?, ?, ?, ?)",
                    (tweet_id, 'combined', vector_to_blob(vector), EMBEDDING_MODEL)
                )

            db.commit()
            print(f"  Stored {len(batch)} embeddings")

            if batch_idx < total_batches - 1:
                time.sleep(0.5)

        except Exception as e:
            print(f"  Error: {e}")
            raise

    print(f"Done! Embedded {len(tweets)} tweets.")


def compute_concept_centroids(db: sqlite3.Connection, component: Optional[str] = None):
    """Compute L2-normalized concept embeddings as centroids of per-tweet embeddings.

    Pools component embeddings per tweet first (L2-normalized mean across a tweet's
    components, or filtered to `component` if specified) so multi-component tweets
    receive equal weight (1x) alongside single-component tweets, then L2-normalizes
    each concept centroid so Euclidean distance is monotone with cosine distance.

    Uses unified tags from both v1 (tweet_concepts) and v2 (tweet_concepts_v2)
    for broader coverage.
    """
    print("Computing concept centroids...")

    # Build unified concept->tweet_ids map from v1 + v2
    concept_tweets = {}
    for r in db.execute("""
        SELECT tc.concept_id, tc.tweet_id FROM tweet_concepts tc
        JOIN tweets t ON t.id = tc.tweet_id AND t.embeddable = 1
        JOIN embeddings e ON e.tweet_id = t.id
    """).fetchall():
        concept_tweets.setdefault(r['concept_id'], set()).add(r['tweet_id'])

    try:
        for r in db.execute("""
            SELECT tv.concept_id, tv.tweet_id FROM tweet_concepts_v2 tv
            JOIN tweets t ON t.id = tv.tweet_id AND t.embeddable = 1
            JOIN embeddings e ON e.tweet_id = t.id
            WHERE tv.concept_id > 0
        """).fetchall():
            concept_tweets.setdefault(r['concept_id'], set()).add(r['tweet_id'])
    except Exception:
        pass

    concepts = [(cid, tids) for cid, tids in concept_tweets.items() if tids]
    print(f"  Concepts with embeddings: {len(concepts)}")

    computed = 0
    for concept_id, tweet_ids in concepts:
        # Fetch embeddings with tweet_id so we pool per tweet before averaging
        placeholders = ','.join('?' for _ in tweet_ids)
        if component is not None:
            rows = db.execute(f"""
                SELECT tweet_id, vector FROM embeddings
                WHERE tweet_id IN ({placeholders}) AND component = ?
            """, [*tweet_ids, component]).fetchall()
        else:
            rows = db.execute(f"""
                SELECT tweet_id, vector FROM embeddings
                WHERE tweet_id IN ({placeholders})
            """, list(tweet_ids)).fetchall()

        if not rows:
            continue

        by_tweet = defaultdict(list)
        for r in rows:
            by_tweet[r['tweet_id']].append(blob_to_vector(r['vector']))

        # Pool each tweet's components into one unit-norm vector (equal weight per tweet)
        per_tweet_vectors = [
            pool_vectors(comp_vecs, normalize=True)
            for comp_vecs in by_tweet.values()
        ]
        # Average across unique tweets and L2-normalize stored concept centroid
        centroid = pool_vectors(per_tweet_vectors, normalize=True)

        db.execute("""
            INSERT OR REPLACE INTO concept_embeddings (concept_id, vector, model)
            VALUES (?, ?, ?)
        """, (concept_id, vector_to_blob(centroid), EMBEDDING_MODEL))
        computed += 1

    db.commit()
    print(f"  Computed {computed} concept centroids")


def compute_umap_positions(db: sqlite3.Connection):
    """Run UMAP to get 3D positions for concept visualization."""
    try:
        import umap
    except ImportError:
        print("umap-learn is not installed. Install it with: pip install umap-learn")
        return

    print("Computing UMAP 3D positions...")

    # Load all concept embeddings
    rows = db.execute("""
        SELECT concept_id, vector FROM concept_embeddings
    """).fetchall()

    if len(rows) < 10:
        print(f"  Only {len(rows)} concepts with embeddings, skipping UMAP")
        return

    concept_ids = [r['concept_id'] for r in rows]
    vectors = np.array([blob_to_vector(r['vector']) for r in rows])

    print(f"  Running UMAP on {len(vectors)} concept vectors...")

    # UMAP to 3D
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=min(15, len(vectors) - 1),
        min_dist=0.1,
        metric='cosine',
        random_state=42
    )

    positions = reducer.fit_transform(vectors)

    # Normalize to reasonable range for visualization
    positions = positions - positions.mean(axis=0)
    max_range = np.abs(positions).max()
    if max_range > 0:
        positions = positions / max_range * 500  # Scale to [-500, 500]

    # Store positions
    for i, concept_id in enumerate(concept_ids):
        x, y, z = positions[i]
        db.execute("""
            UPDATE concept_embeddings SET x = ?, y = ?, z = ?
            WHERE concept_id = ?
        """, (float(x), float(y), float(z), concept_id))

    db.commit()
    print(f"  Stored 3D positions for {len(concept_ids)} concepts")


def update_graph_with_positions(db: sqlite3.Connection):
    """Update graph_data.json with UMAP positions."""
    graph_path = Path(__file__).parent / "graph_data.json"

    with open(graph_path) as f:
        graph = json.load(f)

    # Build position lookup
    rows = db.execute("""
        SELECT c.id, ce.x, ce.y, ce.z
        FROM concept_embeddings ce
        JOIN concepts c ON c.id = ce.concept_id
        WHERE ce.x IS NOT NULL
    """).fetchall()

    positions = {r['id']: (r['x'], r['y'], r['z']) for r in rows}

    # Update nodes
    updated = 0
    for node in graph['nodes']:
        if node['id'] in positions:
            x, y, z = positions[node['id']]
            node['fx'] = x  # Fixed positions
            node['fy'] = y
            node['fz'] = z
            updated += 1

    with open(graph_path, 'w') as f:
        json.dump(graph, f, indent=2)

    print(f"Updated {updated} nodes with UMAP positions in graph_data.json")


def semantic_search(db: sqlite3.Connection, query: str, limit: int = 20,
                     exclude_components: List[str] = None,
                     only_components: List[str] = None) -> List[dict]:
    """Search tweets by semantic similarity across all components.

    Returns the best-matching component for each tweet, aggregated by tweet_id.
    The 'matched_component' field indicates which part of the tweet matched.

    exclude_components: skip these components (e.g. ['summary'] to test without summaries)
    only_components: only search these components (e.g. ['summary'] to see what summaries alone find)
    """
    client = get_embedding_client()

    # Embed query
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query]
    )
    query_vec = np.array(response.data[0].embedding)
    query_norm = np.linalg.norm(query_vec)

    # Load all embeddings (with component info)
    sql = """
        SELECT e.tweet_id, e.component, e.vector, t.text, t.timestamp
        FROM embeddings e
        JOIN tweets t ON t.id = e.tweet_id
        WHERE t.embeddable = 1
    """
    if exclude_components:
        placeholders = ','.join('?' * len(exclude_components))
        sql += f" AND e.component NOT IN ({placeholders})"
        rows = db.execute(sql, exclude_components).fetchall()
    elif only_components:
        placeholders = ','.join('?' * len(only_components))
        sql += f" AND e.component IN ({placeholders})"
        rows = db.execute(sql, only_components).fetchall()
    else:
        rows = db.execute(sql).fetchall()

    # Best score per tweet (any component wins)
    tweet_scores = {}
    for r in rows:
        vec = blob_to_vector(r['vector'])
        similarity = float(np.dot(query_vec, vec) / (query_norm * np.linalg.norm(vec)))

        tid = r['tweet_id']
        component = r['component'] or 'combined'

        if tid not in tweet_scores or similarity > tweet_scores[tid]['similarity']:
            tweet_scores[tid] = {
                'id': tid,
                'text': r['text'],
                'timestamp': r['timestamp'],
                'similarity': similarity,
                'matched_component': component
            }

    # Sort by similarity
    results = sorted(tweet_scores.values(), key=lambda x: x['similarity'], reverse=True)
    return results[:limit]


def find_similar_tweets(db: sqlite3.Connection, tweet_id: str, limit: int = 20) -> List[dict]:
    """Find tweets similar to a given tweet by embedding proximity.

    Uses all components of the target tweet to find matches.
    """
    # Get all embeddings for the target tweet
    targets = db.execute("""
        SELECT component, vector FROM embeddings WHERE tweet_id = ?
    """, (tweet_id,)).fetchall()

    if not targets:
        return []

    target_vecs = [(r['component'], blob_to_vector(r['vector'])) for r in targets]

    # Load all other tweet embeddings
    rows = db.execute("""
        SELECT e.tweet_id, e.component, e.vector, t.text, t.timestamp
        FROM embeddings e
        JOIN tweets t ON t.id = e.tweet_id
        WHERE e.tweet_id != ? AND t.embeddable = 1
    """, (tweet_id,)).fetchall()

    # Best score per tweet across all component combinations
    tweet_scores = {}
    for r in rows:
        vec = blob_to_vector(r['vector'])
        vec_norm = np.linalg.norm(vec)

        # Compare against all target components, keep best
        best_sim = 0
        for _, target_vec in target_vecs:
            sim = float(np.dot(target_vec, vec) / (np.linalg.norm(target_vec) * vec_norm))
            if sim > best_sim:
                best_sim = sim

        tid = r['tweet_id']
        if tid not in tweet_scores or best_sim > tweet_scores[tid]['similarity']:
            tweet_scores[tid] = {
                'id': tid,
                'text': r['text'],
                'timestamp': r['timestamp'],
                'similarity': best_sim
            }

    results = sorted(tweet_scores.values(), key=lambda x: x['similarity'], reverse=True)
    return results[:limit]


def main():
    import argparse
    from db import migrate_embeddings_to_components

    parser = argparse.ArgumentParser(description="Archive embeddings")
    sub = parser.add_subparsers(dest='cmd')

    # Migration
    sub.add_parser('migrate', help='Migrate old embeddings to component-based schema')

    # Embedding commands
    p = sub.add_parser('embed', help='Embed tweets (legacy combined mode)')
    p.add_argument('--force', action='store_true', help='Re-embed all tweets')

    p = sub.add_parser('embed-components', help='Embed tweet components (text, transcript, quoted)')
    p.add_argument('--force', action='store_true', help='Re-embed all components')

    # Analysis
    sub.add_parser('centroids', help='Compute concept centroids')
    sub.add_parser('umap', help='Compute UMAP 3D positions')
    sub.add_parser('update-graph', help='Update graph_data.json with positions')

    # Full pipelines
    sub.add_parser('full', help='Run full legacy pipeline: embed -> centroids -> umap -> update-graph')
    sub.add_parser('full-components', help='Run component pipeline: embed-components -> centroids -> umap -> update-graph')

    # Search
    p = sub.add_parser('search', help='Semantic search')
    p.add_argument('query')
    p.add_argument('-n', type=int, default=10)
    p.add_argument('--exclude', nargs='+', help='Exclude components (e.g. --exclude summary)')
    p.add_argument('--only', nargs='+', help='Only these components (e.g. --only summary)')

    sub.add_parser('stats', help='Embedding statistics')

    args = parser.parse_args()
    db = get_db()
    init_db(db)

    if args.cmd == 'migrate':
        migrate_embeddings_to_components(db)

    elif args.cmd == 'embed':
        embed_tweets(db, force=args.force)

    elif args.cmd == 'embed-components':
        embed_components(db, force=args.force)

    elif args.cmd == 'centroids':
        compute_concept_centroids(db)

    elif args.cmd == 'umap':
        compute_umap_positions(db)

    elif args.cmd == 'update-graph':
        update_graph_with_positions(db)

    elif args.cmd == 'full':
        embed_tweets(db)
        compute_concept_centroids(db)
        compute_umap_positions(db)
        update_graph_with_positions(db)

    elif args.cmd == 'full-components':
        embed_components(db)
        compute_concept_centroids(db)
        compute_umap_positions(db)
        update_graph_with_positions(db)

    elif args.cmd == 'search':
        results = semantic_search(db, args.query, args.n,
                                  exclude_components=args.exclude,
                                  only_components=args.only)
        for r in results:
            preview = r['text'][:150].replace('\n', ' ')
            ts = (r['timestamp'] or '')[:10]
            comp = r.get('matched_component', 'combined')
            print(f"[{r['similarity']:.3f}] [{comp}] {ts} {preview}")

    elif args.cmd == 'stats':
        total = db.execute("SELECT COUNT(*) FROM tweets WHERE is_retweet = 0").fetchone()[0]
        embeddable = db.execute("SELECT COUNT(*) FROM tweets WHERE embeddable = 1").fetchone()[0]
        excluded = db.execute("SELECT COUNT(*) FROM tweets WHERE embeddable = 0").fetchone()[0]

        # Component breakdown
        total_embeddings = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        by_component = db.execute("""
            SELECT component, COUNT(*) as cnt FROM embeddings GROUP BY component ORDER BY cnt DESC
        """).fetchall()

        tweets_with_embeddings = db.execute("SELECT COUNT(DISTINCT tweet_id) FROM embeddings").fetchone()[0]

        concepts_with_centroids = db.execute("SELECT COUNT(*) FROM concept_embeddings").fetchone()[0]
        with_positions = db.execute("SELECT COUNT(*) FROM concept_embeddings WHERE x IS NOT NULL").fetchone()[0]

        print(f"Tweets (non-RT): {total}")
        print(f"Embeddable: {embeddable} (excluded: {excluded})")
        print(f"Tweets with embeddings: {tweets_with_embeddings} ({100*tweets_with_embeddings/embeddable:.1f}% of embeddable)")
        print(f"Total embeddings: {total_embeddings}")
        print("  By component:")
        for r in by_component:
            print(f"    {r['component']}: {r['cnt']}")
        print(f"Concept centroids: {concepts_with_centroids}")
        print(f"With 3D positions: {with_positions}")

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
