#!/usr/bin/env python3
"""
Compare emergent embedding clusters to human-tagged concepts.

Finds:
- Unnamed patterns (clusters with no dominant concept)
- Concepts that should be split (one concept spanning multiple clusters)
- Concepts that should be merged (multiple concepts in same cluster)
- Outlier tweets (far from their concept's centroid)
"""

from collections import Counter, defaultdict
from typing import Optional
from db import get_db
from embeddings import blob_to_vector, l2_normalize, pool_vectors

try:
    import numpy as np
except ImportError:
    np = None


def load_embeddings_with_concepts(db, component: Optional[str] = "text"):
    """Load deduplicated per-tweet embeddings with their concept tags (unified v1+v2).

    Excludes retweets and link-only tweets (no substantive content).

    Args:
        db: SQLite connection.
        component: Embedding component selection mode:
            - Specific component name (default ``"text"``): filter to that
              component so each tweet appears at most once.
            - ``"pool"`` or ``None``: pool all available components per tweet
              via L2-normalized mean so each tweet appears exactly once.
    """
    from db import get_model_names

    model_names = get_model_names(db)

    # Load embeddings (strictly deduplicated per tweet_id)
    if component is not None and component != "pool":
        rows = db.execute("""
            SELECT e.tweet_id, e.vector, t.text
            FROM embeddings e
            JOIN tweets t ON t.id = e.tweet_id
            WHERE t.embeddable = 1
              AND COALESCE(t.is_link_only, 0) = 0
              AND e.component = ?
            ORDER BY e.tweet_id
        """, (component,)).fetchall()
        tweet_vectors = [
            (r['tweet_id'], r['text'], l2_normalize(blob_to_vector(r['vector'])))
            for r in rows
        ]
    else:
        rows = db.execute("""
            SELECT e.tweet_id, e.vector, t.text
            FROM embeddings e
            JOIN tweets t ON t.id = e.tweet_id
            WHERE t.embeddable = 1 AND COALESCE(t.is_link_only, 0) = 0
            ORDER BY e.tweet_id, e.component
        """).fetchall()
        grouped_vecs = defaultdict(list)
        tweet_texts = {}
        for r in rows:
            tid = r['tweet_id']
            grouped_vecs[tid].append(blob_to_vector(r['vector']))
            tweet_texts[tid] = r['text']
        tweet_vectors = [
            (tid, tweet_texts[tid], pool_vectors(vecs, normalize=True))
            for tid, vecs in grouped_vecs.items()
        ]

    # Build unified concept map (v1 + v2, minus model names)
    tweet_concepts = {}
    for r in db.execute("""
        SELECT tc.tweet_id, c.name FROM tweet_concepts tc
        JOIN concepts c ON c.id = tc.concept_id
    """).fetchall():
        if r['name'] not in model_names:
            tweet_concepts.setdefault(r['tweet_id'], set()).add(r['name'])

    try:
        for r in db.execute("""
            SELECT tv.tweet_id, c.name FROM tweet_concepts_v2 tv
            JOIN concepts c ON c.id = tv.concept_id
            WHERE tv.concept_id > 0
        """).fetchall():
            if r['name'] not in model_names:
                tweet_concepts.setdefault(r['tweet_id'], set()).add(r['name'])
    except Exception:
        pass

    # Add model tags as concepts too (they're part of the semantic space)
    try:
        for r in db.execute("""
            SELECT tweet_id, model_name FROM tweet_models
            WHERE model_name NOT IN ('_none', '_error')
        """).fetchall():
            tweet_concepts.setdefault(r['tweet_id'], set()).add(r['model_name'])
    except Exception:
        pass

    data = []
    for tid, text, vec in tweet_vectors:
        concepts = sorted(tweet_concepts.get(tid, set()))
        data.append({
            'id': tid,
            'vector': vec,
            'text': text,
            'concepts': concepts
        })

    return data


def cluster_embeddings(data, min_cluster_size=15, min_samples=2, use_umap=True):
    """Run HDBSCAN clustering on embeddings."""
    import hdbscan

    vectors = np.array([d['vector'] for d in data])

    if use_umap:
        print(f"Reducing {len(vectors)} tweets to 50D with UMAP first...")
        import umap
        reducer = umap.UMAP(n_components=50, metric='cosine', random_state=42, n_jobs=-1)
        vectors = reducer.fit_transform(vectors)
        print("UMAP complete, clustering...")

    print(f"Clustering {len(vectors)} tweets...")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='eom'
    )

    labels = clusterer.fit_predict(vectors)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = sum(1 for l in labels if l == -1)

    print(f"Found {n_clusters} clusters, {n_noise} noise points ({100*n_noise/len(labels):.1f}%)")

    return labels, clusterer


def analyze_cluster_concepts(data, labels):
    """For each emergent cluster, find dominant concepts."""
    clusters = defaultdict(list)

    for i, label in enumerate(labels):
        if label >= 0:  # Exclude noise
            clusters[label].append(data[i])

    analysis = []
    for cluster_id, tweets in sorted(clusters.items(), key=lambda x: -len(x[1])):
        # Count concepts in this cluster
        concept_counts = Counter()
        for t in tweets:
            for c in t['concepts']:
                concept_counts[c] += 1

        # Tweets with no concepts
        untagged = sum(1 for t in tweets if not t['concepts'])

        top_concepts = concept_counts.most_common(5)

        analysis.append({
            'cluster_id': cluster_id,
            'size': len(tweets),
            'untagged': untagged,
            'top_concepts': top_concepts,
            'tweets': tweets
        })

    return analysis


def analyze_concept_spread(data, labels):
    """For each concept, see how spread it is across clusters."""
    concept_clusters = defaultdict(lambda: defaultdict(int))
    concept_total = Counter()

    for i, label in enumerate(labels):
        for c in data[i]['concepts']:
            concept_clusters[c][label] += 1
            concept_total[c] += 1

    analysis = []
    for concept, clusters in concept_clusters.items():
        if concept_total[concept] < 10:  # Skip tiny concepts
            continue

        # Calculate entropy / spread
        total = concept_total[concept]
        cluster_dist = [(cid, count, count/total) for cid, count in clusters.items() if cid >= 0]
        cluster_dist.sort(key=lambda x: -x[1])

        # How concentrated is this concept?
        top_cluster_frac = cluster_dist[0][2] if cluster_dist else 0
        n_clusters = len([c for c in cluster_dist if c[2] > 0.1])  # Clusters with >10%

        analysis.append({
            'concept': concept,
            'total': total,
            'n_clusters': n_clusters,
            'top_cluster_frac': top_cluster_frac,
            'distribution': cluster_dist[:5]
        })

    return analysis


def find_outlier_tweets(data, db):
    """Find tweets far from their concept centroids."""
    # Load concept centroids
    centroids = {}
    rows = db.execute("""
        SELECT c.name, ce.vector
        FROM concept_embeddings ce
        JOIN concepts c ON c.id = ce.concept_id
    """).fetchall()

    for r in rows:
        centroids[r['name']] = blob_to_vector(r['vector'])

    outliers = []
    for tweet in data:
        if not tweet['concepts']:
            continue

        # Distance to each of its concept centroids
        for concept in tweet['concepts']:
            if concept not in centroids:
                continue

            dist = np.linalg.norm(tweet['vector'] - centroids[concept])
            outliers.append({
                'tweet_id': tweet['id'],
                'concept': concept,
                'distance': dist,
                'text': tweet['text'][:200]
            })

    # Sort by distance
    outliers.sort(key=lambda x: -x['distance'])
    return outliers


def store_clusters(db, data, labels):
    """Store HDBSCAN cluster assignments and compute cluster metadata."""
    import json
    from db import init_db
    init_db(db)

    # Clear existing
    db.execute("DELETE FROM tweet_clusters")
    db.execute("DELETE FROM cluster_meta")

    # Store tweet -> cluster mapping (deduplicated per tweet_id)
    seen_ids = set()
    stored_count = 0
    for i, label in enumerate(labels):
        tid = data[i]['id']
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        db.execute(
            "INSERT OR REPLACE INTO tweet_clusters (tweet_id, cluster_id) VALUES (?, ?)",
            (tid, int(label))
        )
        stored_count += 1

    db.commit()
    print(f"Stored {stored_count} tweet cluster assignments")

    # Compute cluster metadata
    clusters = defaultdict(list)
    seen_meta_ids = set()

    for i, label in enumerate(labels):
        tid = data[i]['id']
        if tid in seen_meta_ids:
            continue
        seen_meta_ids.add(tid)
        if label >= 0:  # Exclude noise
            clusters[label].append(data[i])

    for cluster_id, tweets in clusters.items():
        # Top concepts
        concept_counts = Counter()
        for t in tweets:
            for c in t['concepts']:
                concept_counts[c] += 1
        top_concepts = [c for c, _ in concept_counts.most_common(5)]

        # Sample text (longest non-reply tweet)
        sample = max(
            [t for t in tweets if not t['text'].startswith('@')][:10] or tweets[:1],
            key=lambda t: len(t['text'])
        )
        sample_text = sample['text'][:300]

        db.execute("""
            INSERT INTO cluster_meta (cluster_id, size, top_concepts, sample_text)
            VALUES (?, ?, ?, ?)
        """, (int(cluster_id), len(tweets), json.dumps(top_concepts), sample_text))

    db.commit()
    print(f"Stored metadata for {len(clusters)} clusters")

    return clusters


def compute_cluster_positions(db):
    """Compute 3D positions for clusters using UMAP on their centroids."""
    import umap
    from embeddings import blob_to_vector

    # Load cluster centroids
    rows = db.execute("""
        SELECT cm.cluster_id, AVG(e.vector) as centroid
        FROM cluster_meta cm
        JOIN tweet_clusters tc ON tc.cluster_id = cm.cluster_id
        JOIN embeddings e ON e.tweet_id = tc.tweet_id
        GROUP BY cm.cluster_id
    """).fetchall()

    # Actually need to compute centroids manually since SQLite can't average BLOBs
    cluster_vectors = {}

    rows = db.execute("""
        SELECT tc.cluster_id, e.vector
        FROM tweet_clusters tc
        JOIN embeddings e ON e.tweet_id = tc.tweet_id
        WHERE tc.cluster_id >= 0
    """).fetchall()

    from collections import defaultdict
    vectors_by_cluster = defaultdict(list)
    for r in rows:
        vectors_by_cluster[r['cluster_id']].append(blob_to_vector(r['vector']))

    cluster_ids = sorted(vectors_by_cluster.keys())
    centroids = np.array([np.mean(vectors_by_cluster[cid], axis=0) for cid in cluster_ids])

    print(f"Computing UMAP positions for {len(cluster_ids)} cluster centroids...")

    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=min(15, len(cluster_ids) - 1),
        min_dist=0.1,
        metric='cosine',
        random_state=42
    )

    positions = reducer.fit_transform(centroids)

    # Normalize to same scale as concept positions
    positions = positions - positions.mean(axis=0)
    max_range = np.abs(positions).max()
    if max_range > 0:
        positions = positions / max_range * 500

    # Store positions
    for i, cluster_id in enumerate(cluster_ids):
        x, y, z = positions[i]
        db.execute("""
            UPDATE cluster_meta SET x = ?, y = ?, z = ?
            WHERE cluster_id = ?
        """, (float(x), float(y), float(z), cluster_id))

    db.commit()
    print(f"Stored 3D positions for {len(cluster_ids)} clusters")


def find_archetypal_tweets(db, cluster_id, n=10):
    """Find tweets closest to the cluster centroid."""
    from embeddings import blob_to_vector

    rows = db.execute("""
        SELECT tc.tweet_id, t.text, t.timestamp, t.favorite_count, e.vector
        FROM tweet_clusters tc
        JOIN tweets t ON t.id = tc.tweet_id
        JOIN embeddings e ON e.tweet_id = tc.tweet_id
        WHERE tc.cluster_id = ?
    """, (cluster_id,)).fetchall()

    if not rows:
        return []

    vectors = np.array([blob_to_vector(r['vector']) for r in rows])
    centroid = vectors.mean(axis=0)

    # Compute distances to centroid
    distances = np.linalg.norm(vectors - centroid, axis=1)

    # Sort by distance and return closest
    indices = np.argsort(distances)[:n]

    return [{
        'id': rows[i]['tweet_id'],
        'text': rows[i]['text'],
        'timestamp': rows[i]['timestamp'],
        'favorite_count': rows[i]['favorite_count'],
        'distance': float(distances[i])
    } for i in indices]


def compute_cluster_concept_similarity(db):
    """Compute cosine similarity between each cluster centroid and nearest concept centroid."""
    from embeddings import blob_to_vector

    # Load concept centroids
    concept_rows = db.execute("""
        SELECT c.name, ce.vector FROM concept_embeddings ce
        JOIN concepts c ON c.id = ce.concept_id
    """).fetchall()

    if not concept_rows:
        return {}

    concept_names = [r['name'] for r in concept_rows]
    concept_vecs = np.array([blob_to_vector(r['vector']) for r in concept_rows])
    concept_norms = np.linalg.norm(concept_vecs, axis=1)

    # Compute cluster centroids
    cluster_rows = db.execute("""
        SELECT tc.cluster_id, e.vector
        FROM tweet_clusters tc
        JOIN embeddings e ON e.tweet_id = tc.tweet_id
        WHERE tc.cluster_id >= 0
    """).fetchall()

    from collections import defaultdict
    vecs_by_cluster = defaultdict(list)
    for r in cluster_rows:
        vecs_by_cluster[r['cluster_id']].append(blob_to_vector(r['vector']))

    results = {}
    for cid, vecs in vecs_by_cluster.items():
        centroid = np.mean(vecs, axis=0)
        centroid_norm = np.linalg.norm(centroid)

        # Cosine similarity to all concept centroids
        sims = concept_vecs @ centroid / (concept_norms * centroid_norm)
        best_idx = np.argmax(sims)
        results[cid] = {
            'nearest_concept': concept_names[best_idx],
            'similarity': float(sims[best_idx])
        }

    return results


def export_cluster_data(db):
    """Export cluster data as JSON for visualization."""
    import json
    from pathlib import Path

    # Compute similarity to nearest concept centroid (for coloring)
    cluster_sims = compute_cluster_concept_similarity(db)

    rows = db.execute("""
        SELECT cluster_id, size, x, y, z, top_concepts, sample_text
        FROM cluster_meta
        WHERE cluster_id >= 0
        ORDER BY size DESC
    """).fetchall()

    clusters = []
    for r in rows:
        # Find archetypal tweets for this cluster (all of them, sorted by distance to centroid)
        archetypal = find_archetypal_tweets(db, r['cluster_id'], n=r['size'])

        sim_info = cluster_sims.get(r['cluster_id'], {})

        clusters.append({
            'id': r['cluster_id'],
            'size': r['size'],
            'x': r['x'],
            'y': r['y'],
            'z': r['z'],
            'top_concepts': json.loads(r['top_concepts']) if r['top_concepts'] else [],
            'sample_text': r['sample_text'],
            'archetypal_tweets': archetypal,
            'auto_name': sim_info.get('nearest_concept', ''),
            'auto_name_similarity': sim_info.get('similarity', 0),
        })

    # Also get tweet positions for scatter view (subsample if too many)
    tweet_rows = db.execute("""
        SELECT tc.tweet_id, tc.cluster_id, t.text
        FROM tweet_clusters tc
        JOIN tweets t ON t.id = tc.tweet_id
        WHERE tc.cluster_id >= 0
    """).fetchall()

    # We need 3D positions for individual tweets too
    # For now, just store cluster membership - we can compute positions on demand

    output = {
        'clusters': clusters,
        'tweet_count': len(tweet_rows),
        'noise_count': db.execute("SELECT COUNT(*) FROM tweet_clusters WHERE cluster_id = -1").fetchone()[0]
    }

    out_path = Path(__file__).parent / "cluster_data.json"
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Exported cluster data: {len(clusters)} clusters -> {out_path}")
    return out_path


def main():
    db = get_db()

    print("Loading embeddings...")
    data = load_embeddings_with_concepts(db)
    print(f"Loaded {len(data)} tweets")

    # Cluster
    labels, clusterer = cluster_embeddings(data)

    # Store results
    store_clusters(db, data, labels)
    compute_cluster_positions(db)
    export_cluster_data(db)

    # Analyze clusters
    print("\n" + "="*60)
    print("EMERGENT CLUSTERS (what the embedding space sees)")
    print("="*60 + "\n")

    cluster_analysis = analyze_cluster_concepts(data, labels)

    for ca in cluster_analysis[:15]:  # Top 15 clusters
        print(f"Cluster {ca['cluster_id']}: {ca['size']} tweets ({ca['untagged']} untagged)")
        if ca['top_concepts']:
            concepts_str = ', '.join(f"{c}({n})" for c, n in ca['top_concepts'])
            print(f"  Top concepts: {concepts_str}")
        else:
            print(f"  No tagged concepts - UNNAMED PATTERN")

        # Show sample tweets if mostly untagged
        if ca['untagged'] > ca['size'] * 0.5:
            print(f"  Sample tweets from unnamed cluster:")
            for t in ca['tweets'][:3]:
                print(f"    - {t['text'][:100]}...")
        print()

    # Analyze concept spread
    print("\n" + "="*60)
    print("SCATTERED CONCEPTS (might need splitting)")
    print("="*60 + "\n")

    concept_spread = analyze_concept_spread(data, labels)
    scattered = [c for c in concept_spread if c['n_clusters'] >= 3]
    scattered.sort(key=lambda x: -x['n_clusters'])

    for cs in scattered[:15]:
        print(f"{cs['concept']}: {cs['total']} tweets across {cs['n_clusters']} clusters")
        dist_str = ', '.join(f"c{cid}:{pct:.0%}" for cid, _, pct in cs['distribution'][:4])
        print(f"  Distribution: {dist_str}")
        print()

    # Find concentrated concepts
    print("\n" + "="*60)
    print("TIGHT CONCEPTS (well-defined)")
    print("="*60 + "\n")

    tight = [c for c in concept_spread if c['top_cluster_frac'] > 0.7 and c['total'] >= 20]
    tight.sort(key=lambda x: -x['top_cluster_frac'])

    for cs in tight[:10]:
        print(f"{cs['concept']}: {cs['total']} tweets, {cs['top_cluster_frac']:.0%} in one cluster")

    # Outliers
    print("\n" + "="*60)
    print("POTENTIAL MIS-TAGS (tweets far from concept centroid)")
    print("="*60 + "\n")

    outliers = find_outlier_tweets(data, db)

    for o in outliers[:10]:
        print(f"[{o['distance']:.2f}] {o['concept']}")
        print(f"  {o['text']}...")
        print()


if __name__ == '__main__':
    main()
