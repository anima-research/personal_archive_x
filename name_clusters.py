#!/usr/bin/env python3
"""
Auto-name emergent tweet clusters by finding archetypal tweets
and asking an LLM to identify the pattern.
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict

from db import get_db
from embeddings import blob_to_vector, get_openai_client

# Use Claude for naming (better at pattern recognition)
import anthropic


def get_anthropic_client():
    """Load Anthropic client."""
    api_keys_path = Path(__file__).parent.parent / "sensitive_data" / "API_KEYS.txt"
    with open(api_keys_path) as f:
        content = f.read()
    for line in content.split('\n'):
        if 'anthropic_api_key' in line:
            # Parse the JSON-ish format
            key = line.split('"')[-2]
            return anthropic.Anthropic(api_key=key)
    raise ValueError("Anthropic key not found")


def load_cluster_tweets(db):
    """Load tweets grouped by cluster with their embeddings."""
    rows = db.execute("""
        SELECT tc.cluster_id, tc.tweet_id, t.text, e.vector
        FROM tweet_clusters tc
        JOIN tweets t ON t.id = tc.tweet_id
        JOIN embeddings e ON e.tweet_id = tc.tweet_id
        WHERE tc.cluster_id >= 0
    """).fetchall()

    clusters = defaultdict(list)
    for r in rows:
        clusters[r['cluster_id']].append({
            'id': r['tweet_id'],
            'text': r['text'],
            'vector': blob_to_vector(r['vector'])
        })

    return clusters


def find_archetypal_tweets(tweets, n=7):
    """Find tweets closest to the cluster centroid."""
    vectors = np.array([t['vector'] for t in tweets])
    centroid = vectors.mean(axis=0)

    # Compute distances to centroid
    distances = np.linalg.norm(vectors - centroid, axis=1)

    # Sort by distance and return closest
    indices = np.argsort(distances)[:n]
    return [tweets[i] for i in indices]


def name_cluster(client, tweets, cluster_id, existing_concepts=None):
    """Ask Claude to name the pattern in these tweets."""
    tweet_texts = "\n\n---\n\n".join([
        f"Tweet {i+1}: {t['text'][:500]}"
        for i, t in enumerate(tweets)
    ])

    concept_hint = ""
    if existing_concepts:
        concept_hint = f"\n\nExisting concept tags that appear in this cluster: {', '.join(existing_concepts[:10])}"

    prompt = f"""These tweets are the most central/archetypal members of an emergent cluster found by HDBSCAN clustering on tweet embeddings. They represent a coherent pattern in semantic space.

{tweet_texts}
{concept_hint}

What underlying pattern, theme, or concept connects these tweets?

Respond with:
1. A short name (2-5 words, lowercase, hyphenated like "model-introspection" or "rlhf-skepticism")
2. A one-sentence description of what this cluster captures

Format:
NAME: [your-name-here]
DESCRIPTION: [your description]"""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text

    # Parse response
    name = ""
    description = ""
    for line in text.split('\n'):
        if line.startswith('NAME:'):
            name = line.replace('NAME:', '').strip()
        elif line.startswith('DESCRIPTION:'):
            description = line.replace('DESCRIPTION:', '').strip()

    return name, description


def get_cluster_concepts(db, cluster_id):
    """Get existing concept tags for tweets in this cluster."""
    rows = db.execute("""
        SELECT c.name, COUNT(*) as cnt
        FROM tweet_clusters tc
        JOIN tweet_concepts tco ON tco.tweet_id = tc.tweet_id
        JOIN concepts c ON c.id = tco.concept_id
        WHERE tc.cluster_id = ?
        GROUP BY c.id
        ORDER BY cnt DESC
        LIMIT 10
    """, (cluster_id,)).fetchall()
    return [r['name'] for r in rows]


def main():
    db = get_db()
    client = get_anthropic_client()

    print("Loading cluster tweets...")
    clusters = load_cluster_tweets(db)
    print(f"Loaded {len(clusters)} clusters")

    # Sort by size
    sorted_clusters = sorted(clusters.items(), key=lambda x: -len(x[1]))

    results = []

    for cluster_id, tweets in sorted_clusters[:50]:  # Top 50 clusters
        print(f"\nCluster {cluster_id} ({len(tweets)} tweets)...")

        # Find archetypal tweets
        archetypal = find_archetypal_tweets(tweets, n=7)

        # Get existing concepts
        existing = get_cluster_concepts(db, cluster_id)

        # Name it
        name, description = name_cluster(client, archetypal, cluster_id, existing)

        print(f"  -> {name}")
        print(f"     {description}")

        results.append({
            'cluster_id': cluster_id,
            'size': len(tweets),
            'name': name,
            'description': description,
            'existing_concepts': existing,
            'archetypal_tweets': [t['text'][:200] for t in archetypal[:3]]
        })

    # Save results
    out_path = Path(__file__).parent / "cluster_names.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n\nSaved {len(results)} cluster names to {out_path}")

    # Also update cluster_data.json with names
    cluster_data_path = Path(__file__).parent / "cluster_data.json"
    with open(cluster_data_path) as f:
        cluster_data = json.load(f)

    name_map = {r['cluster_id']: r for r in results}
    for c in cluster_data['clusters']:
        if c['id'] in name_map:
            c['auto_name'] = name_map[c['id']]['name']
            c['auto_description'] = name_map[c['id']]['description']

    with open(cluster_data_path, 'w') as f:
        json.dump(cluster_data, f, indent=2, ensure_ascii=False)

    print("Updated cluster_data.json with auto-names")


if __name__ == '__main__':
    main()
