#!/usr/bin/env python3
"""
MCP server for querying the tweet archive.

Exposes the archived tweets, tagged with concepts,
with rich connection data (quotes, replies, threads, concept co-occurrence).
"""

import os
import sys
import json
import random
from pathlib import Path
from collections import defaultdict

# Add parent directory to path for db import
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
import db
import embeddings

import logging

from mcp.server import Server
from mcp.types import Tool, TextContent
from mcp.server.stdio import stdio_server

# MCP tool-call logging (shared with server.py's audit logger)
mcp_logger = logging.getLogger('archive.audit')

# Initialize
server = Server(
    name=config.archive.short_name,
    version="1.1.0",
    instructions=f"""Twitter/X archive of @{config.account.username} ({config.account.display_name}). Use stats() for current counts and time range.

Data: original tweets, retweets, and quoted external tweets. Each tweet may have
images with AI-generated transcriptions, concept tags (two tagging generations),
model name tags, and embeddings for semantic search.

Structure: tweets connect via replies, quote-tweets, and threads. Concepts connect
via co-occurrence in a graph with Louvain clusters.

Tools: stats() for overview, search_archive() for keywords, semantic_search() for
meaning-based search, get_concept() and list_models() for tag exploration,
random_tweet() for discovery, get_tweet_context() for discourse around a tweet."""
)

DATA_DIR = Path(os.environ.get('DATA_DIR', str(Path(__file__).parent.parent)))
ARCHIVE_DIR = Path(__file__).parent.parent

_conn = None

def get_conn():
    global _conn
    if _conn is None:
        db_path = DATA_DIR / config.db_filename
        _conn = db.get_db(str(db_path), read_only=True)
    return _conn

# Backward compat: module-level `conn` accessed via property isn't possible,
# so we patch it after first use. Tools should call get_conn().
conn = None  # Will be set on first tool call

# Load cluster data for explore_cluster and list_clusters
GRAPH_DATA_PATH = DATA_DIR / "graph_data.json"
if not GRAPH_DATA_PATH.exists():
    GRAPH_DATA_PATH = ARCHIVE_DIR / "graph_data.json"
_graph_data = None

def get_graph_data():
    global _graph_data
    if _graph_data is None:
        with open(GRAPH_DATA_PATH) as f:
            _graph_data = json.load(f)
    return _graph_data


def format_tweet(tweet: dict, include_transcriptions: bool = True) -> str:
    """Format a tweet for display."""
    lines = []

    # Header
    date = tweet.get('timestamp', '')[:10] if tweet.get('timestamp') else 'unknown'
    fav = tweet.get('favorite_count', 0)
    lines.append(f"[{tweet['id']}] {date} ({fav} fav)")

    # URLs
    base_url = os.environ.get('BASE_URL', 'http://localhost:8765')
    lines.append(config.tweet_url(tweet['id']))
    lines.append(f"{base_url}/tweet.html?id={tweet['id']}")
    lines.append("")

    # Text
    lines.append(tweet['text'])

    # Transcriptions (image content)
    if include_transcriptions and tweet.get('transcriptions'):
        for tr in tweet['transcriptions']:
            lines.append(f"\n[Image {tr['image_index']}]:")
            lines.append(tr.get('transcription', ''))

    # Concepts
    if tweet.get('concepts'):
        concept_names = [c['name'] for c in tweet['concepts']]
        lines.append(f"\nConcepts: {', '.join(concept_names)}")

    return '\n'.join(lines)


def format_tweet_preview(tweet: dict, max_len: int = 280) -> str:
    """Format a compact tweet preview."""
    date = tweet.get('timestamp', '')[:10] if tweet.get('timestamp') else ''
    text = tweet['text'].replace('\n', ' ')
    if len(text) > max_len:
        text = text[:max_len] + "..."

    # Add metadata hints
    hints = []
    if tweet.get('has_media'):
        hints.append("has images")
    if tweet.get('thread_id') and tweet.get('thread_id') != tweet.get('id'):
        hints.append("in thread")
    hint_str = f" [{', '.join(hints)}]" if hints else ""

    return f"[{tweet['id']}] {date}{hint_str} - {text}"


# === Tool definitions ===

@server.list_tools()
async def list_tools():
    return [
        Tool(
            name="search_archive",
            description="Full-text search across tweets and image transcriptions. Returns matching tweets with previews.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (supports FTS5 syntax: AND, OR, NOT, phrases in quotes)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum results to return",
                        "default": 20
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="semantic_search",
            description="Semantic/fuzzy search using embeddings. Finds tweets by meaning, not just keywords. Good for exploring themes or finding conceptually similar content. Searches across tweet text, image transcriptions, and quoted tweets separately — results show which component matched (text=author's words, transcript=screenshot content, quoted=quoted tweet).",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language query describing what you're looking for"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum results to return",
                        "default": 20
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="get_tweet_context",
            description="Get full discourse context around a tweet: the tweet itself, what it quotes, what quotes it, replies, thread siblings, and related concepts.",
            inputSchema={
                "type": "object",
                "properties": {
                    "tweet_id": {
                        "type": "string",
                        "description": "The tweet ID (numeric string)"
                    }
                },
                "required": ["tweet_id"]
            }
        ),
        Tool(
            name="get_concept",
            description="Get a concept with sample tweets and related concepts (by co-occurrence).",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept_name": {
                        "type": "string",
                        "description": "The concept name"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum tweets to return",
                        "default": 20
                    }
                },
                "required": ["concept_name"]
            }
        ),
        Tool(
            name="explore_cluster",
            description="Get all concepts in a Louvain cluster, sorted by size. Use list_clusters() first to see available clusters.",
            inputSchema={
                "type": "object",
                "properties": {
                    "cluster_id": {
                        "type": "integer",
                        "description": "The cluster ID (0-30)"
                    }
                },
                "required": ["cluster_id"]
            }
        ),
        Tool(
            name="find_related",
            description="Find tweets that share concepts with a given tweet. Good for finding thematically similar content.",
            inputSchema={
                "type": "object",
                "properties": {
                    "tweet_id": {
                        "type": "string",
                        "description": "The tweet ID to find relatives for"
                    },
                    "min_shared_concepts": {
                        "type": "integer",
                        "description": "Minimum shared concepts to include",
                        "default": 2
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum results",
                        "default": 20
                    }
                },
                "required": ["tweet_id"]
            }
        ),
        Tool(
            name="list_clusters",
            description="List all 31 Louvain clusters with their top concepts. Good starting point for exploration.",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="random_tweet",
            description="Get a random tweet for serendipitous discovery. Can filter by concept or media presence.",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept": {
                        "type": "string",
                        "description": "Optional: only tweets with this concept"
                    },
                    "has_images": {
                        "type": "boolean",
                        "description": "Optional: only tweets with images",
                        "default": False
                    }
                }
            }
        ),
        Tool(
            name="get_thread",
            description="Get all tweets in a thread, ordered chronologically.",
            inputSchema={
                "type": "object",
                "properties": {
                    "thread_id": {
                        "type": "string",
                        "description": "The thread ID (usually the first tweet's ID)"
                    }
                },
                "required": ["thread_id"]
            }
        ),
        Tool(
            name="stats",
            description="Get database statistics: total tweets, concepts, coverage, etc.",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="get_concept_cluster",
            description="Given a concept, find its cluster and return all sibling concepts with their sizes. Great for discovering thematically related concepts.",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept_name": {
                        "type": "string",
                        "description": "The concept name to find the cluster for"
                    }
                },
                "required": ["concept_name"]
            }
        ),
        Tool(
            name="concept_tweets_timerange",
            description="Get tweets tagged with a concept within a specific time period. Useful for seeing how themes evolved over time.",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept_name": {
                        "type": "string",
                        "description": "The concept name"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date (YYYY-MM-DD format)"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date (YYYY-MM-DD format)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum tweets to return",
                        "default": 20
                    }
                },
                "required": ["concept_name"]
            }
        ),
        Tool(
            name="list_models",
            description="List all model names tagged in the archive with tweet counts. Shows which AI models are discussed.",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="browse_timeline",
            description="Browse tweets by date range. No concept or keyword required — just returns tweets from the given period.",
            inputSchema={
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Start date (YYYY-MM-DD format)"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date (YYYY-MM-DD format)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum tweets to return",
                        "default": 20
                    }
                },
                "required": ["start_date"]
            }
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    global conn
    if conn is None:
        conn = get_conn()
    # Log tool calls (arguments summarized to avoid huge logs)
    arg_summary = {k: (v[:80] + '...' if isinstance(v, str) and len(v) > 80 else v) for k, v in arguments.items()}
    mcp_logger.info(f"MCP tool={name} args={arg_summary}")
    try:
        if name == "search_archive":
            query = arguments["query"]
            limit = arguments.get("limit", 20)

            results = db.search(conn, query, limit)

            if not results:
                return [TextContent(type="text", text=f"No results for: {query}")]

            lines = [f"Found {len(results)} results for '{query}':\n"]
            for t in results:
                lines.append(format_tweet_preview(t))

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "semantic_search":
            query = arguments["query"]
            limit = arguments.get("limit", 20)

            results = embeddings.semantic_search(conn, query, limit,
                                                    exclude_components=['summary'])

            if not results:
                return [TextContent(type="text", text=f"No results for semantic query: {query}")]

            lines = [f"Semantic search for: '{query}'\n"]
            lines.append(f"Found {len(results)} similar tweets (by embedding similarity):\n")

            for r in results:
                text = r['text'].replace('\n', ' ')
                if len(text) > 280:
                    text = text[:280] + "..."
                comp = r.get('matched_component', 'combined')
                # Show which component matched: text=author's words, transcript=image content, quoted=quoted tweet
                lines.append(f"[{r['similarity']:.3f}] [{comp}] [{r['id']}] {r['timestamp'][:10] if r.get('timestamp') else ''}")
                lines.append(f"  {text}")
                lines.append("")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "get_tweet_context":
            tweet_id = arguments["tweet_id"]
            tweet = db.get_tweet(conn, tweet_id)

            if not tweet:
                return [TextContent(type="text", text=f"Tweet not found: {tweet_id}")]

            lines = ["=== MAIN TWEET ==="]
            lines.append(format_tweet(tweet))

            # What this tweet quotes
            quoted = db.get_quoted_by(conn, tweet_id)
            if quoted:
                lines.append("\n\n=== QUOTES (this tweet quotes) ===")
                lines.append(format_tweet(quoted))

            # What quotes this tweet
            quotes_of = db.get_quotes_of(conn, tweet_id)
            if quotes_of:
                lines.append(f"\n\n=== QUOTED BY ({len(quotes_of)} tweets quote this) ===")
                for t in quotes_of:
                    full = db.get_tweet(conn, t['id'])
                    lines.append(format_tweet_preview(full or t))

            # Thread siblings
            if tweet.get('thread_id') and tweet['thread_id'] != tweet['id']:
                thread = db.get_thread(conn, tweet['thread_id'])
                if len(thread) > 1:
                    lines.append(f"\n\n=== THREAD ({len(thread)} tweets) ===")
                    for t in thread:
                        marker = ">>> " if t['id'] == tweet_id else "    "
                        lines.append(f"{marker}{format_tweet_preview(t)}")

            # Replies (tweets that reply to this one)
            replies = conn.execute(
                "SELECT * FROM tweets WHERE in_reply_to_id = ? ORDER BY timestamp",
                (tweet_id,)
            ).fetchall()
            if replies:
                lines.append(f"\n\n=== REPLIES ({len(replies)}) ===")
                for r in replies:
                    lines.append(format_tweet_preview(dict(r)))

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "get_concept":
            concept_name = arguments["concept_name"]
            limit = arguments.get("limit", 20)

            # Get concept info
            concept_row = conn.execute(
                "SELECT * FROM concepts WHERE name = ?",
                (concept_name,)
            ).fetchone()

            if not concept_row:
                # Try fuzzy match
                similar = conn.execute(
                    "SELECT name FROM concepts WHERE name LIKE ? LIMIT 5",
                    (f"%{concept_name}%",)
                ).fetchall()
                suggestions = [r['name'] for r in similar]
                return [TextContent(type="text", text=f"Concept not found: {concept_name}\n\nDid you mean: {', '.join(suggestions)}" if suggestions else f"Concept not found: {concept_name}")]

            concept = dict(concept_row)

            # Get total count and sample tweets
            total_count = db.concept_tweet_count(conn, concept_name)
            tweets = db.concept_tweets(conn, concept_name, limit)

            # Get related concepts (by co-occurrence across all tag sources)
            all_names = db.resolve_model_aliases(conn, concept_name)
            ph = ','.join('?' * len(all_names))
            # Get tweet IDs for this concept from all sources
            tweet_ids_query = f"""
                SELECT tc.tweet_id FROM tweet_concepts tc
                JOIN concepts c ON c.id = tc.concept_id WHERE c.name IN ({ph})
                UNION
                SELECT tv.tweet_id FROM tweet_concepts_v2 tv
                JOIN concepts c ON c.id = tv.concept_id WHERE c.name IN ({ph}) AND tv.concept_id > 0
                UNION
                SELECT tm.tweet_id FROM tweet_models tm WHERE tm.model_name IN ({ph})
            """
            # Find co-occurring concepts
            related = conn.execute(f"""
                SELECT c2.name, COUNT(DISTINCT src.tweet_id) as shared
                FROM ({tweet_ids_query}) src
                JOIN tweet_concepts tc2 ON tc2.tweet_id = src.tweet_id
                JOIN concepts c2 ON c2.id = tc2.concept_id
                WHERE c2.name NOT IN ({ph})
                GROUP BY c2.id
                ORDER BY shared DESC
                LIMIT 10
            """, (*all_names, *all_names, *all_names, *all_names)).fetchall()

            # Get cluster
            graph = get_graph_data()
            cluster = None
            for node in graph.get('nodes', []):
                if node.get('name') == concept_name:
                    cluster = node.get('cluster')
                    break

            lines = [f"=== {concept_name} ==="]
            if concept.get('description'):
                lines.append(concept['description'])
            lines.append(f"\nTweets: {total_count}")
            if cluster is not None:
                lines.append(f"Cluster: {cluster}")
            base_url = os.environ.get('BASE_URL', 'http://localhost:8765')
            lines.append(f"Graph: {base_url}/concepts.html?open={concept_name}")

            if related:
                lines.append(f"\nRelated concepts: {', '.join(r['name'] for r in related)}")

            lines.append(f"\n\n=== Sample tweets ({len(tweets)} of {total_count}) ===")
            for t in tweets[:limit]:
                lines.append(format_tweet_preview(t))

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "explore_cluster":
            cluster_id = arguments["cluster_id"]
            graph = get_graph_data()

            # Find all concepts in this cluster
            cluster_concepts = [
                node for node in graph.get('nodes', [])
                if node.get('cluster') == cluster_id
            ]

            if not cluster_concepts:
                return [TextContent(type="text", text=f"Cluster {cluster_id} not found or empty. Valid clusters: 0-30")]

            # Sort by size
            cluster_concepts.sort(key=lambda x: x.get('size', 0), reverse=True)

            lines = [f"=== Cluster {cluster_id} ({len(cluster_concepts)} concepts) ===\n"]

            for c in cluster_concepts:
                size = c.get('size', 0)
                desc = c.get('description', '')
                lines.append(f"  {c['name']} ({size} tweets) - {desc}")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "find_related":
            tweet_id = arguments["tweet_id"]
            min_shared = arguments.get("min_shared_concepts", 2)
            limit = arguments.get("limit", 20)

            # Get source tweet's concepts
            source = db.get_tweet(conn, tweet_id)
            if not source:
                return [TextContent(type="text", text=f"Tweet not found: {tweet_id}")]

            if not source.get('concepts'):
                return [TextContent(type="text", text=f"Tweet has no concepts tagged")]

            source_concepts = {c['name'] for c in source['concepts']}

            # Find tweets sharing concepts (across all tag sources)
            sc_ph = ','.join('?' * len(source_concepts))
            sc_list = list(source_concepts)
            related = conn.execute(f"""
                SELECT t.id, t.text, t.timestamp, t.favorite_count,
                       GROUP_CONCAT(DISTINCT tag_name) as shared_concepts,
                       COUNT(DISTINCT tag_name) as shared_count
                FROM tweets t
                JOIN (
                    SELECT tc.tweet_id, c.name as tag_name FROM tweet_concepts tc
                    JOIN concepts c ON c.id = tc.concept_id WHERE c.name IN ({sc_ph})
                    UNION
                    SELECT tv.tweet_id, c.name FROM tweet_concepts_v2 tv
                    JOIN concepts c ON c.id = tv.concept_id WHERE c.name IN ({sc_ph}) AND tv.concept_id > 0
                    UNION
                    SELECT tm.tweet_id, tm.model_name FROM tweet_models tm WHERE tm.model_name IN ({sc_ph})
                ) tags ON tags.tweet_id = t.id
                WHERE t.id != ?
                GROUP BY t.id
                HAVING shared_count >= ?
                ORDER BY shared_count DESC, t.favorite_count DESC
                LIMIT ?
            """, sc_list + sc_list + sc_list + [tweet_id, min_shared, limit]).fetchall()

            if not related:
                return [TextContent(type="text", text=f"No tweets share {min_shared}+ concepts with this tweet")]

            lines = [f"=== Tweets related to {tweet_id} ==="]
            lines.append(f"Source concepts: {', '.join(source_concepts)}\n")

            for r in related:
                text = r['text'].replace('\n', ' ')
                if len(text) > 280:
                    text = text[:280] + "..."
                lines.append(f"[{r['id']}] {r['shared_count']} shared concepts: {r['shared_concepts']}")
                lines.append(f"  {text}")
                lines.append("")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "list_clusters":
            graph = get_graph_data()

            # Group concepts by cluster
            clusters = defaultdict(list)
            for node in graph.get('nodes', []):
                cluster = node.get('cluster')
                if cluster is not None:
                    clusters[cluster].append(node)

            # Sort clusters by total tweet count
            cluster_sizes = []
            for cid, concepts in clusters.items():
                total = sum(c.get('size', 0) for c in concepts)
                top_concepts = sorted(concepts, key=lambda x: x.get('size', 0), reverse=True)[:5]
                cluster_sizes.append((cid, total, len(concepts), top_concepts))

            cluster_sizes.sort(key=lambda x: x[1], reverse=True)

            lines = [f"=== {len(clusters)} Louvain Clusters ===\n"]

            for cid, total, count, top in cluster_sizes:
                top_names = ', '.join(c['name'] for c in top)
                lines.append(f"Cluster {cid}: {count} concepts, {total} tweets")
                lines.append(f"  Top: {top_names}")
                lines.append("")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "random_tweet":
            concept = arguments.get("concept")
            has_images = arguments.get("has_images", False)

            # Build query (exclude retweets by default)
            if concept:
                all_names = db.resolve_model_aliases(conn, concept)
                ph = ','.join('?' * len(all_names))
                query = f"""
                    SELECT t.* FROM tweets t
                    WHERE t.id IN (
                        SELECT tc.tweet_id FROM tweet_concepts tc
                        JOIN concepts c ON c.id = tc.concept_id WHERE c.name IN ({ph})
                        UNION
                        SELECT tv.tweet_id FROM tweet_concepts_v2 tv
                        JOIN concepts c ON c.id = tv.concept_id WHERE c.name IN ({ph}) AND tv.concept_id > 0
                        UNION
                        SELECT tm.tweet_id FROM tweet_models tm WHERE tm.model_name IN ({ph})
                    ) AND t.is_retweet = 0 AND COALESCE(t.is_external, 0) = 0
                """
                params = list(all_names) * 3
                if has_images:
                    query += " AND t.has_media = 1"
                query += " ORDER BY RANDOM() LIMIT 1"
                row = conn.execute(query, params).fetchone()
            else:
                query = """SELECT * FROM tweets WHERE is_retweet = 0 AND COALESCE(is_external, 0) = 0"""
                if has_images:
                    query += " AND has_media = 1"
                # Only from tagged tweets for more interesting results
                query += """ AND id IN (
                    SELECT DISTINCT tweet_id FROM tweet_concepts
                    UNION SELECT DISTINCT tweet_id FROM tweet_concepts_v2 WHERE concept_id > 0
                    UNION SELECT DISTINCT tweet_id FROM tweet_models
                )"""
                query += " ORDER BY RANDOM() LIMIT 1"
                row = conn.execute(query).fetchone()

            if not row:
                return [TextContent(type="text", text="No matching tweets found")]

            tweet = db.get_tweet(conn, row['id'])
            return [TextContent(type="text", text=format_tweet(tweet))]

        elif name == "get_thread":
            thread_id = arguments["thread_id"]
            thread = db.get_thread(conn, thread_id)

            if not thread:
                return [TextContent(type="text", text=f"Thread not found: {thread_id}")]

            lines = [f"=== Thread ({len(thread)} tweets) ===\n"]

            for i, t in enumerate(thread, 1):
                lines.append(f"--- {i}/{len(thread)} ---")
                lines.append(format_tweet(t, include_transcriptions=False))
                lines.append("")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "stats":
            s = db.stats(conn)

            lines = [
                f"=== {config.archive.name} ===",
                f"Twitter/X archive of @{config.account.username}",
                f"Time range: {s['earliest'][:10]} to {s['latest'][:10]}",
                "",
                "Tweets:",
                f"  {s['tweets_original']:,} original tweets",
                f"  {s['tweets_external']:,} external (quoted by @{config.account.username}, by other authors)",
                f"  {s['tweets_retweets']:,} retweets",
                f"  {s['tweets_total']:,} total rows",
                "",
                "Media:",
                f"  {s['with_media']:,} tweets with images/video",
                f"  {s['transcriptions']:,} image transcriptions (AI-generated text descriptions)",
                "",
                "Tags:",
                f"  {s['concepts']:,} concept tags (thematic labels)",
                f"  {s['model_names']} model names (AI models discussed)",
                f"  {s['tagged_any']:,} tweets tagged with at least one concept or model",
                "",
                "Embeddings:",
                f"  {s['embeddings']:,} tweets with vector embeddings (semantic search)",
                "",
                "Structure:",
                f"  {s['threads']:,} multi-tweet threads",
                f"  {s['quotes']:,} quote-tweet relationships",
                f"  {s['notes']:,} community notes (long-form)",
            ]

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "get_concept_cluster":
            concept_name = arguments["concept_name"]
            graph = get_graph_data()

            # Find the concept's cluster
            target_cluster = None
            for node in graph.get('nodes', []):
                if node.get('name') == concept_name:
                    target_cluster = node.get('cluster')
                    break

            if target_cluster is None:
                # Try fuzzy match
                similar = [n['name'] for n in graph.get('nodes', []) if concept_name.lower() in n.get('name', '').lower()][:5]
                return [TextContent(type="text", text=f"Concept not found: {concept_name}\n\nSimilar: {', '.join(similar)}" if similar else f"Concept not found: {concept_name}")]

            # Get all concepts in this cluster
            cluster_concepts = [
                node for node in graph.get('nodes', [])
                if node.get('cluster') == target_cluster
            ]
            cluster_concepts.sort(key=lambda x: x.get('size', 0), reverse=True)

            lines = [f"=== Cluster {target_cluster} (contains '{concept_name}') ==="]
            lines.append(f"{len(cluster_concepts)} concepts in this thematic cluster:\n")

            for c in cluster_concepts:
                marker = ">>>" if c['name'] == concept_name else "   "
                size = c.get('size', 0)
                desc = c.get('description', '')
                lines.append(f"{marker} {c['name']} ({size} tweets) - {desc}")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "concept_tweets_timerange":
            concept_name = arguments["concept_name"]
            start_date = arguments.get("start_date")
            end_date = arguments.get("end_date")
            limit = arguments.get("limit", 20)

            # Build query with alias resolution across all tag sources
            all_names = db.resolve_model_aliases(conn, concept_name)
            ph = ','.join('?' * len(all_names))
            query = f"""
                SELECT t.* FROM tweets t
                WHERE t.id IN (
                    SELECT tc.tweet_id FROM tweet_concepts tc
                    JOIN concepts c ON c.id = tc.concept_id WHERE c.name IN ({ph})
                    UNION
                    SELECT tv.tweet_id FROM tweet_concepts_v2 tv
                    JOIN concepts c ON c.id = tv.concept_id WHERE c.name IN ({ph}) AND tv.concept_id > 0
                    UNION
                    SELECT tm.tweet_id FROM tweet_models tm WHERE tm.model_name IN ({ph})
                ) AND t.is_retweet = 0 AND COALESCE(t.is_external, 0) = 0
            """
            params = list(all_names) * 3

            if start_date:
                query += " AND t.timestamp >= ?"
                params.append(start_date)
            if end_date:
                query += " AND t.timestamp <= ?"
                params.append(end_date + " 23:59:59")  # Include full end day

            query += " ORDER BY t.timestamp ASC LIMIT ?"
            params.append(limit)

            rows = conn.execute(query, params).fetchall()

            if not rows:
                date_range = ""
                if start_date and end_date:
                    date_range = f" between {start_date} and {end_date}"
                elif start_date:
                    date_range = f" after {start_date}"
                elif end_date:
                    date_range = f" before {end_date}"
                return [TextContent(type="text", text=f"No tweets with concept '{concept_name}'{date_range}")]

            date_range = ""
            if start_date and end_date:
                date_range = f" ({start_date} to {end_date})"
            elif start_date:
                date_range = f" (from {start_date})"
            elif end_date:
                date_range = f" (until {end_date})"

            lines = [f"=== {concept_name}{date_range} - {len(rows)} tweets ===\n"]

            for row in rows:
                tweet = db.get_tweet(conn, row['id'])
                lines.append(format_tweet_preview(tweet))

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "list_models":
            rows = conn.execute("""
                SELECT model_name, COUNT(*) as tweet_count
                FROM tweet_models
                WHERE model_name != '_none'
                GROUP BY model_name
                ORDER BY tweet_count DESC
            """).fetchall()

            lines = [f"=== {len(rows)} model names in archive ===\n"]
            for r in rows:
                lines.append(f"  {r['model_name']} ({r['tweet_count']} tweets)")

            lines.append(f"\nNote: Model names have aliases that resolve automatically.")
            lines.append("Use get_concept() with any model name to see tweets — aliases resolve automatically.")

            return [TextContent(type="text", text='\n'.join(lines))]

        elif name == "browse_timeline":
            start_date = arguments["start_date"]
            end_date = arguments.get("end_date")
            limit = arguments.get("limit", 20)

            query = """
                SELECT * FROM tweets
                WHERE is_retweet = 0 AND COALESCE(is_external, 0) = 0
                AND timestamp >= ?
            """
            params = [start_date]

            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date + " 23:59:59")

            query += " ORDER BY timestamp ASC LIMIT ?"
            params.append(limit)

            rows = conn.execute(query, params).fetchall()

            if not rows:
                return [TextContent(type="text", text=f"No tweets found from {start_date}" + (f" to {end_date}" if end_date else ""))]

            date_label = f"{start_date} to {end_date}" if end_date else f"from {start_date}"
            lines = [f"=== Timeline: {date_label} ({len(rows)} tweets) ===\n"]

            for row in rows:
                tweet = db.get_tweet(conn, row['id'])
                lines.append(format_tweet_preview(tweet))

            return [TextContent(type="text", text='\n'.join(lines))]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
