# Tweet Archive

A framework for building searchable, semantically-rich archives of Twitter/X accounts. Component embeddings, concept tagging, 3D visualization, curation tools, and an MCP server for AI sessions.

## What it builds

From a Twitter account, the pipeline produces:

- **Component embeddings** — separate vectors for tweet text, image transcriptions, and quoted content (Gemini 3072-dim via OpenRouter). Prevents signal dilution in semantic search.
- **Concept tagging** — three-layer system: v1 concepts (can create new), v2 concepts (fixed vocabulary), model name tags. LLM-powered (Opus for concepts, Haiku for models).
- **Image transcriptions** — OCR + description of screenshots via vision models. Core content for accounts that post screenshots of AI outputs.
- **3D concept graph** — UMAP projection of concept centroids, Louvain clustering, co-occurrence edges.
- **Full-text + semantic search** — keyword, concept filter, and meaning-based search, combinable with AND.

## Views

| Page | What it does |
|------|-------------|
| **Timeline** | Barcode view by density. Click any bar to read in context. |
| **Concepts** | 3D concept graph by semantic similarity. Edges are co-occurrence. |
| **Search** | Combined keyword + concept + semantic search with date range. |
| **Genesis** | Time-lapse of the conceptual universe growing from the first tweet. |
| **Tweet** | Single tweet with discourse context: parent, replies, thread, quoted-by, similar. |

## Quick start

```bash
# 1. Configure for your account
cp archive_config.json my_config.json
# Edit: username, display_name, user_id, prompts

# 2. Install
pip install -r requirements.txt

# 3. Start the server (needs a populated database)
python server.py
# → http://localhost:8765
```

## Configuration

All account-specific values live in `archive_config.json`:

```json
{
  "account": {
    "username": "twitter_handle",
    "display_name": "Display Name",
    "user_id": "numeric X user ID",
    "avatar_filename": "avatar.jpg"
  },
  "archive": {
    "name": "name shown in nav bar and page titles",
    "short_name": "url-safe-name (used for MCP server ID, localStorage keys)",
    "db_filename": "archive.db"
  },
  "prompts": {
    "account_context": "who this person is, for LLM tagging prompts (e.g. 'a researcher who studies X')",
    "archive_description": "what the tweets are about, for LLM context (e.g. 'posts about AI, screenshots of model outputs')"
  }
}
```

To archive a different account, edit this file. No code changes needed.

### Environment variables

| Variable | Purpose | Required |
|----------|---------|----------|
| `CURATOR_KEY` | Shared key for tag curation | No |
| `OPENROUTER_API_KEY` | For embeddings and semantic search | For pipeline |
| `ANTHROPIC_API_KEY` | For transcriptions and tagging | For pipeline |
| `DATA_DIR` | Data directory (DB, images, videos) | No (default: `.`) |
| `AUTH_PASS` | Basic auth password for web UI | No (open in dev) |
| `MCP_TOKEN` | Bearer token for MCP SSE access | No |

## Data pipeline

```
tweets → media → transcriptions → compound_length → tags → embeddings → centroids → UMAP → graph
```

| Script | Purpose | Model |
|--------|---------|-------|
| `fetch.py` | Fetch tweets from X API | — |
| `extract.py` | Download images and videos | — |
| `transcribe.py` | Image transcription (OCR + description) | Haiku 4.5 |
| `ingest.py` | Pipeline orchestrator | — |
| `tag.py` | V1 concept tagging | Opus 4.5 |
| `tag_v2.py` | V2 concept tagging (fixed vocabulary) | Opus 4.5 |
| `model_tag.py` | AI model name tagging | Haiku 4.5 |
| `embeddings.py` | Component embeddings + UMAP + centroids | Gemini |
| `cluster_analysis.py` | HDBSCAN clustering | — |

See [MAINTENANCE_GUIDE.md](MAINTENANCE_GUIDE.md) for detailed pipeline docs, schema reference, and troubleshooting.

## MCP server

The archive exposes an MCP server for AI sessions.

```bash
claude mcp add --transport sse <archive-name> <url>/mcp/sse
```

Tools: `stats`, `search_archive`, `semantic_search`, `get_concept`, `get_tweet_context`, `find_related`, `list_clusters`, `list_models`, `random_tweet`, `browse_timeline`.

## Curator tools

Trusted users can remove irrelevant concept tags while browsing. Edits are stored as a non-destructive delta layer — original data is untouched until reviewed and merged.

Activate by visiting any page with `?curator=<key>` (key from `CURATOR_KEY` env var).

## Deployment

Designed for Railway with a persistent volume.

```bash
railway up
```

## Built by

[Anima Labs](https://animalabs.ai)
