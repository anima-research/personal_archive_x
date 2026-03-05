# Tweet Archive — Maintenance Guide

A guide for maintaining a tweet archive instance. Written primarily for Claude instances but useful for any maintainer.

## Overview

The archive consists of:
- **SQLite database** (the SQLite database, filename set in `archive_config.json`) - tweets, transcriptions, embeddings, concepts, clusters
- **Images** (`images/`) - tweet images and video thumbnails (`*_thumb.jpg`)
- **Videos** (`videos/`) - downloaded video files
- **JSON exports** (`tweets_index.json`, `graph_data.json`, `cluster_data.json`)

## Key Scripts

| Script | Purpose | Model used |
|--------|---------|------------|
| `db.py` | Database operations, search, import/export, compound_length, genesis data | — |
| `fetch.py` | Fetch tweets from X API (incremental or backfill) | — |
| `extract.py` | Download images/videos, phase-based processing | — |
| `transcribe.py` | Transcribe images (OCR + description) | Haiku 4.5 (Gemini Flash fallback) |
| `tag.py` | V1 concept tagging (can create new concepts) | Opus 4.5 |
| `tag_v2.py` | V2 concept tagging (fixed vocabulary) | Opus 4.5 |
| `model_tag.py` | Model name tagging (specialized vocabulary) | Haiku 4.5 |
| `ingest.py` | Pipeline orchestrator: media → transcribe → compound_length | — |
| `embeddings.py` | Component embeddings, centroids, UMAP, search | Gemini (OpenRouter) |
| `cluster_analysis.py` | HDBSCAN clustering, cluster-concept similarity | — |
| `name_clusters.py` | LLM-based cluster naming (optional) | Sonnet 4 |
| `server.py` | Web server + API + MCP endpoint | — |

## Embedding Model

**Model:** `google/gemini-embedding-001` via OpenRouter (OpenAI-compatible API)
- 3072 dimensions
- Batch size: 100 (OpenRouter limit; 120+ fails silently)
- MAX_TEXT_LENGTH: 30000 chars (~20k tokens)
- Ranked 4th on MTEB as of Feb 2026

**Previous model:** `text-embedding-3-large` (OpenAI) — replaced Feb 5, 2026.

API key: Set `OPENROUTER_API_KEY` environment variable (or store in a local credentials file outside the repo).

## Component Embeddings

As of Feb 2026, embeddings are generated per-component rather than as a single combined blob. This improves semantic search by preventing signal dilution.

### Why components matter

The archive's core content is **screenshots of AI outputs** — the transcriptions are often more important than the tweet text itself. With a single combined embedding:
- A search for "claude refusing a request" might miss a screenshot of a refusal if the tweet's commentary dominates the embedding
- A search for something said in a quoted tweet gets diluted by the quoting tweet's text

### Component types

| Component | Source | When present |
|-----------|--------|--------------|
| `text` | Tweet text (stripped of leading @mentions) | Always (if non-empty) |
| `transcript` | Image transcriptions concatenated | If tweet has images with transcriptions |
| `quoted` | Quoted tweet's text + transcriptions | If tweet quotes another |
| `combined` | Legacy: all content concatenated | Old embeddings, kept for comparison |

### How search works

`semantic_search()` queries all components, keeps the **best-matching component per tweet**, and returns results with a `matched_component` field indicating what matched. A tweet appears once in results even if multiple components match.

### Commands

```bash
python embeddings.py embed-components    # Generate component embeddings
python embeddings.py embed               # Legacy combined embeddings
python embeddings.py stats               # Shows breakdown by component
python embeddings.py search "query"      # Shows [component] in results
```

### Migration

The schema change happened Feb 11, 2026. Old embeddings were migrated as `component='combined'`. To regenerate all as components:
```bash
python embeddings.py embed-components --force
```

## Data Quality: The `embeddable` Column

The `tweets.embeddable` column (INTEGER, default 1) controls which tweets enter embedding space. Tweets with `embeddable = 0` stay in the archive (visible in browsing, thread views) but are excluded from embeddings, semantic search, clustering, and concept centroids.

### Current exclusion rules

Tweets are marked `embeddable = 0` if ANY of:

1. **External tweets** (`is_external = 1`) — foreign tweets the account owner quoted; exist for context only
2. **Retweets** (`is_retweet = 1`)
3. **Link-only tweets** (`is_link_only = 1`, or text is just URLs/mentions with <10 chars of real content)
4. **Short context-free replies** — all of:
   - Is a reply to an external tweet (parent not in archive)
   - Not a quote tweet (no embedded context)
   - Solo (not part of a multi-tweet thread by the account owner)
   - Text < 200 chars

### Why these rules exist

Twitter replies to external tweets are missing their parent context. Short ones like "@user very" or "@user oh no" are meaningless fragments that cluster by interlocutor (@mention) rather than topic. Link-only tweets embed as noise since the URL text carries no semantic signal.

### Applying the rules

```sql
-- External (foreign quoted tweets)
UPDATE tweets SET embeddable = 0 WHERE is_external = 1;

-- Retweets
UPDATE tweets SET embeddable = 0 WHERE is_retweet = 1;

-- Link-only (flagged)
UPDATE tweets SET embeddable = 0 WHERE is_link_only = 1;

-- Link-only (unflagged, detected by content)
-- Use Python: strip URLs and @mentions, mark if <10 chars remain

-- Short context-free external replies
UPDATE tweets SET embeddable = 0
WHERE in_reply_to_id != ''
  AND in_reply_to_id NOT IN (SELECT id FROM tweets)
  AND (quotes_tweet_id IS NULL OR quotes_tweet_id = '')
  AND thread_id IN (
    SELECT thread_id FROM tweets GROUP BY thread_id HAVING COUNT(*) = 1
  )
  AND length(text) < 200;
```

### When to flip tweets back to embeddable

- If parent tweets are fetched and added to the archive (external replies become internal)
- If new Twitter archives are added (e.g. @anthrupad) that contain reply parents
- If image transcriptions provide sufficient context for a link-only tweet

## Embedding Pre-processing

Before embedding, tweet text is cleaned:

1. **Leading @mentions are stripped** — `re.sub(r'^(@\w+\s*)+', '', text)`. This prevents clustering by interlocutor. The stored tweet text is unchanged; only the text sent to the embedding API is cleaned.
2. **Quoted tweet text is appended** — `[Quoting]\n{quoted_text}` for tweets that quote another tweet in the archive.
3. **Image transcriptions are appended** — `[Image content]\n{transcription_text}` for tweets with images/videos.

This is implemented in `embeddings.py:get_tweets_to_embed()`.

## Compound Length

`compound_length` is a computed column on `tweets` that measures the total searchable content of a tweet. It drives tagging tier decisions and determines which tweets are worth spending API credits on.

### Formula

```
compound_length = text_length
                + SUM(LENGTH(transcription)) for this tweet's images
                + quoted_tweet.text_length
                + SUM(LENGTH(transcription)) for quoted tweet's images
```

It was reverse-engineered from existing data (Feb 2026) — the original computation script is lost. The formula is now in `db.py:compute_compound_length()`.

### Why it matters

A tweet saying "holy shit" with a 2,000-character screenshot transcription has `compound_length = 2009` — it's a rich document despite the short text. Without compound_length, tagging would skip it based on text_length alone.

### Tagging tiers

| compound_length | tag.py (v1) | tag_v2.py | model_tag.py |
|---|---|---|---|
| < 200 | Skip | Skip | Skip |
| 200-499 replies | Skip | Skip | Skip |
| 200-499 standalone | Existing concepts only | Skip | Skip |
| 500-999 | Existing concepts only | Tag | Tag |
| 1000+ | Full (new concepts + edits) | Tag | Tag |

**Implication for new tweets:** Don't compute compound_length until after transcriptions are done. Without them it's just text_length (max ~280 for Twitter), everything falls below 500, and you'd have to recompute anyway. Pipeline order:

1. Download media + transcribe
2. Compute compound_length (now includes transcription content)
3. Tag (tiers are correct from the start)

### Computing compound_length

```bash
python db.py compound-length    # Compute for tweets missing it (safe to re-run)
```

To recompute all (e.g., after adding transcriptions):
```python
import db
conn = db.get_db()
db.compute_compound_length(conn, only_missing=False)
```

## Fetching Tweets from X API

The archive was originally built from a browser extension that captured tweets as they were viewed. This created gaps — tweets nobody visited were never captured. The X API can fill these gaps.

### Original capture method (browser extension)

A Chrome extension intercepted Twitter's internal API responses and saved tweet data. Limitations:
- Only captured tweets that were **opened in a browser** by someone with the extension
- Short replies that nobody clicked on were missed
- Periods of low extension usage created temporal gaps

### X API access tiers

| Tier | Cost | Full-archive search | Notes |
|------|------|---------------------|-------|
| Free | $0 | No | Recent tweets only (~7 days) |
| Basic | $100/mo | No | User timeline limited |
| Pro | Pay-as-you-go | Yes | `search/all` endpoint, ~$1.50 per 1K tweets scanned |

The archive uses Pro tier for gap-filling. The `tweets/search/all` endpoint can search the entire history of the account.

### Gap-filling workflow

**1. Scan for missing tweets:**
```python
# Search for standalone tweets (most valuable, excludes short replies)
query = 'from:USERNAME -is:retweet -is:reply'

# Or all non-RTs including replies (more comprehensive, more expensive)
query = 'from:USERNAME -is:retweet'
```

**2. Compare against archive:**
```python
archived_ids = set(r[0] for r in db.execute('SELECT id FROM tweets').fetchall())
missing = [t for t in api_tweets if t['id'] not in archived_ids]
```

**3. Fetch full tweet details:**
```python
# Batch lookup by ID (100 per request)
GET /2/tweets?ids=id1,id2,...&tweet.fields=created_at,text,public_metrics,...
```

**4. Insert into database:**
New tweets need `is_retweet=0, is_external=0, embeddable=1` for account owner originals.

### Cost management

The X API charges per tweet scanned, not per tweet returned. Strategies:
- **Exclude replies** (`-is:reply`) — replies are often short context-dependent fragments that nobody visited anyway. Reduces scan volume ~60%.
- **Scan standalone tweets first** — these are the valuable original content
- **Use date ranges** — scan specific periods where gaps are suspected

### What we found (Feb 2026 audit)

| Period | Issue | Cause |
|--------|-------|-------|
| Feb 2021 - May 2022 | Sparse (49 original tweets) | Account was new, low activity |
| Jul 2025 - Feb 2026 | 2,271 missing | Extension capture fell off |
| Scattered throughout | Short replies missing | Never clicked/visited |

Standalone-only scan found 695 missing tweets across entire timeline. Full scan (with replies) found 10,000+ but these are mostly short replies.

### fetch.py vs manual API calls

`fetch.py` is designed for incremental fetching (new tweets since last run). For historical gap-filling, direct API calls (as shown above) give more control over queries and date ranges.

## Pipeline: Adding New Tweets

### 1. Import tweets to database
```bash
python db.py init  # if needed
# Import from archive JSON (check db.py for import functions)
```

### 2. Set embeddable flags
Run the exclusion rules above on newly imported tweets. See "Applying the rules" section.

### 3. Download media
```bash
python extract.py --phase 2
```
This downloads:
- Images (photos)
- Video thumbnails (`{tweet_id}_{idx}_thumb.jpg`)
- Videos via yt-dlp (`videos/{tweet_id}_{idx}.mp4`)

Pre-filters existing files before downloading.

### 4. Transcribe images
```bash
python transcribe.py
```
- Uses `claude-haiku-4-5-20251001` model
- Handles photos, video thumbnails, and animated_gif thumbnails
- Images are sent one at a time (not batched per tweet) to avoid JSON truncation
- No tweet text in the prompt — just the image + transcription instructions
- Saves to `transcription_cache.json` and imports to DB
- 15 parallel workers by default

**Content filter rejections:** Anthropic's API has a pre-model content filter on image inputs that blocks ~1% of archive images. These are typically screenshots of edgy AI outputs (base model completions, jailbreaks, etc.) — the core of what the archive preserves. The filter triggers on the image bytes, not the prompt text, so changing the prompt doesn't help. Opus and Haiku are blocked equally.

**Fallback: Gemini via OpenRouter.** Gemini has no content filter on these images. Use `google/gemini-2.5-flash` via OpenRouter for rejected images. See `ingest.py` or the Feb 2026 session notes for the exact API call pattern. In Feb 2026 this recovered 8/8 images that Anthropic refused.

### 5. Import transcriptions to DB
```bash
python -c "import db; conn = db.get_db(); db.import_transcriptions(conn)"
```

### 5b. Compute compound_length
```bash
python db.py compound-length
```
Don't run this before transcriptions — without them it's just text_length, and you'd have to recompute anyway. Determines tagging tiers, so must run before tagging.

### 6. Tag with concepts and models
```bash
python tag.py run          # V1 concept tagging (Opus 4.5)
python tag_v2.py run       # V2 concept tagging (refined vocabulary)
python model_tag.py run    # Model name tagging (Haiku 4.5)
```

**Why three tagging passes:**
- **tag.py (v1)**: Original tagging, can create new concepts, tiered by tweet length
- **tag_v2.py (v2)**: Refined pass with fixed vocabulary (no new concepts), model names excluded
- **model_tag.py**: Dedicated model identification — faster (Haiku), specialized prompt, validated against `model_release_dates` table

The three-layer system evolved because model tagging needed different handling (temporal validation, aliases) and the concept vocabulary needed refinement without losing v1 data.

### 7. Generate embeddings
```bash
python embeddings.py embed-components    # Component-based (recommended)
# OR
python embeddings.py embed               # Legacy combined
```
Only embeds tweets with `embeddable = 1` that don't already have embeddings.

**Why component embeddings:** Screenshot transcriptions are the archive's core content. Separate embeddings prevent the tweet text from diluting the transcript signal in semantic search.

### 8. Update centroids and graph
```bash
python embeddings.py centroids
python embeddings.py umap
python embeddings.py update-graph
```

### 9. Regenerate clusters
```bash
python cluster_analysis.py
```
This runs HDBSCAN clustering, computes cluster-to-concept similarity, and exports `cluster_data.json` with `auto_name` and `auto_name_similarity` fields for visualization coloring.

### 10. Export index for web UI
```bash
python db.py export-index
```

## Pipeline: Foreign Quoted Tweets

When the account owner quotes someone else's tweet, we want that content in the archive for context.

### 1. Identify missing quoted tweets
```sql
SELECT DISTINCT quotes_tweet_id
FROM tweets
WHERE quotes_tweet_id IS NOT NULL
AND quotes_tweet_id NOT IN (SELECT id FROM tweets);
```

### 2. Scrape foreign tweets
Use browser automation / fetch-tweets skill to capture these tweets.

### 3. Import to database
Foreign tweets go into the same `tweets` table with `is_external = 1`.

### 4. Download their media
```bash
python extract.py --phase 2
```

### 5. Transcribe their images
```bash
python transcribe.py
```

### 6. Re-embed tweets that quote them
The embeddings include quoted tweet content, so re-embed:
```python
conn.execute("""
    DELETE FROM embeddings WHERE tweet_id IN (
        SELECT t1.id FROM tweets t1
        JOIN tweets t2 ON t1.quotes_tweet_id = t2.id
        WHERE t1.quotes_tweet_id IS NOT NULL
    )
""")
conn.commit()
```
Then run `python embeddings.py embed`

## Database Schema (Key Tables)

### tweets
- `id` - Tweet ID (string)
- `text` - Tweet content (original, not cleaned)
- `timestamp` - ISO timestamp
- `has_media` - Boolean
- `media_json` - JSON array of media objects
- `quotes_tweet_id` - ID of quoted tweet (if any)
- `in_reply_to_id` - ID of parent tweet (if reply). Empty string = not a reply.
- `in_reply_to_user` - Username of parent tweet author
- `thread_id` - Thread grouping (= own ID for thread starters)
- `is_retweet` - Boolean
- `is_link_only` - Boolean (tweet is just URLs)
- `embeddable` - Boolean (1 = include in embedding space, 0 = exclude)
- `compound_length` - Computed: text + transcriptions + quoted text + quoted transcriptions (see "Compound Length" section)
- `favorite_count` - Likes
- `is_external` - Boolean (0 = account owner tweet, 1 = foreign quoted tweet)

### transcriptions
- `tweet_id` - Foreign key to tweets
- `image_index` - 0-based index
- `image_path` - Full path to image file
- `transcription` - Text description/transcription

### embeddings
- `tweet_id` - Foreign key to tweets
- `component` - Which part of the tweet: 'text', 'transcript', 'quoted', or 'combined' (legacy)
- `vector` - BLOB (numpy float32 array, 3072 dims)
- `model` - Model name used (`google/gemini-embedding-001`)

Primary key is `(tweet_id, component)`. Each tweet can have multiple embeddings for different components. See "Component Embeddings" section below.

### Three-layer tag system

Tags come from three sources, all queried together with alias resolution:

**tweet_concepts** (v1) — first-generation concept tags from tag.py
- `tweet_id`, `concept_id` → foreign key to `concepts` table
- ~9,700 tagged tweets

**tweet_concepts_v2** (v2) — second-generation concept tags
- Same schema as v1. `concept_id > 0` filter needed (0 = untagged sentinel)
- ~5,200 tagged tweets

**tweet_models** — AI model name tags
- `tweet_id`, `model_name` (text, not FK)
- Sentinel values: `_none` (no model), `_error` (tagging failed)
- ~8,900 tagged tweets

**concept_alts** — alias resolution table
- `alt_name` → `canonical_name` (e.g., `claude-3-opus` → `opus-3`, `golden-gate-claude` → `sonnet-3`)
- 64 mappings. Applied at query time by `db.resolve_model_aliases()`
- Model names ARE concept graph nodes (sourced from tweet_models, not concept tables)

**model_release_dates** — temporal validation reference
- `model_name`, `release_date`, `notes`, `uncertain` flag
- Used to detect anachronistic tags (model tagged on tweet from before it existed)

### concepts
- `name`, `description`, `id`
- Names shared across v1 and v2 tag tables

### concept_embeddings
- Centroids computed from tweet embeddings (mean of tagged tweets)
- Include UMAP x, y, z positions

### louvain_clusters
- Cluster assignments from Louvain community detection on co-occurrence graph

### tweet_clusters / cluster_meta
- HDBSCAN emergent clustering results (independent of concept tags)
- `cluster_meta` has size, top_concepts, x/y/z positions, sample_text

## Tweet Taxonomy

As of Feb 11, 2026, the ~19,100 original account tweets break down as:

| Category | Count | % | Embedding quality |
|----------|-------|---|-------------------|
| Standalone (not a reply) | 5,972 | 37% | Best — full context |
| Reply to internal (parent in DB) | 5,079 | 31.5% | Good — context reconstructable |
| Reply to external (parent missing) | 5,072 | 31.5% | Variable — depends on length |

Of the external replies, ~2,340 are solo (no thread siblings) and plain (no quote). These are the most context-dependent. Tweets under 200 chars in this category are excluded by default.

## Cluster Visualization Coloring

The 3D cluster view in `graph.html` colors clusters by `auto_name_similarity`:
- **Red** = low similarity to nearest concept centroid (poorly mapped)
- **Yellow** = medium
- **Cyan** = high similarity (well mapped to existing concepts)

Coloring is adaptive: it spreads the full red-to-cyan gradient across the actual data range (currently ~0.86–1.0). Computed by `cluster_analysis.py:compute_cluster_concept_similarity()`.

## Web UI Files

- `index.html` - Landing page with stats and navigation
- `timeline.html` - Barcode timeline + detail view
- `concepts.html` - 3D concept graph (Louvain clusters, co-occurrence edges)
- `embeddings.html` - HDBSCAN cluster visualization
- `genesis.html` - Time-lapse animation of concept universe growth (audio + visual)
- `models.html` - AI models list grouped by lab
- `search.html` - Combined keyword + semantic + concept search
- `tweet.html` - Single tweet view with context
- `nav.js` - Shared navigation bar
- `tweet-renderer.js` - Shared tweet rendering
- `tweet-styles.css` - Shared styles

Note: `graph.html` and `tweet-graph.html` redirect to `concepts.html` and `timeline.html` respectively.

### genesis.html dependencies
- `genesis_data.json` - Pre-computed timeline of concept/model births
- Generated by `python db.py build_genesis_data`
- Uses official model release dates from `model_release_dates` table

## API Endpoints (server.py)

```
GET /api/search?q=...&limit=50          # Full-text search
GET /api/semantic?q=...&limit=50        # Semantic search (respects embeddable)
GET /api/concept_tweets?concept=...     # Tweets with concept (alias-resolved)
GET /api/similar?tweet_id=...&limit=20  # Similar by embedding
GET /api/combined?keyword=...&concept=...&semantic=...  # AND search with date range
GET /api/models                         # Model names with counts (alias-resolved, excludes RTs)
GET /api/stats                          # Summary stats (dynamic, used by landing page)
GET /api/tweets?ids=id1,id2,...         # Batch tweet lookup
```

### Admin Endpoints (behind Basic Auth)
```
PUT  /admin/upload/{filename}           # Upload data file (archive.db, JSON files)
PUT  /admin/upload-tar/{dirname}        # Upload tar archive (images/, videos/)
POST /admin/reload-db                   # Force DB reconnection after upload
GET  /admin/audit?lines=100             # Read audit log (last N lines)
GET  /admin/status                      # Data files, DB connection status
```

## Configuration Notes

### API Keys
Set via environment variables (or a local credentials file outside the repo):
- `ANTHROPIC_API_KEY` — For transcriptions (Haiku) and cluster naming (Sonnet)
- `OPENROUTER_API_KEY` — For embeddings (Gemini via OpenRouter)

### Models
- Transcription: `claude-haiku-4-5-20251001`
- Embeddings: `google/gemini-embedding-001` (3072 dims, via OpenRouter)
- Cluster naming: `claude-sonnet-4` (optional)

## Full Refresh Pipeline

```bash
# 1. Media & transcriptions (must come before embeddings — transcripts are embedded)
python extract.py --phase 2          # Download media
python transcribe.py                  # Transcribe images with Haiku 4.5
python -c "import db; conn = db.get_db(); db.import_transcriptions(conn)"
python db.py compound-length         # Recompute (transcriptions change tier assignments)

# 2. Tagging (can run in parallel with embeddings)
python tag.py run                     # V1 concept tagging
python tag_v2.py run                  # V2 concept tagging
python model_tag.py run               # Model name tagging

# 3. Embeddings (depends on transcriptions)
python embeddings.py embed-components --force    # Component embeddings
python embeddings.py centroids        # Concept centroids (depends on embeddings + tags)
python embeddings.py umap             # 3D positions
python embeddings.py update-graph     # Update graph JSON

# 4. Clusters & exports
python cluster_analysis.py            # Emergent clusters + similarity
python db.py export-index             # Web UI index
python db.py build_genesis_data       # Genesis animation data
```

### Dependency graph

```
tweets → media → transcriptions → compound_length → tags ──→ concept centroids
                       ↓                                          ↑
                  embeddings ──────────────────────→ centroids → UMAP → graph_data.json
                                                                          ↓
                                                                    genesis_data.json
```

`compound_length` must be recomputed after transcriptions change (step between 5 and 6).

## Troubleshooting

### Mixed embedding dimensions
If UMAP fails with "inhomogeneous shape", clear old-dimension embeddings:
```sql
DELETE FROM concept_embeddings WHERE LENGTH(vector)/4 != 3072;
```

### OpenRouter batch size limit
Gemini embeddings via OpenRouter fail silently above ~100 texts per batch. Keep BATCH_SIZE at 100.

### Transcription errors in cache
Remove failed entries before re-running:
```python
cache = json.load(open('transcription_cache.json'))
cache = {k: v for k, v in cache.items() if 'error' not in v.lower()}
json.dump(cache, open('transcription_cache.json', 'w'))
```

### Foreign key errors on transcription import
The import function skips transcriptions for tweets not in DB. This is expected for scraped images that were never imported.

### All clusters showing same color
Check that `cluster_data.json` contains `auto_name_similarity` fields. If missing, re-run `python cluster_analysis.py` — the `export_cluster_data()` function computes these.

## Backup

Database backup before major changes:
```bash
cp archive.db archive.db.backup-$(date +%Y%m%d)
```

Existing backup: `archive.db.backup-YYYYMMDD` (before Gemini migration)

## Railway Deployment

### How to deploy
```bash
cd tweet-archive/
railway up
```
No git remote needed. `railway up` uploads local files and builds from Dockerfile.

### Volume mount timing
Railway mounts the `/data` volume **after** the container process starts. Any code that touches `/data/archive.db` at import time or during startup will crash. All DB connections must be lazy (initialized on first request, not at module load).

### Read-only volume and SQLite WAL
The Railway volume is read-only for SQLite journaling purposes. A DB in WAL mode needs `-wal` and `-shm` sidecar files, which can't be created. This means:
- `sqlite3.connect('/data/archive.db')` followed by any query = `OperationalError: attempt to write a readonly database`
- `?mode=ro` URI also fails (still needs sidecar files)
- **Solution:** `?immutable=1` URI mode — tells SQLite no other process will modify the DB, so no journal needed

`db.get_db(path, read_only=True)` handles this automatically: tries `?mode=ro` first, falls back to `?immutable=1`.

### What's deployed vs local-only
The Dockerfile only copies server runtime files. These stay local:
- `daily_digest.py` — librarian tool, not needed on server
- `MAINTENANCE_GUIDE.md` — in .gitignore
- Dev scripts: `cluster_analysis.py`, `extract.py`, `tag.py`, `transcribe.py`, etc.
- Data files: `archive.db`, images/, videos/ — uploaded to Railway volume via SCP (see "Uploading data files" section)

### Environment variables (Railway dashboard)
| Var | Purpose |
|-----|---------|
| `AUTH_PASS` | Basic auth password for web UI + admin API |
| `AUTH_USER` | Basic auth username |
| `MCP_TOKEN` | Bearer token for MCP SSE access (unset = open) |
| `DATA_DIR` | `/data` (Railway volume mount) |
| `OPENROUTER_API_KEY` | For semantic search embeddings |
| `BASE_URL` | Public URL for links in MCP responses |

### Security architecture
- Web UI and API: HTTP Basic Auth (when `AUTH_PASS` is set)
- MCP (`/mcp/*`): Bearer token auth (when `MCP_TOKEN` is set) + rate limiting
- Rate limits: 60/min search, 10/min semantic, 30/min default (per IP)
- SSE connections: max 50 total, 3 per IP
- DB connections: read-only (public endpoints) vs writable (admin only)
- Audit logging: MCP connect/disconnect, tool calls, auth failures → `DATA_DIR/audit.log` (persistent volume)
- Read audit remotely: `GET /admin/audit?lines=100`

### Uploading data files to Railway volume

**Before any upload**, checkpoint the WAL — otherwise recent changes stay in the local WAL file:
```bash
python3 -c "import sqlite3; c=sqlite3.connect('archive.db'); c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); c.close()"
```

#### CDN upload limit (as of Feb 20, 2026)

Railway added DDoS protection on Feb 20, 2026, which introduced an undocumented request body size cap (~500KB) on their Fastly/Varnish CDN edge layer. This means **HTTP uploads of data files no longer work** — PUT requests with bodies larger than ~500KB get a `503 backend write error` from Varnish before reaching the server.

This broke the previous approach of `curl --data-binary @archive.db .../admin/upload/archive.db`. The admin upload endpoints still exist and work for small files (JSON exports, etc.), but the DB (~765MB as of Feb 2026) cannot be uploaded this way.

Key facts discovered Feb 23, 2026:
- Railway SSH (`railway ssh`) uses WebSocket, not real SSH — no SCP, no SFTP, no stdin piping
- `railway volume` CLI has no file upload/download commands
- Railway's private networking only works between services in the same project, not from local machines
- The CDN layer is not user-configurable

#### Method: SCP via TCP Proxy (for large files like archive.db)

The Dockerfile includes openssh-server. Railway's TCP Proxy exposes a raw TCP port that bypasses the CDN entirely, allowing real SCP/SFTP.

**Setup (already done):**
1. TCP Proxy enabled on port 22 → exposed as `ballast.proxy.rlwy.net:56124`
2. `SSH_PASSWORD` environment variable set in Railway dashboard
3. Dockerfile has openssh-server, entrypoint.sh starts sshd alongside the app

**Uploading the DB:**
```bash
# 1. WAL checkpoint
python3 -c "import sqlite3; c=sqlite3.connect('archive.db'); c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); c.close()"

# 2. SCP directly to volume (bypasses CDN)
export SSHPASS='<SSH_PASSWORD value>'
sshpass -e scp -P 56124 -o StrictHostKeyChecking=no archive.db root@ballast.proxy.rlwy.net:/data/archive.db

# 3. Reload DB connection
curl -X POST https://user:pass@HOST/admin/reload-db
```

**Note (Feb 24, 2026):** SCP via TCP Proxy was unreliable in testing — connections hung with no output. The TCP Proxy may have intermittent issues. If SCP fails, use the `railway ssh` methods below.

#### Method: `railway ssh` + inline commands (reliable, for small-medium files)

`railway ssh` provides a WebSocket-based shell into the container. You can run Python inline to download files or regenerate data.

**Uploading a small file from a URL (e.g., avatar image):**
```bash
railway ssh "python3 -c \"
import urllib.request
req = urllib.request.Request('https://example.com/file.jpg', headers={'User-Agent': 'Mozilla/5.0'})
data = urllib.request.urlopen(req).read()
with open('/data/images/file.jpg', 'wb') as f:
    f.write(data)
print(f'Written {len(data)} bytes')
\""
```

**Regenerating tweets_index.json from the DB already on Railway:**
```bash
railway ssh "ln -sf /data/archive.db /app/archive.db && cd /app && python3 db.py export-index && mv /app/tweets_index.json /data/tweets_index.json && echo DONE"
```
This is the preferred approach for JSON exports — regenerate from the DB rather than uploading.

**Regenerating other JSON files:**
```bash
# graph_data.json
railway ssh "ln -sf /data/archive.db /app/archive.db && cd /app && python3 db.py graph && mv /app/graph_data.json /data/graph_data.json"

# genesis_data.json
railway ssh "ln -sf /data/archive.db /app/archive.db && cd /app && python3 db.py genesis && mv /app/genesis_data.json /data/genesis_data.json"
```

#### Method: Pull from inside the container (for large files when SCP fails)

Upload the file to any accessible URL and pull it from within the Railway container:

```bash
# 1. Upload archive.db.gz somewhere accessible (S3, Cloudflare R2, presigned URL, etc.)

# 2. SSH into Railway and download it
railway ssh
# Inside the container:
python3 -c "
import urllib.request, os, gzip, shutil
url = 'YOUR_URL_HERE'
print('Downloading...')
urllib.request.urlretrieve(url, '/data/archive.db.gz')
print('Decompressing...')
with gzip.open('/data/archive.db.gz', 'rb') as gz, open('/data/archive.db.tmp', 'wb') as out:
    shutil.copyfileobj(gz, out)
os.rename('/data/archive.db.tmp', '/data/archive.db')
os.remove('/data/archive.db.gz')
print('Done')
"
```

This works because outbound downloads from the container bypass the CDN. The limitation is needing an intermediary file host.

#### Method: Small file uploads (still works)

For files under ~500KB (JSON exports, config), the admin upload endpoint still works:
```bash
curl -X PUT -H 'Content-Type: application/octet-stream' --data-binary @genesis_data.json https://user:pass@HOST/admin/upload/genesis_data.json
```

#### Admin endpoints reference
```
PUT  /admin/upload/{filename}              # Upload data file (< 500KB due to CDN limit)
PUT  /admin/upload-chunk/{filename}/{idx}  # Upload chunk (also limited by CDN)
POST /admin/assemble/{filename}?chunks=N   # Assemble chunks (server-side only)
PUT  /admin/upload-tar/{dirname}           # Upload tar archive (also limited by CDN)
POST /admin/reload-db                      # Force DB reconnection after upload
GET  /admin/audit?lines=100                # Read audit log
GET  /admin/status                         # Data files, DB connection status
```

### Common deployment issues
1. **Server crash loop on deploy** — Volume not mounted yet. Check that all DB access is lazy.
2. **"attempt to write a readonly database"** — WAL mode on read-only volume. Use `read_only=True` in `get_db()`.
3. **Auth returns 401 with correct credentials** — Check that `call_next(request)` is NOT inside a try/except block in the auth middleware. Handler exceptions get swallowed as auth failures.
4. **DB shows "not available" but file exists** — `get_conn()` failed on first attempt and needs to retry. Check that it doesn't cache `None` permanently.

## External vs Account Owner Tweets

- **is_external = 0**: Account owner's tweets (shown in archive UI)
- **is_external = 1**: Foreign tweets the account owner quoted (only shown nested)

The `export-index` command excludes external tweets from `tweets_index.json`, but they remain in the database so they can appear as nested quotes.
