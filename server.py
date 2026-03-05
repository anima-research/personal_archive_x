#!/usr/bin/env python3
"""
Tweet archive server.
Serves static files, REST API, and MCP over SSE.

Local dev:  python server.py  (no auth, port 8765)
Production: Set AUTH_PASS, MCP_TOKEN, PORT, DATA_DIR env vars.
"""

import os
import io
import json
import base64
import secrets
import asyncio
import shutil
import tarfile
from pathlib import Path
import config as _cfg

import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, HTMLResponse, RedirectResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles
from starlette.requests import Request
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.gzip import GZipMiddleware

import time as _time
from collections import defaultdict

import db
import embeddings


# === Rate Limiting ===

class RateLimiter:
    """Simple in-memory token bucket rate limiter per IP."""

    def __init__(self):
        # {ip: [(timestamp, cost), ...]} — recent requests
        self._requests = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, ip: str, cost: int = 1,
                    window: int = 60, max_requests: int = 60) -> bool:
        """Returns True if request is allowed. Cleans old entries."""
        now = _time.monotonic()
        async with self._lock:
            # Prune old entries
            cutoff = now - window
            self._requests[ip] = [
                (ts, c) for ts, c in self._requests[ip] if ts > cutoff
            ]
            total = sum(c for _, c in self._requests[ip])
            if total + cost > max_requests:
                return False
            self._requests[ip].append((now, cost))
            return True

    async def cleanup(self):
        """Periodic cleanup of stale IPs."""
        now = _time.monotonic()
        async with self._lock:
            stale = [ip for ip, reqs in self._requests.items()
                     if not reqs or reqs[-1][0] < now - 300]
            for ip in stale:
                del self._requests[ip]

rate_limiter = RateLimiter()

# Rate limit tiers (per minute)
RATE_LIMITS = {
    'search': 60,       # FTS is cheap
    'semantic': 10,     # costs money (embedding API call)
    'admin': 10,
    'default': 30,
}


# === SSE Connection Tracking ===

MAX_SSE_CONNECTIONS = 50       # total across all clients
MAX_SSE_PER_IP = 3             # per individual IP

class ConnectionTracker:
    """Track active SSE/MCP connections."""

    def __init__(self):
        self._connections = defaultdict(int)  # ip -> count
        self._total = 0
        self._lock = asyncio.Lock()

    async def acquire(self, ip: str) -> bool:
        """Try to acquire a connection slot. Returns False if limit reached."""
        async with self._lock:
            if self._total >= MAX_SSE_CONNECTIONS:
                return False
            if self._connections[ip] >= MAX_SSE_PER_IP:
                return False
            self._connections[ip] += 1
            self._total += 1
            return True

    async def release(self, ip: str):
        async with self._lock:
            self._connections[ip] = max(0, self._connections[ip] - 1)
            self._total = max(0, self._total - 1)
            if self._connections[ip] == 0:
                del self._connections[ip]

connection_tracker = ConnectionTracker()


PORT = int(os.environ.get('PORT', 8765))
ARCHIVE_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get('DATA_DIR', str(ARCHIVE_DIR)))

# === Audit Logging ===

import logging

audit_logger = logging.getLogger('archive.audit')
audit_logger.addHandler(logging.StreamHandler())  # always log to stderr
audit_logger.setLevel(logging.INFO)
_audit_file_handler_added = False

_audit_file_error = None
_audit_log_path = None  # set once handler succeeds

def _ensure_audit_file():
    """Lazily add file handler. Tries DATA_DIR (persistent), falls back to ARCHIVE_DIR (ephemeral)."""
    global _audit_file_handler_added, _audit_file_error, _audit_log_path
    if _audit_file_handler_added:
        return
    for base in [DATA_DIR, ARCHIVE_DIR]:
        path = base / 'audit.log'
        try:
            handler = logging.FileHandler(path)
            handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
            audit_logger.addHandler(handler)
            _audit_file_handler_added = True
            _audit_log_path = path
            _audit_file_error = None
            return
        except Exception as e:
            _audit_file_error = f"{path}: {e}"

# Auth config (unset = no auth, for local dev)
AUTH_USER = os.environ.get('AUTH_USER', 'admin')
AUTH_PASS = os.environ.get('AUTH_PASS')  # None = no auth
MCP_TOKEN = os.environ.get('MCP_TOKEN')  # None = no auth on MCP
CURATOR_KEY = os.environ.get('CURATOR_KEY')  # None = curation disabled

# Allowed data files for upload
ALLOWED_UPLOADS = {
    _cfg.db_filename, 'graph_data.json', 'genesis_data.json', 'cluster_data.json', 'tweets_index.json', 'audit.log'
}

# Max results to prevent abuse
MAX_LIMIT = 500
MAX_UPLOAD_SIZE = 1024 * 1024 * 1024  # 1GB

def parse_int(value, default: int, min_val: int = 1, max_val: int = MAX_LIMIT) -> int:
    """Safely parse an integer query param with bounds."""
    try:
        n = int(value)
        return max(min_val, min(n, max_val))
    except (TypeError, ValueError):
        return default

def parse_float(value, default: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Safely parse a float query param with bounds."""
    try:
        f = float(value)
        return max(min_val, min(f, max_val))
    except (TypeError, ValueError):
        return default

# Database connections (lazy — may not exist until data is uploaded)
# Public (read-only) for API/MCP, read-write for admin only
conn = None       # read-only for public endpoints
conn_rw = None    # read-write for admin operations

def get_conn():
    """Get read-only connection for public API/MCP endpoints. Retries on each call until successful."""
    global conn
    if conn is not None:
        return conn
    db_path = DATA_DIR / _cfg.db_filename
    if db_path.exists():
        try:
            conn = db.get_db(str(db_path), read_only=True)
            _ensure_audit_file()  # Volume is mounted, safe to open log file
        except Exception:
            pass  # Volume may not be mounted yet on Railway
    return conn

def get_conn_rw():
    """Get read-write connection for admin operations only."""
    global conn_rw
    db_path = DATA_DIR / _cfg.db_filename
    if conn_rw is None and db_path.exists():
        conn_rw = db.get_db(str(db_path), read_only=False)
    return conn_rw


# === Auth Middleware ===

class BasicAuthMiddleware(BaseHTTPMiddleware):
    """HTTP Basic Auth. Protects /admin/* always. Protects all other routes only if AUTH_PASS is set."""

    async def dispatch(self, request: Request, call_next):
        # MCP routes use bearer token auth, not basic
        if request.url.path.startswith('/mcp'):
            return await call_next(request)

        is_admin = request.url.path.startswith('/admin')

        # Non-admin routes: skip auth if no password configured
        if not is_admin and not AUTH_PASS:
            return await call_next(request)

        # Admin routes always require auth (even if AUTH_PASS is unset, deny access)
        if is_admin and not AUTH_PASS:
            return Response('Admin auth not configured', status_code=403)

        # Check Basic Auth (admin routes included — same auth)
        auth = request.headers.get('Authorization', '')
        if auth.startswith('Basic '):
            try:
                decoded = base64.b64decode(auth[6:]).decode('utf-8')
                user, passwd = decoded.split(':', 1)
            except Exception:
                user, passwd = '', ''
            if secrets.compare_digest(user, AUTH_USER) and secrets.compare_digest(passwd, AUTH_PASS):
                return await call_next(request)

        return Response(
            'Unauthorized',
            status_code=401,
            headers={'WWW-Authenticate': 'Basic realm="archive"'}
        )


# === Curator Auth ===

def check_curator_auth(request: Request) -> bool:
    """Check if the request has a valid curator key."""
    if not CURATOR_KEY:
        return False
    key = request.headers.get('X-Curator-Key', '')
    return secrets.compare_digest(key, CURATOR_KEY)


# Pending removals cache (small, refreshed on writes)
import time as _time
_pending_removals_cache = None
_pending_removals_ts = 0
_PENDING_CACHE_TTL = 60  # seconds

def get_pending_removals_cached(connection=None):
    """Get pending removals dict, cached for 60s."""
    global _pending_removals_cache, _pending_removals_ts
    now = _time.time()
    if _pending_removals_cache is not None and (now - _pending_removals_ts) < _PENDING_CACHE_TTL:
        return _pending_removals_cache
    c = connection or get_conn()
    if not c:
        return {}
    try:
        _pending_removals_cache = db.get_pending_removals(c)
        _pending_removals_ts = now
    except Exception:
        _pending_removals_cache = {}
    return _pending_removals_cache

def invalidate_pending_cache():
    global _pending_removals_cache, _pending_removals_ts
    _pending_removals_cache = None
    _pending_removals_ts = 0


# === API Handlers ===

def format_tweet(tweet, conn=None, depth=0):
    """Format tweet for JSON response.

    When conn is provided, enriches sparse tweet rows (from concept_tweets etc.)
    with transcriptions, concepts, and quoted tweet data from the DB.
    depth prevents infinite recursion for quoted tweets.
    """
    # Enrich with transcriptions from DB if missing
    transcriptions = tweet.get('transcriptions', [])
    if not transcriptions and conn and tweet.get('has_media'):
        trans_rows = conn.execute(
            "SELECT * FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
            (tweet['id'],)
        ).fetchall()
        transcriptions = [dict(t) for t in trans_rows]

    # Enrich with concepts and model tags from DB if missing
    concepts = tweet.get('concepts', [])
    models = tweet.get('models', [])
    if not concepts and conn:
        tags = db.get_tweet_tags(conn, tweet['id'])
        concepts = [{'name': n} for n in tags['concepts']]
        models = tags['models']

    # Apply pending curator edits (delta layer)
    pending = get_pending_removals_cached(conn)
    tweet_pending = pending.get(tweet['id'])
    if tweet_pending:
        if tweet_pending.get('concepts'):
            concepts = [c for c in concepts
                        if (c['name'] if isinstance(c, dict) else c) not in tweet_pending['concepts']]
        if tweet_pending.get('models'):
            models = [m for m in models if m not in tweet_pending['models']]

    images = []
    videos = []

    media_json = tweet.get('media_json')
    media_list = []
    if media_json:
        try:
            parsed = json.loads(media_json) if isinstance(media_json, str) else media_json
            media_list = parsed if isinstance(parsed, list) else []
        except Exception:
            pass

    for idx, m in enumerate(media_list):
        if isinstance(m, dict) and m.get('type') == 'video':
            thumb_path = f"images/{tweet['id']}_{idx}_thumb.jpg"
            video_path = f"videos/{tweet['id']}_{idx}.mp4"
            videos.append({'thumbnail': thumb_path, 'video': video_path})

    for t in transcriptions:
        if t.get('image_path'):
            img_path = t['image_path']
            if '/images/' in img_path:
                img_path = 'images/' + img_path.split('/images/')[-1]
            images.append(img_path)
        elif tweet.get('has_media'):
            idx = t.get('image_index', 0)
            images.append(f"images/{tweet['id']}_{idx}.jpg")

    # Quoted tweet (one level deep only)
    quoted_tweet = None
    quotes_tweet_id = tweet.get('quotes_tweet_id', '')
    if quotes_tweet_id and conn and depth == 0:
        qt = db.get_tweet(conn, quotes_tweet_id)
        if qt:
            quoted_tweet = format_tweet(qt, conn=conn, depth=1)

    result = {
        'id': tweet['id'],
        'text': tweet['text'],
        'timestamp': tweet.get('timestamp', ''),
        'author': tweet.get('author', ''),
        'favorite_count': tweet.get('favorite_count', 0),
        'is_rt': bool(tweet.get('is_rt') or tweet.get('is_retweet')),
        'has_media': bool(tweet.get('has_media')),
        'is_note': bool(tweet.get('is_note')),
        'concepts': [{'name': c['name']} for c in concepts],
        'models': models,
        'in_reply_to_id': tweet.get('in_reply_to_id', ''),
        'quotes_tweet_id': quotes_tweet_id,
        'transcriptions': [t.get('transcription', '') for t in transcriptions],
        'images': images,
        'videos': videos
    }

    if quoted_tweet:
        result['quoted_tweet'] = quoted_tweet

    return result


def get_client_ip(request: Request) -> str:
    """Get client IP, respecting X-Forwarded-For behind reverse proxy."""
    forwarded = request.headers.get('X-Forwarded-For')
    if forwarded:
        return forwarded.split(',')[0].strip()
    return request.client.host if request.client else '0.0.0.0'


def require_db(func):
    """Decorator that returns error if DB not available."""
    async def wrapper(request: Request):
        if get_conn() is None:
            return JSONResponse(
                {'error': 'Database not available'},
                status_code=503
            )
        return await func(request)
    return wrapper


def rate_limit(tier: str = 'default'):
    """Decorator for per-IP rate limiting."""
    def decorator(func):
        async def wrapper(request: Request):
            ip = get_client_ip(request)
            limit = RATE_LIMITS.get(tier, RATE_LIMITS['default'])
            allowed = await rate_limiter.check(ip, cost=1, window=60, max_requests=limit)
            if not allowed:
                return JSONResponse(
                    {'error': 'Rate limit exceeded. Try again later.'},
                    status_code=429
                )
            return await func(request)
        return wrapper
    return decorator


@rate_limit('search')
@require_db
async def api_search(request: Request):
    query = request.query_params.get('q', '')
    limit = parse_int(request.query_params.get('limit'), 50)
    if not query:
        return JSONResponse({'tweets': [], 'count': 0})
    try:
        results = db.search(conn, query, limit)
    except Exception:
        return JSONResponse({'error': 'Invalid search query syntax', 'tweets': [], 'count': 0})
    return JSONResponse({
        'tweets': [format_tweet(t, conn=conn) for t in results],
        'count': len(results),
        'query': query
    })


@rate_limit('semantic')
@require_db
async def api_semantic(request: Request):
    query = request.query_params.get('q', '')
    limit = parse_int(request.query_params.get('limit'), 50)
    if not query:
        return JSONResponse({'tweets': [], 'count': 0})
    try:
        results = embeddings.semantic_search(conn, query, limit,
                                              exclude_components=['summary'])
        return JSONResponse({
            'tweets': [{
                'id': r['id'],
                'text': r['text'],
                'timestamp': r.get('timestamp', ''),
                'similarity': r['similarity']
            } for r in results],
            'count': len(results),
            'query': query
        })
    except Exception:
        return JSONResponse({'error': 'Semantic search failed', 'tweets': [], 'count': 0})


@require_db
async def api_concept_tweets(request: Request):
    concept = request.query_params.get('concept', '')
    limit = parse_int(request.query_params.get('limit'), 100)
    if not concept:
        return JSONResponse({'tweets': [], 'count': 0})
    results = db.concept_tweets(conn, concept, limit)
    return JSONResponse({
        'tweets': [format_tweet(t, conn=conn) for t in results],
        'count': len(results),
        'concept': concept
    })


@rate_limit('default')
@require_db
async def api_combined(request: Request):
    keyword = request.query_params.get('keyword', '')
    concept = request.query_params.get('concept', '')
    semantic = request.query_params.get('semantic', '')
    threshold = parse_float(request.query_params.get('threshold'), 0.3)
    date_from = request.query_params.get('date_from', '')
    date_to = request.query_params.get('date_to', '')
    limit = parse_int(request.query_params.get('limit'), 50)

    candidate_ids = None

    if keyword:
        keyword_results = db.search(conn, keyword, 1000)
        keyword_ids = {t['id'] for t in keyword_results}
        candidate_ids = keyword_ids if candidate_ids is None else candidate_ids & keyword_ids

    if concept:
        concept_results = db.concept_tweets(conn, concept, 5000)
        concept_ids = {t['id'] for t in concept_results}
        candidate_ids = concept_ids if candidate_ids is None else candidate_ids & concept_ids

    semantic_scores = {}  # tweet_id -> similarity score
    if semantic:
        try:
            semantic_results = embeddings.semantic_search(conn, semantic, 500,
                                                           exclude_components=['summary'])
            semantic_scores = {r['id']: r['similarity'] for r in semantic_results if r['similarity'] > threshold}
            semantic_ids = set(semantic_scores.keys())
            candidate_ids = semantic_ids if candidate_ids is None else candidate_ids & semantic_ids
        except Exception:
            return JSONResponse({'error': 'Semantic search failed', 'tweets': [], 'count': 0})

    # Date range filter
    if date_from or date_to:
        conditions = ["is_retweet = 0"]
        params = []
        if date_from:
            conditions.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("timestamp <= ?")
            params.append(date_to + "T23:59:59")
        date_rows = conn.execute(
            f"SELECT id FROM tweets WHERE {' AND '.join(conditions)}", params
        ).fetchall()
        date_ids = {r['id'] for r in date_rows}
        if candidate_ids is None:
            candidate_ids = date_ids
        else:
            candidate_ids = candidate_ids & date_ids

    if candidate_ids is None:
        return JSONResponse({'tweets': [], 'count': 0, 'note': 'No search criteria provided'})

    if not candidate_ids:
        return JSONResponse({'tweets': [], 'count': 0})

    # Sort candidate IDs by similarity (best first) when semantic is active, then take limit
    if semantic_scores:
        sorted_ids = sorted(candidate_ids, key=lambda tid: semantic_scores.get(tid, 0), reverse=True)
    else:
        sorted_ids = list(candidate_ids)

    tweets = []
    for tid in sorted_ids[:limit]:
        tweet = db.get_tweet(conn, tid)
        if tweet:
            ft = format_tweet(tweet, conn=conn)
            if tid in semantic_scores:
                ft['similarity'] = round(semantic_scores[tid], 3)
            tweets.append(ft)

    # Sort by similarity when semantic search is primary, by timestamp otherwise
    if semantic_scores:
        tweets.sort(key=lambda t: t.get('similarity', 0), reverse=True)
    else:
        tweets.sort(key=lambda t: t.get('timestamp') or '')

    return JSONResponse({
        'tweets': tweets,
        'count': len(tweets),
        'total_matches': len(candidate_ids),
        'filters': {
            'keyword': keyword or None,
            'concept': concept or None,
            'semantic': semantic or None,
            'date_from': date_from or None,
            'date_to': date_to or None
        }
    })


@require_db
async def api_stats(request: Request):
    """Summary stats for the landing page and anywhere else."""
    s = db.stats(conn)
    return JSONResponse(s)


@require_db
async def api_models(request: Request):
    """List all model names with tweet counts, resolved through aliases."""
    # Get alias mappings: alt_name -> canonical_name
    alias_rows = conn.execute("SELECT alt_name, canonical_name FROM concept_alts").fetchall()
    alias_map = {r['alt_name']: r['canonical_name'] for r in alias_rows}

    # Get raw counts per model_name (exclude RTs to match search results)
    rows = conn.execute("""
        SELECT tm.model_name, COUNT(DISTINCT tm.tweet_id) as count
        FROM tweet_models tm
        JOIN tweets t ON t.id = tm.tweet_id
        WHERE tm.model_name NOT IN ('_none', '_error')
          AND t.is_retweet = 0
        GROUP BY tm.model_name
    """).fetchall()

    # Aggregate by canonical name
    canonical_counts = {}
    for r in rows:
        canonical = alias_map.get(r['model_name'], r['model_name'])
        canonical_counts[canonical] = canonical_counts.get(canonical, 0) + r['count']

    models = sorted(canonical_counts.items(), key=lambda x: -x[1])
    return JSONResponse({
        'models': [{'name': name, 'count': count} for name, count in models]
    })


@rate_limit('semantic')
@require_db
async def api_similar(request: Request):
    tweet_id = request.query_params.get('tweet_id', '')
    limit = parse_int(request.query_params.get('limit'), 20)
    if not tweet_id:
        return JSONResponse({'tweets': [], 'count': 0})
    try:
        results = embeddings.find_similar_tweets(conn, tweet_id, limit)
        return JSONResponse({
            'tweets': [{
                'id': r['id'],
                'text': r['text'],
                'timestamp': r.get('timestamp', ''),
                'similarity': r['similarity']
            } for r in results],
            'count': len(results),
            'tweet_id': tweet_id
        })
    except Exception:
        return JSONResponse({'error': 'Similarity search failed', 'tweets': [], 'count': 0})


@require_db
async def api_tweets_batch(request: Request):
    """Get full tweet data for a list of IDs. GET /api/tweets?ids=id1,id2,..."""
    ids_str = request.query_params.get('ids', '')
    if not ids_str:
        return JSONResponse({'tweets': [], 'count': 0})
    ids = [i.strip() for i in ids_str.split(',') if i.strip()]
    tweets = []
    for tid in ids:
        tweet = db.get_tweet(conn, tid)
        if tweet:
            tweets.append(format_tweet(tweet, conn=conn))
    return JSONResponse({'tweets': tweets, 'count': len(tweets)})


@require_db
async def api_tweet_context(request: Request):
    """Get a tweet with full discourse context: parent, replies, quoted-by, thread."""
    tweet_id = request.path_params['id']

    tweet = db.get_tweet(conn, tweet_id)
    if not tweet:
        return JSONResponse({'error': 'Tweet not found'}, status_code=404)

    main = format_tweet(tweet, conn=conn)

    # Parent (what this replies to)
    parent = None
    if tweet.get('in_reply_to_id'):
        p = db.get_tweet(conn, tweet['in_reply_to_id'])
        if p:
            parent = format_tweet(p, conn=conn)

    # Replies to this tweet
    reply_rows = conn.execute(
        "SELECT * FROM tweets WHERE in_reply_to_id = ? ORDER BY timestamp",
        (tweet_id,)
    ).fetchall()
    replies = [format_tweet(dict(r), conn=conn) for r in reply_rows]

    # Quoted-by (tweets that quote this one)
    qb_rows = conn.execute(
        "SELECT * FROM tweets WHERE quotes_tweet_id = ? ORDER BY timestamp",
        (tweet_id,)
    ).fetchall()
    quoted_by = [format_tweet(dict(r), conn=conn) for r in qb_rows]

    # Thread siblings (same thread_id, excluding self)
    thread = []
    if tweet.get('thread_id'):
        thread_rows = conn.execute(
            "SELECT * FROM tweets WHERE thread_id = ? AND id != ? ORDER BY timestamp",
            (tweet['thread_id'], tweet_id)
        ).fetchall()
        thread = [format_tweet(dict(r), conn=conn) for r in thread_rows]

    return JSONResponse({
        'tweet': main,
        'parent': parent,
        'replies': replies,
        'quoted_by': quoted_by,
        'thread': thread
    })


# === Curator Endpoints ===

@require_db
async def api_curator_check(request: Request):
    """Check if a curator key is valid. GET /api/curator/check"""
    return JSONResponse({'curator': check_curator_auth(request)})


@require_db
async def api_curator_edit(request: Request):
    """Create a pending curator edit. POST /api/curator/edit"""
    if not check_curator_auth(request):
        return JSONResponse({'error': 'Invalid curator key'}, status_code=403)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({'error': 'Invalid JSON'}, status_code=400)

    tweet_id = str(body.get('tweet_id', '')).strip()
    concept_name = str(body.get('concept_name', '')).strip()
    tag_type = body.get('type', 'concept')

    if not tweet_id or not concept_name:
        return JSONResponse({'error': 'tweet_id and concept_name required'}, status_code=400)

    action = 'remove_model' if tag_type == 'model' else 'remove_concept'
    ip = get_client_ip(request)

    rw = get_conn_rw()
    if not rw:
        return JSONResponse({'error': 'Database not writable'}, status_code=503)

    edit_id = db.create_curator_edit(rw, tweet_id, action, concept_name, ip)
    invalidate_pending_cache()

    _ensure_audit_file()
    audit_logger.info(f"CURATOR_EDIT ip={ip} tweet={tweet_id} action={action} target={concept_name} edit_id={edit_id}")

    return JSONResponse({'ok': True, 'edit_id': edit_id})


@require_db
async def api_curator_pending(request: Request):
    """Get all pending curator edits. GET /api/curator/pending"""
    if not check_curator_auth(request):
        return JSONResponse({'error': 'Invalid curator key'}, status_code=403)

    c = get_conn()
    edits = db.get_pending_edits(c)
    return JSONResponse({'edits': edits, 'count': len(edits)})


@require_db
async def api_curator_resolve(request: Request):
    """Resolve a curator edit (merge or dismiss). POST /api/curator/resolve"""
    if not check_curator_auth(request):
        return JSONResponse({'error': 'Invalid curator key'}, status_code=403)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({'error': 'Invalid JSON'}, status_code=400)

    edit_id = body.get('edit_id')
    action = body.get('action', '')

    if not edit_id or action not in ('merge', 'dismiss'):
        return JSONResponse({'error': 'edit_id and action (merge|dismiss) required'}, status_code=400)

    rw = get_conn_rw()
    if not rw:
        return JSONResponse({'error': 'Database not writable'}, status_code=503)

    ip = get_client_ip(request)

    if action == 'merge':
        ok = db.merge_curator_edit(rw, int(edit_id))
        if not ok:
            return JSONResponse({'error': 'Edit not found or not pending'}, status_code=404)
    else:
        db.resolve_curator_edit(rw, int(edit_id), 'dismissed')

    invalidate_pending_cache()

    _ensure_audit_file()
    audit_logger.info(f"CURATOR_RESOLVE ip={ip} edit_id={edit_id} action={action}")

    return JSONResponse({'ok': True})


# === Admin Upload ===

async def admin_upload(request: Request):
    """Stream-upload a data file. PUT /admin/upload/{filename}"""
    filename = request.path_params['filename']

    if filename not in ALLOWED_UPLOADS:
        return JSONResponse(
            {'error': f'Not allowed. Allowed files: {", ".join(sorted(ALLOWED_UPLOADS))}'},
            status_code=400
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / filename
    tmp = target.with_suffix('.tmp')
    is_gzip = request.headers.get('content-encoding') == 'gzip'

    # Stream body to disk (with size limit)
    total = 0
    try:
        with open(tmp, 'wb') as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_UPLOAD_SIZE:
                    tmp.unlink(missing_ok=True)
                    return JSONResponse(
                        {'error': f'Upload exceeds {MAX_UPLOAD_SIZE // (1024*1024)}MB limit'},
                        status_code=413
                    )
                f.write(chunk)
        # Decompress if gzipped
        if is_gzip:
            import gzip, shutil
            decompressed = target.with_suffix('.decompressed')
            with gzip.open(tmp, 'rb') as gz, open(decompressed, 'wb') as out:
                shutil.copyfileobj(gz, out)
            tmp.unlink()
            decompressed.rename(target)
        else:
            tmp.rename(target)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        import traceback; traceback.print_exc()
        return JSONResponse({'error': f'Upload failed: {e}'}, status_code=500)

    # Reconnect DB if archive DB was uploaded
    if filename == _cfg.db_filename:
        global conn, conn_rw
        if conn:
            conn.close()
        if conn_rw:
            conn_rw.close()
        conn = None
        conn_rw = None
        get_conn()

    return JSONResponse({
        'ok': True,
        'file': filename,
        'size': total
    })


async def admin_upload_chunk(request: Request):
    """Upload a chunk of a large file. PUT /admin/upload-chunk/{filename}/{index}
    Upload chunks in order (0, 1, 2, ...), then call POST /admin/assemble/{filename}?chunks=N
    """
    filename = request.path_params['filename']
    index = request.path_params['index']

    if filename not in ALLOWED_UPLOADS:
        return JSONResponse({'error': f'Not allowed'}, status_code=400)
    try:
        idx = int(index)
    except ValueError:
        return JSONResponse({'error': 'Index must be integer'}, status_code=400)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunk_path = DATA_DIR / f'.chunk-{filename}.{idx:04d}'

    total = 0
    try:
        with open(chunk_path, 'wb') as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_UPLOAD_SIZE:
                    chunk_path.unlink(missing_ok=True)
                    return JSONResponse({'error': 'Chunk too large'}, status_code=413)
                f.write(chunk)
    except Exception as e:
        chunk_path.unlink(missing_ok=True)
        return JSONResponse({'error': f'Upload failed: {e}'}, status_code=500)

    return JSONResponse({'ok': True, 'chunk': idx, 'size': total})


async def admin_assemble(request: Request):
    """Assemble uploaded chunks into final file. POST /admin/assemble/{filename}?chunks=N&gzip=true
    Set gzip=true if chunks were from a gzipped file that needs decompression.
    """
    filename = request.path_params['filename']
    if filename not in ALLOWED_UPLOADS:
        return JSONResponse({'error': f'Not allowed'}, status_code=400)

    try:
        num_chunks = int(request.query_params.get('chunks', 0))
    except ValueError:
        return JSONResponse({'error': 'chunks must be integer'}, status_code=400)
    if num_chunks < 1:
        return JSONResponse({'error': 'chunks parameter required (positive integer)'}, status_code=400)

    is_gzip = request.query_params.get('gzip', '').lower() in ('true', '1', 'yes')

    # Verify all chunks exist
    chunk_paths = []
    for i in range(num_chunks):
        p = DATA_DIR / f'.chunk-{filename}.{i:04d}'
        if not p.exists():
            return JSONResponse({'error': f'Missing chunk {i}'}, status_code=400)
        chunk_paths.append(p)

    target = DATA_DIR / filename
    assembled = DATA_DIR / f'.assembled-{filename}'

    try:
        # Concatenate chunks
        total = 0
        with open(assembled, 'wb') as out:
            for p in chunk_paths:
                with open(p, 'rb') as f:
                    while True:
                        data = f.read(1024 * 1024)
                        if not data:
                            break
                        total += len(data)
                        out.write(data)

        # Decompress if gzipped
        if is_gzip:
            import gzip, shutil
            decompressed = DATA_DIR / f'.decompressed-{filename}'
            with gzip.open(assembled, 'rb') as gz, open(decompressed, 'wb') as out:
                shutil.copyfileobj(gz, out)
            assembled.unlink()
            assembled = decompressed

        # Replace target
        assembled.rename(target)

        # Clean up chunks
        for p in chunk_paths:
            p.unlink(missing_ok=True)

    except Exception as e:
        assembled.unlink(missing_ok=True)
        import traceback; traceback.print_exc()
        return JSONResponse({'error': f'Assembly failed: {e}'}, status_code=500)

    # Reconnect DB if archive DB
    if filename == _cfg.db_filename:
        global conn, conn_rw
        if conn:
            conn.close()
        if conn_rw:
            conn_rw.close()
        conn = None
        conn_rw = None
        get_conn()

    return JSONResponse({'ok': True, 'file': filename, 'size': total, 'chunks': num_chunks, 'gzip': is_gzip})


ALLOWED_TAR_DIRS = {'images', 'videos'}

async def admin_upload_tar(request: Request):
    """Stream-upload a tar archive and extract to DATA_DIR/{dirname}/.
    Usage: tar cf - images/ | curl -X PUT -u user:pass -H 'Content-Type: application/octet-stream' --data-binary @- URL/admin/upload-tar/images
    """
    dirname = request.path_params['dirname']
    if dirname not in ALLOWED_TAR_DIRS:
        return JSONResponse(
            {'error': f'Not allowed. Allowed dirs: {", ".join(sorted(ALLOWED_TAR_DIRS))}'},
            status_code=400
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_dir = DATA_DIR / dirname
    target_dir.mkdir(parents=True, exist_ok=True)

    # Stream body to temp file (avoids holding GBs in memory)
    max_tar_size = 10 * 1024 * 1024 * 1024  # 10GB for media
    tmp_tar = DATA_DIR / f'.upload-{dirname}.tar'
    total = 0
    try:
        with open(tmp_tar, 'wb') as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > max_tar_size:
                    tmp_tar.unlink(missing_ok=True)
                    return JSONResponse({'error': 'Upload exceeds size limit'}, status_code=413)
                f.write(chunk)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        return JSONResponse({'error': 'Upload failed'}, status_code=500)

    # Extract from temp file
    file_count = 0
    try:
        with tarfile.open(str(tmp_tar), mode='r:*') as tf:
            for member in tf.getmembers():
                # Skip non-regular files (symlinks, hardlinks, devices, etc.)
                if not member.isfile():
                    continue

                parts = Path(member.name).parts
                if len(parts) > 1:
                    rel = str(Path(*parts[1:]))
                else:
                    rel = member.name

                # Reject path traversal: check each component
                rel_path = Path(rel)
                if any(part == '..' for part in rel_path.parts):
                    continue

                # Ensure the resolved path is inside the target directory
                out_path = (target_dir / rel).resolve()
                if not str(out_path).startswith(str(target_dir.resolve())):
                    continue

                out_path.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, open(out_path, 'wb') as dst:
                    shutil.copyfileobj(src, dst)
                file_count += 1
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        return JSONResponse({'error': 'Extraction failed'}, status_code=500)

    tmp_tar.unlink(missing_ok=True)

    return JSONResponse({
        'ok': True,
        'dir': dirname,
        'files_extracted': file_count,
        'tar_size': total
    })


async def admin_reload_db(request: Request):
    """Force-reconnect to the DB file on disk."""
    global conn, conn_rw
    if conn:
        conn.close()
    if conn_rw:
        conn_rw.close()
    conn = None
    conn_rw = None
    get_conn()
    return JSONResponse({'ok': True, 'db_connected': conn is not None})


async def admin_audit_log(request: Request):
    """Read audit log. GET /admin/audit?lines=100"""
    _ensure_audit_file()
    n = parse_int(request.query_params.get('lines'), 100, min_val=1, max_val=1000)
    if not _audit_log_path or not _audit_log_path.exists():
        return JSONResponse({
            'lines': [], 'note': 'No audit log',
            'handler_added': _audit_file_handler_added,
            'handler_error': _audit_file_error,
        })
    lines = _audit_log_path.read_text().strip().splitlines()
    return JSONResponse({
        'lines': lines[-n:],
        'total': len(lines),
        'path': str(_audit_log_path),
        'persistent': str(_audit_log_path).startswith(str(DATA_DIR)),
    })


async def admin_status(request: Request):
    """Check data status."""
    files = {}
    for name in ALLOWED_UPLOADS:
        path = DATA_DIR / name
        if path.exists():
            files[name] = {'exists': True, 'size': path.stat().st_size}
        else:
            files[name] = {'exists': False}

    return JSONResponse({
        'data_dir': str(DATA_DIR),
        'db_connected': conn is not None,
        'files': files
    })


# === Data File Serving ===

DATA_FILES = {'graph_data.json', 'cluster_data.json', 'tweets_index.json'}

async def serve_data_file(request: Request):
    """Serve JSON data files from DATA_DIR (volume) with fallback to ARCHIVE_DIR."""
    filename = request.url.path.lstrip('/')

    # Try volume first, then app directory
    for base in [DATA_DIR, ARCHIVE_DIR]:
        path = base / filename
        if path.exists():
            content = path.read_bytes()
            return Response(content, media_type='application/json')

    return Response('Not found', status_code=404)


# === MCP SSE Setup ===

def setup_mcp_routes():
    """Set up MCP SSE transport and routes. Returns list of Route objects."""
    try:
        from mcp.server.sse import SseServerTransport
        import sys
        sys.path.insert(0, str(ARCHIVE_DIR / 'mcp_server'))
        from mcp_server.server import server as mcp_server

        sse_transport = SseServerTransport("/mcp/messages")

        def check_mcp_auth(request: Request) -> bool:
            """Check bearer token if MCP_TOKEN is configured. No token = open access."""
            if not MCP_TOKEN:
                return True
            auth = request.headers.get('Authorization', '')
            if auth.startswith('Bearer '):
                return secrets.compare_digest(auth[7:], MCP_TOKEN)
            return False

        async def handle_mcp_sse(request: Request):
            ip = get_client_ip(request)

            if not check_mcp_auth(request):
                audit_logger.info(f"MCP auth_fail ip={ip}")
                return Response('Unauthorized', status_code=401)

            # Rate limit MCP connections
            allowed = await rate_limiter.check(ip, cost=5, window=60, max_requests=30)
            if not allowed:
                return Response('Rate limit exceeded', status_code=429)

            # Connection limit
            acquired = await connection_tracker.acquire(ip)
            if not acquired:
                return Response('Too many connections', status_code=429)

            audit_logger.info(f"MCP connect ip={ip}")
            try:
                async with sse_transport.connect_sse(
                    request.scope, request.receive, request._send
                ) as (read_stream, write_stream):
                    await mcp_server.run(
                        read_stream, write_stream,
                        mcp_server.create_initialization_options()
                    )
            finally:
                await connection_tracker.release(ip)
                audit_logger.info(f"MCP disconnect ip={ip}")

        async def handle_mcp_messages(request: Request):
            ip = get_client_ip(request)

            if not check_mcp_auth(request):
                return Response('Unauthorized', status_code=401)

            # Rate limit message sends
            allowed = await rate_limiter.check(ip, cost=1, window=60, max_requests=60)
            if not allowed:
                return Response('Rate limit exceeded', status_code=429)

            audit_logger.info(f"MCP message ip={ip}")
            await sse_transport.handle_post_message(
                request.scope, request.receive, request._send
            )

        print("  MCP SSE transport enabled at /mcp/sse")
        return [
            Route('/mcp/sse', endpoint=handle_mcp_sse),
            Route('/mcp/messages', endpoint=handle_mcp_messages, methods=['POST']),
        ]
    except ImportError as e:
        print(f"  MCP not available ({e}), SSE transport disabled")
        return []


# === Usage Stats ===

import re
from datetime import datetime

def parse_audit_log():
    """Parse audit log into structured usage stats."""
    _ensure_audit_file()
    if not _audit_log_path or not _audit_log_path.exists():
        return None

    text = _audit_log_path.read_text().strip()
    if not text:
        return None

    lines = text.splitlines()

    connections = 0
    unique_ips = set()
    tool_counts = defaultdict(int)
    search_queries = []
    semantic_queries = []
    auth_failures = 0
    connect_times = {}  # ip -> last connect time
    sessions = []  # (ip, start, duration_s)
    hourly = defaultdict(int)

    ts_pattern = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
    first_ts = None
    last_ts = None

    for line in lines:
        ts_match = ts_pattern.match(line)
        if not ts_match:
            continue
        ts_str = ts_match.group(1)
        if first_ts is None:
            first_ts = ts_str
        last_ts = ts_str

        hour = ts_str[:13]  # "2026-02-10 22"
        hourly[hour] += 1

        if 'MCP connect ' in line:
            connections += 1
            ip = line.split('ip=')[-1].strip()
            unique_ips.add(ip)
            connect_times[ip] = ts_str
        elif 'MCP disconnect ' in line:
            ip = line.split('ip=')[-1].strip()
            if ip in connect_times:
                try:
                    t0 = datetime.strptime(connect_times[ip], '%Y-%m-%d %H:%M:%S')
                    t1 = datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S')
                    dur = (t1 - t0).total_seconds()
                    sessions.append({'ip': ip, 'start': connect_times[ip], 'duration': dur})
                except ValueError:
                    pass
                del connect_times[ip]
        elif 'MCP auth_fail' in line:
            auth_failures += 1
        elif 'MCP tool=' in line:
            tool_match = re.search(r'tool=(\w+)', line)
            if tool_match:
                tool_name = tool_match.group(1)
                tool_counts[tool_name] += 1
                # Extract search queries
                if tool_name in ('search_archive', 'semantic_search'):
                    q_match = re.search(r"'query':\s*'([^']*)'", line)
                    if q_match:
                        q = q_match.group(1)
                        if tool_name == 'search_archive':
                            search_queries.append(q)
                        else:
                            semantic_queries.append(q)

    return {
        'since': first_ts,
        'until': last_ts,
        'connections': connections,
        'unique_visitors': len(unique_ips),
        'total_tool_calls': sum(tool_counts.values()),
        'tool_calls': dict(sorted(tool_counts.items(), key=lambda x: -x[1])),
        'search_queries': search_queries[-20:],  # last 20
        'semantic_queries': semantic_queries[-20:],
        'auth_failures': auth_failures,
        'sessions': sessions[-20:],
        'hourly': dict(sorted(hourly.items())),
        'persistent': _audit_log_path and str(_audit_log_path).startswith(str(DATA_DIR)),
    }


async def api_usage(request: Request):
    """Usage stats parsed from audit log."""
    stats = parse_audit_log()
    if stats is None:
        return JSONResponse({'empty': True, 'note': 'No usage data yet'})
    return JSONResponse(stats)


async def api_config(request: Request):
    """Public archive config for frontend JS."""
    return JSONResponse(_cfg.public_config())


# === App Assembly ===

def create_app():
    # Ensure media dirs exist (for StaticFiles mounts, even if empty)
    (DATA_DIR / 'images').mkdir(parents=True, exist_ok=True)
    (DATA_DIR / 'videos').mkdir(parents=True, exist_ok=True)

    mcp_routes = setup_mcp_routes()

    # Redirects for old URLs
    async def redirect_graph(request):
        view = request.query_params.get('view', '')
        open_param = request.query_params.get('open', '')
        if view == 'search':
            return RedirectResponse('/search.html', status_code=301)
        elif view == 'tweet-clusters':
            return RedirectResponse('/embeddings.html', status_code=301)
        elif open_param:
            return RedirectResponse(f'/concepts.html?open={open_param}', status_code=301)
        else:
            return RedirectResponse('/concepts.html', status_code=301)

    async def redirect_tweet_graph(request):
        tweet_id = request.query_params.get('id', '')
        if tweet_id:
            return RedirectResponse(f'/timeline.html?id={tweet_id}', status_code=301)
        return RedirectResponse('/timeline.html', status_code=301)

    routes = [
        # Redirects from old URLs
        Route('/graph.html', redirect_graph),
        Route('/tweet-graph.html', redirect_tweet_graph),
        # Admin
        Route('/admin/upload/{filename}', admin_upload, methods=['PUT']),
        Route('/admin/upload-chunk/{filename}/{index}', admin_upload_chunk, methods=['PUT']),
        Route('/admin/assemble/{filename}', admin_assemble, methods=['POST']),
        Route('/admin/upload-tar/{dirname}', admin_upload_tar, methods=['PUT']),
        Route('/admin/reload-db', admin_reload_db, methods=['POST']),
        Route('/admin/audit', admin_audit_log),
        Route('/admin/status', admin_status),
        # API
        Route('/api/search', api_search),
        Route('/api/semantic', api_semantic),
        Route('/api/concept_tweets', api_concept_tweets),
        Route('/api/combined', api_combined),
        Route('/api/similar', api_similar),
        Route('/api/models', api_models),
        Route('/api/stats', api_stats),
        Route('/api/tweets', api_tweets_batch),
        Route('/api/tweet-context/{id}', api_tweet_context),
        Route('/api/usage', api_usage),
        Route('/api/config', api_config),
        # Curator
        Route('/api/curator/check', api_curator_check),
        Route('/api/curator/edit', api_curator_edit, methods=['POST']),
        Route('/api/curator/pending', api_curator_pending),
        Route('/api/curator/resolve', api_curator_resolve, methods=['POST']),
        # Data files from volume
        Route('/graph_data.json', serve_data_file, name='graph_data'),
        Route('/cluster_data.json', serve_data_file, name='cluster_data'),
        Route('/tweets_index.json', serve_data_file, name='tweets_index'),
        # MCP
        *mcp_routes,
        # Media from volume
        Mount('/images', app=StaticFiles(directory=str(DATA_DIR / 'images'))),
        Mount('/videos', app=StaticFiles(directory=str(DATA_DIR / 'videos'))),
        # Static files last (catch-all)
        Mount('/', app=StaticFiles(directory=str(ARCHIVE_DIR), html=True)),
    ]

    app = Starlette(
        routes=routes,
        middleware=[
            Middleware(GZipMiddleware, minimum_size=1000),
            Middleware(BasicAuthMiddleware),
        ],
    )

    return app


app = create_app()


def main():
    auth_status = f"Basic Auth enabled (user: {AUTH_USER})" if AUTH_PASS else "No auth (local dev)"
    mcp_status = f"MCP: rate-limited, bearer token auth" if MCP_TOKEN else "MCP: rate-limited, no auth (set MCP_TOKEN to enable)"
    db_status = "DB ready" if get_conn() else f"DB not found at {DATA_DIR / _cfg.db_filename}"

    print(f"Starting archive server on http://localhost:{PORT}")
    print(f"  Static files: {ARCHIVE_DIR}")
    print(f"  Data dir: {DATA_DIR}")
    print(f"  Auth: {auth_status}")
    print(f"  {mcp_status}")
    print(f"  DB: {db_status}")
    print(f"  Endpoints:")
    print(f"    /api/search?q=...&limit=50")
    print(f"    /api/semantic?q=...&limit=50")
    print(f"    /api/concept_tweets?concept=...&limit=100")
    print(f"    /api/combined?keyword=...&concept=...&semantic=...&limit=50")
    print(f"    /api/similar?tweet_id=...&limit=20")
    print(f"    /admin/status  /admin/upload/{{filename}}")
    print(f"    /mcp/sse (SSE)")
    print()

    uvicorn.run(app, host='0.0.0.0', port=PORT, log_level='info')


if __name__ == '__main__':
    main()
