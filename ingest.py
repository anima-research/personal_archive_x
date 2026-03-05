#!/usr/bin/env python3
"""
Ingestion pipeline for new tweets.

Runs the full processing pipeline on tweets that haven't been fully processed yet:
  1. Download media (images, video thumbnails)
  2. Transcribe images
  3. Import transcriptions + compute compound_length
  4. Summarize tweets (cl >= 500, Haiku 4.5)
  5. Component embeddings (text, transcript, quoted, summary)
  6. Model tags (cl >= 500)
  7. V1 concept tagging (1000+ full, 200-999 existing-only)
  8. V2 concept tagging (1000+, existing-only)
  9. Graph rebuild (co-occurrence, clusters, centroids, UMAP, genesis)

Each step is idempotent — safe to re-run, skips already-done work.

Usage:
    python3 ingest.py                    # run full pipeline
    python3 ingest.py status             # show what needs doing
    python3 ingest.py media              # download media only
    python3 ingest.py transcribe         # transcribe only
    python3 ingest.py compound-length    # recompute compound_length
    python3 ingest.py summarize          # generate summaries
    python3 ingest.py embeddings         # component embeddings
    python3 ingest.py model-tags         # model name tagging
    python3 ingest.py tag-v1             # v1 concept tagging
    python3 ingest.py tag-v2             # v2 concept tagging
    python3 ingest.py graph              # rebuild graph + genesis
"""

import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import config

ARCHIVE_DIR = Path(__file__).parent
IMAGES_DIR = ARCHIVE_DIR / "images"
DB_PATH = config.db_path


def get_db():
    import db as db_module
    return db_module.get_db(), db_module


# === Status ===

def status():
    """Show what work remains across each pipeline step."""
    conn, db_mod = get_db()

    total = conn.execute("SELECT COUNT(*) FROM tweets WHERE embeddable = 1").fetchone()[0]
    print(f"Embeddable tweets: {total}")

    # Media: tweets with has_media=1 but missing image files
    need_media, have_media = _count_media_status(conn)
    print(f"\nMedia: {have_media} downloaded, {need_media} missing")

    # Transcriptions: tweets with images on disk but no transcription
    need_trans, have_trans = _count_transcription_status(conn)
    print(f"Transcriptions: {have_trans} done, {need_trans} need transcribing")

    # Compound length
    no_cl = conn.execute(
        "SELECT COUNT(*) FROM tweets WHERE (compound_length IS NULL OR compound_length = 0) AND embeddable = 1"
    ).fetchone()[0]
    print(f"Compound length: {no_cl} missing")

    # Summaries
    summarizable = conn.execute("""
        SELECT COUNT(*) FROM tweets
        WHERE embeddable = 1 AND COALESCE(is_external, 0) = 0
        AND COALESCE(compound_length, 0) >= 500
    """).fetchone()[0]
    try:
        summarized = conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]
    except Exception:
        summarized = 0
    print(f"Summaries: {summarized} done, {summarizable - summarized} remaining (cl >= 500)")

    # Embeddings
    no_emb = conn.execute("""
        SELECT COUNT(*) FROM tweets t
        WHERE t.embeddable = 1
        AND t.id NOT IN (SELECT DISTINCT tweet_id FROM embeddings)
    """).fetchone()[0]
    print(f"Embeddings: {no_emb} tweets with no embeddings")

    # Tags
    no_tags = conn.execute("""
        SELECT COUNT(*) FROM tweets t
        WHERE t.embeddable = 1
        AND COALESCE(t.compound_length, 0) >= 200
        AND t.id NOT IN (SELECT tweet_id FROM tweet_concepts)
        AND t.id NOT IN (SELECT tweet_id FROM tweet_concepts_v2)
        AND t.id NOT IN (SELECT tweet_id FROM tweet_models)
    """).fetchone()[0]
    print(f"Tags: {no_tags} taggable tweets (cl>=200) with no tags at all")


def _count_media_status(conn):
    """Returns (need_download, already_have) counts."""
    rows = conn.execute("""
        SELECT id, media_json FROM tweets
        WHERE has_media = 1 AND embeddable = 1 AND media_json LIKE '[%'
    """).fetchall()

    existing = set(os.listdir(IMAGES_DIR)) if IMAGES_DIR.exists() else set()
    need = 0
    have = 0

    for tid, mj in rows:
        media = json.loads(mj)
        for i, m in enumerate(media):
            url = m.get('url', '')
            if not url:
                continue
            if _find_media_file(existing, tid, i, url):
                have += 1
            else:
                need += 1

    return need, have


def _count_transcription_status(conn):
    """Returns (need_transcription, already_have) counts."""
    rows = conn.execute("""
        SELECT t.id, t.media_json FROM tweets t
        WHERE t.has_media = 1 AND t.embeddable = 1 AND t.media_json LIKE '[%'
    """).fetchall()

    existing_files = set(os.listdir(IMAGES_DIR)) if IMAGES_DIR.exists() else set()
    transcribed = set(r[0] for r in conn.execute(
        "SELECT DISTINCT tweet_id FROM transcriptions"
    ).fetchall())

    need = 0
    have = 0

    for tid, mj in rows:
        media = json.loads(mj)
        has_images_on_disk = False
        for i, m in enumerate(media):
            if m.get('type') in ('photo', 'video'):
                if _find_media_file(existing_files, tid, i, m.get('url', '')):
                    has_images_on_disk = True
                    break

        if not has_images_on_disk:
            continue

        if tid in transcribed:
            have += 1
        else:
            need += 1

    return need, have


def _find_media_file(existing_files, tweet_id, idx, url=''):
    """Check if a media file exists on disk."""
    ext = url.split('.')[-1].split('?')[0] if url else 'jpg'
    if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
        ext = 'jpg'

    candidates = [
        f"{tweet_id}_{idx}.{ext}",
        f"{tweet_id}_{idx}_thumb.{ext}",
    ]
    # Also try common extensions
    for try_ext in ('jpg', 'png', 'jpeg', 'gif', 'webp'):
        candidates.append(f"{tweet_id}_{idx}.{try_ext}")
        candidates.append(f"{tweet_id}_{idx}_thumb.{try_ext}")

    return any(c in existing_files for c in candidates)


# === Step 1: Download Media ===

def download_media(dry_run=False):
    """Download images and video thumbnails for tweets missing them."""
    conn, _ = get_db()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    rows = conn.execute("""
        SELECT id, media_json FROM tweets
        WHERE has_media = 1 AND embeddable = 1 AND media_json LIKE '[%'
    """).fetchall()

    existing = set(os.listdir(IMAGES_DIR))
    tasks = []  # (tweet_id, idx, url, media_type)

    for tid, mj in rows:
        media = json.loads(mj)
        for i, m in enumerate(media):
            url = m.get('url', '')
            if not url:
                continue
            if not _find_media_file(existing, tid, i, url):
                tasks.append((tid, i, url, m.get('type', 'photo')))

    if not tasks:
        print("All media already downloaded.")
        return 0

    print(f"Need to download {len(tasks)} media files")
    if dry_run:
        for tid, idx, url, mtype in tasks[:10]:
            print(f"  {tid}_{idx} ({mtype}): {url}")
        if len(tasks) > 10:
            print(f"  ... and {len(tasks) - 10} more")
        return len(tasks)

    success = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {}
        for tid, idx, url, mtype in tasks:
            f = pool.submit(_download_one, tid, idx, url)
            futures[f] = (tid, idx, url)

        for i, future in enumerate(as_completed(futures)):
            path, ok, err = future.result()
            if ok:
                success += 1
            else:
                failed += 1
                tid, idx, url = futures[future]
                print(f"  FAILED {tid}_{idx}: {err}")

            if (i + 1) % 50 == 0 or (i + 1) == len(tasks):
                print(f"  [{i+1}/{len(tasks)}] {success} ok, {failed} failed")

    print(f"Downloaded: {success}, Failed: {failed}")
    return success


def _download_one(tweet_id, idx, url):
    """Download a single media file. Returns (path, success, error)."""
    ext = url.split('.')[-1].split('?')[0]
    if ext not in ('jpg', 'jpeg', 'png', 'gif', 'webp'):
        ext = 'jpg'
    filename = f"{tweet_id}_{idx}.{ext}"
    local_path = IMAGES_DIR / filename

    if local_path.exists():
        return str(local_path), True, ''

    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        local_path.write_bytes(data)
        return str(local_path), True, ''
    except Exception as e:
        return str(local_path), False, str(e)


# === Step 2: Transcribe ===

def transcribe(limit=None, workers=15):
    """Transcribe images that haven't been transcribed yet. Delegates to transcribe.py."""
    # Import and run transcribe.py's run function directly
    import transcribe as transcribe_mod
    transcribe_mod.run(limit=limit, workers=workers)


# === Step 3: Import transcriptions + compound_length ===

def import_and_compute(conn=None, db_mod=None):
    """Import transcriptions from cache and recompute compound_length."""
    if conn is None:
        conn, db_mod = get_db()

    print("\n--- Importing transcriptions ---")
    db_mod.import_transcriptions(conn)

    print("\n--- Computing compound_length ---")
    db_mod.compute_compound_length(conn, only_missing=False)


# === Step 4: Summarize ===

def summarize(limit=None, workers=15):
    """Generate summaries for 500+ compound_length tweets."""
    import summarize as summarize_mod
    summarize_mod.run(limit=limit, workers=workers)


# === Step 5: Embeddings ===

def embeddings():
    """Generate component embeddings for tweets missing them."""
    import embeddings as embed_mod
    conn, _ = get_db()
    embed_mod.embed_components(conn)


# === Step 6: Model tags ===

def model_tags(limit=None):
    """Tag tweets with model names (cl >= 500)."""
    import model_tag
    model_tag.run(limit=limit)


# === Step 7: V1 concept tagging ===

def tag_v1(limit=None):
    """V1 concept tagging — 1000+ full (new concepts), 200-999 existing-only."""
    import tag
    tag.run(limit=limit)


# === Step 8: V2 concept tagging ===

def tag_v2(limit=None):
    """V2 concept tagging — 1000+, existing concepts only."""
    import tag_v2 as tag_v2_mod
    tag_v2_mod.run(limit=limit)


# === Step 9: Graph rebuild ===

def rebuild_graph():
    """Rebuild co-occurrence graph, clusters, centroids, UMAP, genesis data."""
    import embeddings as embed_mod
    conn, db_mod = get_db()

    print("Exporting graph (co-occurrence + Louvain clusters)...")
    db_mod.export_graph_json(conn)

    print("\nComputing concept centroids...")
    embed_mod.compute_concept_centroids(conn)

    print("\nComputing UMAP positions...")
    embed_mod.compute_umap_positions(conn)

    print("\nUpdating graph with positions...")
    embed_mod.update_graph_with_positions(conn)

    print("\nBuilding genesis data...")
    db_mod.build_genesis_data(conn)

    print("\nGraph rebuild complete.")


# === Full pipeline ===

def run_pipeline(skip_media=False, skip_transcribe=False, skip_summarize=False,
                  skip_embeddings=False, skip_tags=False, skip_graph=False,
                  transcribe_limit=None):
    """Run the full ingestion pipeline."""
    conn, db_mod = get_db()

    print("=" * 60)
    print("JANUS ARCHIVE INGESTION PIPELINE")
    print("=" * 60)

    # Step 1: Media
    if not skip_media:
        print("\n--- Step 1: Download media ---")
        download_media()
    else:
        print("\n--- Step 1: Download media (SKIPPED) ---")

    # Step 2: Transcribe
    if not skip_transcribe:
        print("\n--- Step 2: Transcribe images ---")
        transcribe(limit=transcribe_limit)
    else:
        print("\n--- Step 2: Transcribe images (SKIPPED) ---")

    # Step 3: Import + compound_length
    print("\n--- Step 3: Import transcriptions + compound_length ---")
    import_and_compute(conn, db_mod)

    # Step 4: Summarize
    if not skip_summarize:
        print("\n--- Step 4: Summarize (cl >= 500) ---")
        summarize()
    else:
        print("\n--- Step 4: Summarize (SKIPPED) ---")

    # Step 5: Embeddings
    if not skip_embeddings:
        print("\n--- Step 5: Component embeddings ---")
        embeddings()
    else:
        print("\n--- Step 5: Component embeddings (SKIPPED) ---")

    # Steps 6-8: Tagging
    if not skip_tags:
        print("\n--- Step 6: Model tags ---")
        model_tags()

        print("\n--- Step 7: V1 concept tagging ---")
        tag_v1()

        print("\n--- Step 8: V2 concept tagging ---")
        tag_v2()
    else:
        print("\n--- Steps 6-8: Tagging (SKIPPED) ---")

    # Step 9: Graph rebuild
    if not skip_graph:
        print("\n--- Step 9: Graph rebuild ---")
        rebuild_graph()
    else:
        print("\n--- Step 9: Graph rebuild (SKIPPED) ---")

    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    status()


# === CLI ===

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Archive ingestion pipeline")
    sub = parser.add_subparsers(dest='cmd')

    sub.add_parser('status', help='Show what needs processing')

    p = sub.add_parser('media', help='Download missing media')
    p.add_argument('--dry-run', action='store_true')

    p = sub.add_parser('transcribe', help='Transcribe images')
    p.add_argument('--limit', type=int, help='Max tweets to transcribe')
    p.add_argument('--workers', type=int, default=15)

    sub.add_parser('compound-length', help='Recompute compound_length')

    p = sub.add_parser('summarize', help='Generate summaries (cl >= 500)')
    p.add_argument('--limit', type=int)
    p.add_argument('--workers', type=int, default=15)

    sub.add_parser('embeddings', help='Generate component embeddings')

    p = sub.add_parser('model-tags', help='Tag with model names')
    p.add_argument('--limit', type=int)

    p = sub.add_parser('tag-v1', help='V1 concept tagging')
    p.add_argument('--limit', type=int)

    p = sub.add_parser('tag-v2', help='V2 concept tagging')
    p.add_argument('--limit', type=int)

    sub.add_parser('graph', help='Rebuild graph, clusters, centroids, UMAP, genesis')

    p = sub.add_parser('run', help='Run full pipeline')
    p.add_argument('--skip-media', action='store_true')
    p.add_argument('--skip-transcribe', action='store_true')
    p.add_argument('--skip-summarize', action='store_true')
    p.add_argument('--skip-embeddings', action='store_true')
    p.add_argument('--skip-tags', action='store_true')
    p.add_argument('--skip-graph', action='store_true')
    p.add_argument('--transcribe-limit', type=int)

    args = parser.parse_args()

    if args.cmd == 'status' or args.cmd is None:
        status()

    elif args.cmd == 'media':
        download_media(dry_run=args.dry_run)

    elif args.cmd == 'transcribe':
        transcribe(limit=args.limit, workers=args.workers)

    elif args.cmd == 'compound-length':
        conn, db_mod = get_db()
        db_mod.compute_compound_length(conn, only_missing=False)

    elif args.cmd == 'summarize':
        summarize(limit=args.limit, workers=args.workers)

    elif args.cmd == 'embeddings':
        embeddings()

    elif args.cmd == 'model-tags':
        model_tags(limit=args.limit)

    elif args.cmd == 'tag-v1':
        tag_v1(limit=args.limit)

    elif args.cmd == 'tag-v2':
        tag_v2(limit=args.limit)

    elif args.cmd == 'graph':
        rebuild_graph()

    elif args.cmd == 'run':
        run_pipeline(
            skip_media=args.skip_media,
            skip_transcribe=args.skip_transcribe,
            skip_summarize=args.skip_summarize,
            skip_embeddings=args.skip_embeddings,
            skip_tags=args.skip_tags,
            skip_graph=args.skip_graph,
            transcribe_limit=args.transcribe_limit,
        )


if __name__ == '__main__':
    main()
