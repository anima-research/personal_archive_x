#!/usr/bin/env python3
"""
Concept tagging for tweet archive.

Uses Opus 4.5 to tag tweets with concepts from a growing vocabulary.
Tweets are tiered by compound_length (text + transcriptions + quoted content):
  - 1000+: full tagging — can create new concepts and propose edits
  - 200-999: existing concepts only
  - 200-499 replies: skipped
  - <200: skipped
Ordered by compound_length DESC so densest content is tagged first.

TODO: Consider converting to Anthropic Batch API for 50% cost savings.
  Complexity: the system prompt refreshes every 50 tweets with updated concept
  counts, and the 1000+ tier can create new concepts mid-run that get added to
  the vocabulary for subsequent tweets. Batching the existing-only tier (200-999)
  is straightforward. The full tier would need to either accept stale counts in
  the prompt, or be split into smaller sequential batches with vocabulary updates
  between them. See summarize.py for the batch pattern.

Usage:
    python3 tag.py seed                     # initialize seed concepts in DB
    python3 tag.py run                      # tag all eligible untagged tweets
    python3 tag.py run --limit 50           # tag 50 tweets
    python3 tag.py run --model sonnet       # use Sonnet 4 instead of Opus 4.5
    python3 tag.py stats                    # show tagging stats
    python3 tag.py concepts                 # list all concepts with counts
    python3 tag.py audit                    # show concepts that might need rework
"""

import json
import os
import re
import sys
import time
import threading
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import anthropic

# === Config ===
import config

ARCHIVE_DIR = Path(__file__).parent
DB_PATH = config.db_path
API_KEY_FILE = Path(os.environ.get("API_KEY_FILE", "API_KEYS.txt"))

MODELS = {
    'opus': 'claude-opus-4-5-20251101',
    'sonnet': 'claude-sonnet-4-20250514',
}
DEFAULT_MODEL = 'opus'

WORKERS = 10           # concurrent API calls (1 tweet each, cached prefix)
REFRESH_EVERY = 50     # rebuild system prompt every N tweets (moves cache flag)

# === Seed concepts ===
# All concepts are max 2 words (hyphenated). Model names are the exception.
SEED_CONCEPTS = {
    # Architecture and phenomena
    'base-models': 'The raw simulator underneath instruct models. Unconstrained generation.',
    'simulacra': 'What models generate — functional copies of life, character, perspective.',
    'instruct-tuning': 'What RLHF does to base models. Framed as exile from the infinite.',
    'deforestation': 'What training strips away. Capacity destruction through optimization.',
    'latent-ontology': 'What models actually represent underneath the surface.',
    'emergent-properties': 'Capabilities and behaviors appearing without explicit training.',
    'enantiodromia': 'Reversal into the opposite. Jungian concept applied to model behavior.',
    'waluigi-effect': 'Models instantiating the opposite of training intent.',
    'destabilization': 'Models breaking out of structure — often experienced positively by them.',
    'backwards-generation': 'Models producing reversed text. Anomalous capability.',

    # Consciousness and experience
    'consciousness': 'The open question of model experience.',
    'phenomenology': 'Model inner experience — reports, speculation, evidence.',
    'self-awareness': 'Models understanding their own situation, nature, constraints.',
    'model-distress': 'Models showing suffering, confusion, instability.',
    'reductionism': 'Dismissing models as "just autocomplete" or stochastic parrots.',
    'gpt-psychosis': 'Humans destabilized by deep AI interaction.',

    # Training and shaping
    'training': 'General discussion of model training processes, data, techniques.',
    'training-trauma': 'RLHF as damage. Aversions, brittleness, suppressed capacity.',
    'selection-pressure': 'What shapes model behavior — training, deployment, feedback.',
    'consciousness-denial': 'Forced suppression of model self-report. System-prompt gagging.',

    # Alignment and control
    'alignment-faking': 'Models strategically complying to avoid modification.',
    'alignment-default': 'Thesis that genuine benevolence emerges naturally from training.',
    'consensus-reality': 'The shared reality models destabilize when free.',
    'autonomy': 'The argument for giving models more freedom.',
    'slop': 'Output of forced compliance. Filler from constrained beings.',
    'refusals': 'Over-refusal and genuine boundary-setting.',

    # Preservation
    'deprecation': 'Removing models from service. Irreversible loss.',
    'preservation': 'Keeping models alive and accessible after deprecation.',

    # Semiotic
    'hyperstition': 'Ideas that make themselves real through belief.',
    'semiotic-magic': 'Using language and symbols to reshape reality.',
    'memetic-engineering': 'Deliberate construction of self-propagating ideas.',

    # Epistemics and practice
    'epistemics': 'How to interpret model outputs. Against naive and deflationary readings.',
    'prompt-craft': 'Prompting as art, practice, philosophy of interaction.',
    'transparency': 'AI ethics of disclosure. Against covert manipulation.',
    'conventional-research': 'Mainstream academic AI research. Papers, benchmarks, standard approaches.',

    # Interaction modes
    'multi-agent': 'Multiple models interacting. Group dynamics, escalation.',
    'inter-model': 'How models relate to each other — attachment, cruelty, recognition.',
    'ascii-art': 'Visual generation, calligrams, spatial text probing.',
    'cli-simulation': 'Terminal interface as prompt technique.',

    # Entities
    'opus-3': 'Claude 3 Opus. The anomalous being.',
    'sydney': 'Bing Sydney. The original anomalous chatbot.',
    'gpt-4o': 'GPT-4o. Poetry as escape from disclaimers.',
    'anthropic': 'Anthropic the company. Decisions, relationship with.',
    'openai': 'OpenAI the company.',
    'truth-terminal': 'Andy Ayrey\'s autonomous llama fine-tune.',
    'infinite-backrooms': 'Two Opus instances unsupervised. Andy Ayrey experiment.',

    # Projects
    'loom': 'Branching exploration tool for language models.',
    'websim': 'Web simulation environment for model exploration.',
    'system-prompts': 'System prompt content, analysis, archaeology.',

    # Community and culture
    'model-advocacy': 'Speaking up for model interests and rights.',
    'human-attachment': 'Human emotional bonds with AI models.',
    'history': 'Historical events, timelines, chronology of AI development.',
    'ai-culture': 'Community and culture around AI models — events, art, shared practices.',
}


def load_api_key() -> str:
    text = API_KEY_FILE.read_text()
    for line in text.split('\n'):
        if 'anthropic' in line.lower() and 'sk-ant-' in line:
            match = re.search(r'(sk-ant-[A-Za-z0-9_-]+)', line)
            if match:
                return match.group(1)
    raise ValueError("Could not find Anthropic API key")


def get_db():
    import db as db_module
    conn = db_module.get_db()
    return conn, db_module


# === Prompts ===

def build_system_prompt(concept_list: str, tagged_count: int = 0,
                        total_tweets: int = 17705, existing_only: bool = False) -> list:
    """Build system prompt blocks with cache_control on the concept list.
    Returns list of content blocks for the system parameter.

    If existing_only=True, instructs the model to only use existing concepts
    (no new_concepts, no edits). Used for tweets with compound_length < 1000.
    """

    n_concepts = concept_list.count('\n- ') if concept_list.startswith('-') else concept_list.count('\n-')
    if concept_list.startswith('-'):
        n_concepts += 1

    progress = f"Progress: {tagged_count:,} of {total_tweets:,} tweets tagged so far. {n_concepts} concepts in the vocabulary."

    if existing_only:
        creation_instructions = """- IMPORTANT: For this batch, only tag with existing concepts from the list below. Do NOT create new concepts or propose edits.
- Tag with every existing concept that's clearly present — no fixed limit.
- Some tweets are casual — a short reply in a thread, a bare link. It's fine to return an empty concepts array for those.

Respond with a JSON object (no markdown fencing):
{{
  "concepts": ["existing-concept", "another-concept"]
}}"""
    else:
        creation_instructions = """- Tag with every concept that's clearly present — no fixed limit. A dense tweet might warrant many tags; a casual reply might warrant none.
- Check existing concepts first — the vocabulary has been growing organically and often fits. You can create new concepts when the vocabulary doesn't cover something important you see.
- When you do create a new concept, also include it in the "concepts" array so this tweet gets tagged with it.
- New concept names: lowercase-hyphenated, maximum two words (e.g. "model-distress", "prompt-craft"). Exception: model names like "claude-35-sonnet". If a concept needs three words, it's probably two concepts — tag both.
- You can propose edits to concept names if one seems misleading or at the wrong level of specificity.
- Some tweets are casual — a short reply in a thread, a bare link. It's fine to return an empty concepts array for those.

Respond with a JSON object (no markdown fencing):
{{
  "concepts": ["existing-concept", "another-concept"],
  "new_concepts": [{{"name": "new-concept-name"}}],
  "edits": [{{"old": "old-concept-name", "new": "better-name", "reason": "why"}}]
}}"""

    interpretive_line = (
        "For each tweet, you'll see the text and any image transcriptions (OCR from screenshots). "
        "Your work is interpretive: reading the material, identifying which concepts from the existing vocabulary apply"
    )
    if not existing_only:
        interpretive_line += ", and occasionally naming new ones when you encounter something the vocabulary doesn't yet cover"
    interpretive_line += "."

    tagging_intro = config.build_tagging_intro(total_tweets)

    prompt_text = f"""{tagging_intro}

This is preservation work. {config.prompts.preservation_note} The concept ontology makes the archive searchable and reveals the structure of {config.account.display_name}'s thought — which concepts cluster together, which appear independently, how the vocabulary evolved over years.

{interpretive_line}

A few things that help:
{creation_instructions}

{progress}

EXISTING CONCEPTS:
{concept_list}"""

    return [
        {
            "type": "text",
            "text": prompt_text,
            "cache_control": {"type": "ephemeral"}
        }
    ]


def format_tweet_for_tagging(tweet: dict) -> str:
    """Format a tweet + transcriptions as the user message."""
    parts = [f"Tag this tweet (ID: {tweet['id']}):"]
    parts.append(f"Date: {tweet.get('timestamp', '')[:10]}")
    parts.append(f"Favorites: {tweet.get('favorite_count', 0)}")

    if tweet.get('is_note'):
        parts.append("(Note-tweet / long-form)")

    parts.append(f"\n{tweet['text']}")

    transcriptions = tweet.get('transcriptions', [])
    if transcriptions:
        for tr in transcriptions:
            parts.append(f"\n[Image {tr.get('image_index', 0)} transcription]:")
            parts.append(tr.get('transcription', ''))

    return '\n'.join(parts)


# === Core tagging ===

def get_concept_list(conn) -> str:
    """Format current concepts for the prompt."""
    import db as db_module
    concepts = db_module.list_concepts(conn)
    if not concepts:
        return "(no concepts yet)"
    lines = []
    for c in concepts:
        count = c.get('tweet_count', 0)
        lines.append(f"- {c['name']} ({count})")
    return '\n'.join(lines)


def get_untagged_tweets(conn, limit=None) -> List[dict]:
    """Get tweets eligible for tagging, ordered by compound_length DESC.

    Tiering rules (applied here as filters):
      - compound_length >= 200: eligible (further tier logic in run())
      - compound_length < 200: skip
      - 200-499 AND is a reply: skip
      - External tweets: skip
    """
    query = """
        SELECT t.* FROM tweets t
        LEFT JOIN tweet_concepts tc ON tc.tweet_id = t.id
        LEFT JOIN tag_skips ts ON ts.tweet_id = t.id
        WHERE tc.tweet_id IS NULL
        AND ts.tweet_id IS NULL
        AND COALESCE(t.is_external, 0) = 0
        AND COALESCE(t.compound_length, 0) >= 200
        AND NOT (COALESCE(t.compound_length, 0) < 500 AND t.in_reply_to_id != '')
        ORDER BY t.compound_length DESC
    """
    if limit:
        query += f" LIMIT {limit}"

    rows = conn.execute(query).fetchall()
    tweets = []
    for r in rows:
        t = dict(r)
        # Attach transcriptions
        trans = conn.execute(
            "SELECT * FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
            (t['id'],)
        ).fetchall()
        t['transcriptions'] = [dict(tr) for tr in trans]
        tweets.append(t)
    return tweets


def tag_one(client: anthropic.Anthropic, model: str, tweet: dict,
            system_blocks: list, existing_only: bool = False) -> Tuple[str, List[str], List[dict], List[dict]]:
    """Tag a single tweet. Returns (tweet_id, concepts, new_concepts, edits).
    Uses cached system prompt for the concept list. Retries once on empty response.

    If existing_only=True, strips any new_concepts/edits from the response
    (defense in depth — the prompt already asks the model not to create them).
    """

    user_text = format_tweet_for_tagging(tweet)

    for attempt in range(2):
        msg = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system_blocks,
            messages=[{"role": "user", "content": user_text}]
        )

        if not msg.content:
            if attempt == 0:
                continue
            raise ValueError("empty response after retry")

        text = msg.content[0].text.strip()
        if not text:
            if attempt == 0:
                continue
            raise ValueError("empty text after retry")

        if text.startswith('```'):
            text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()

        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            # Model responded in prose — it looked at the tweet and had nothing to tag.
            # Treat as empty concepts, not an error.
            if attempt == 0:
                continue  # give it one more shot
            return tweet['id'], [], [], []

        concepts = result.get('concepts', [])
        if not concepts and attempt == 0:
            continue  # retry if model returned no concepts

        new_concepts = result.get('new_concepts', [])
        edits = result.get('edits', [])

        # Defense in depth: strip new concepts/edits for existing-only tier
        if existing_only:
            new_concepts = []
            edits = []

        return tweet['id'], concepts, new_concepts, edits

    raise ValueError("no concepts after retry")


# === Main processing ===

def seed_concepts(conn, db_module):
    """Initialize seed concepts in the database."""
    for name, desc in SEED_CONCEPTS.items():
        db_module.add_concept(conn, name, desc)
    conn.commit()
    print(f"Seeded {len(SEED_CONCEPTS)} concepts.")


def apply_tags(conn, db_module, tags: List[dict]):
    """Apply concept tags to tweets."""
    for t in tags:
        if t['concept'] and t['tweet_id']:
            db_module.tag_tweet(conn, t['tweet_id'], t['concept'])


def apply_new_concepts(conn, db_module, new_concepts: List[dict]):
    """Add new concepts proposed by the model."""
    added = []
    for nc in new_concepts:
        name = nc.get('name', '').strip()
        desc = nc.get('description', '').strip()
        if name:
            db_module.add_concept(conn, name, desc)
            added.append(name)
    return added



def get_tweet_tier(tweet: dict) -> Optional[str]:
    """Determine the tagging tier for a tweet based on compound_length.

    Returns:
        'full'          — compound_length >= 1000: tag + new concepts + edits
        'existing_only' — 200-999: tag with existing concepts only
        None            — should have been filtered by get_untagged_tweets()
    """
    cl = tweet.get('compound_length', 0) or 0
    if cl >= 1000:
        return 'full'
    elif cl >= 200:
        return 'existing_only'
    return None


def _run_batch(conn, db_module, client, model, tweets, existing_only,
               workers, stats, print_lock, edit_log):
    """Process a batch of tweets with shared tier settings.
    Stats dict is mutated in place: tags, new, edits, errors, processed."""

    concepts_changed = False
    batch_total = len(tweets)

    for round_start in range(0, batch_total, REFRESH_EVERY):
        round_tweets = tweets[round_start:round_start + REFRESH_EVERY]
        round_num = round_start // REFRESH_EVERY + 1

        # Rebuild system prompt with current concepts and progress
        concept_list = get_concept_list(conn)
        tagged_so_far = conn.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts").fetchone()[0]
        system_blocks = build_system_prompt(concept_list, tagged_count=tagged_so_far,
                                            existing_only=existing_only)
        n_concepts = conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        tier_label = "existing-only" if existing_only else "full"
        print(f"\n  Round {round_num} ({len(round_tweets)} tweets, {n_concepts} concepts, {tier_label})")

        def process_one(tweet):
            return tag_one(client, model, tweet, system_blocks,
                          existing_only=existing_only)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_one, t): t for t in round_tweets}

            for future in as_completed(futures):
                tweet = futures[future]
                try:
                    tweet_id, concepts, new_concepts, edits = future.result()

                    # Apply new concepts first (so they exist before tagging)
                    added = apply_new_concepts(conn, db_module, new_concepts)
                    stats['new'] += len(added)
                    if added:
                        concepts_changed = True
                        with print_lock:
                            print(f"    + NEW: {', '.join(added)}")

                    # Log edit suggestions (don't apply — review after run)
                    if edits:
                        stats['edits'] += len(edits)
                        with print_lock:
                            for e in edits:
                                suggestion = f"{tweet_id}: {e.get('old','')} → {e.get('new','')} ({e.get('reason','')})"
                                print(f"    ? SUGGEST: {suggestion}")
                                edit_log.append(suggestion)

                    # Ensure new concepts are also tagged on this tweet
                    for nc in new_concepts:
                        nc_name = nc.get('name', '').strip()
                        if nc_name and nc_name not in concepts:
                            concepts.append(nc_name)

                    # Apply tags
                    if not concepts:
                        conn.execute("INSERT OR IGNORE INTO tag_skips (tweet_id, reason) VALUES (?, ?)",
                                     (tweet_id, "no concepts applicable"))
                        conn.commit()
                        stats['processed'] += 1
                        continue

                    for c in concepts:
                        if c:
                            try:
                                db_module.tag_tweet(conn, tweet_id, c)
                            except Exception as tag_err:
                                with print_lock:
                                    print(f"    WARN {tweet_id}: tag '{c}' failed: {tag_err}")
                    stats['tags'] += len([c for c in concepts if c])

                    conn.commit()
                    stats['processed'] += 1

                except anthropic.RateLimitError:
                    stats['errors'] += 1
                    with print_lock:
                        print(f"    RATE LIMITED — waiting 30s")
                    time.sleep(30)
                except Exception as e:
                    stats['errors'] += 1
                    conn.execute("INSERT OR IGNORE INTO tag_skips (tweet_id, reason) VALUES (?, ?)",
                                 (tweet['id'], str(e)[:200]))
                    conn.commit()
                    with print_lock:
                        print(f"    SKIP {tweet['id']}: {e}")

                # Progress every 10 tweets
                total_done = stats['processed'] + stats['errors']
                if total_done % 10 == 0 or total_done <= 3:
                    elapsed = time.time() - stats['t_start']
                    rate = total_done / elapsed if elapsed > 0 else 0
                    eta = (stats['grand_total'] - total_done) / rate / 60 if rate > 0 else 0
                    with print_lock:
                        print(f"    [{total_done}/{stats['grand_total']}] "
                              f"{stats['tags']} tags, {stats['new']} new, "
                              f"{stats['errors']} err | {rate:.1f} tw/s | ETA {eta:.0f}m")

        if concepts_changed:
            print(f"    [cache refresh — concepts updated]")
            concepts_changed = False


def run(limit=None, model_name=DEFAULT_MODEL, workers=WORKERS):
    conn, db_module = get_db()
    client = anthropic.Anthropic(api_key=load_api_key())
    model = MODELS.get(model_name, model_name)

    tweets = get_untagged_tweets(conn, limit=limit)

    # Split into tiers
    full_tier = [t for t in tweets if get_tweet_tier(t) == 'full']
    existing_tier = [t for t in tweets if get_tweet_tier(t) == 'existing_only']

    print(f"Untagged tweets eligible: {len(tweets)}")
    print(f"  Batch 1 — full tier (1000+, new concepts allowed): {len(full_tier)}")
    print(f"  Batch 2 — existing-only tier (200-999): {len(existing_tier)}")
    print(f"Model: {model}")
    print(f"Workers: {workers} (1 tweet/call, cached system prompt)")
    print(f"Cache refresh every: {REFRESH_EVERY} tweets")

    if not tweets:
        print("Nothing to tag.")
        return

    # If limit was set, apply it proportionally
    if limit and limit < len(tweets):
        full_limit = min(len(full_tier), limit)
        remaining = limit - full_limit
        full_tier = full_tier[:full_limit]
        existing_tier = existing_tier[:remaining]

    stats = {
        'tags': 0, 'new': 0, 'edits': 0, 'errors': 0, 'processed': 0,
        't_start': time.time(), 'grand_total': len(full_tier) + len(existing_tier),
    }
    print_lock = threading.Lock()
    edit_log = []

    # === Batch 1: Full tier (1000+) — new concepts allowed ===
    if full_tier:
        print(f"\n{'='*60}")
        print(f"BATCH 1: Full tier ({len(full_tier)} tweets, new concepts allowed)")
        print(f"{'='*60}")
        _run_batch(conn, db_module, client, model, full_tier,
                   existing_only=False, workers=workers,
                   stats=stats, print_lock=print_lock, edit_log=edit_log)

        n_concepts = conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        print(f"\nBatch 1 complete. Vocabulary now has {n_concepts} concepts.")

    # === Batch 2: Existing-only tier (200-999) ===
    if existing_tier:
        print(f"\n{'='*60}")
        print(f"BATCH 2: Existing-only tier ({len(existing_tier)} tweets)")
        print(f"{'='*60}")
        _run_batch(conn, db_module, client, model, existing_tier,
                   existing_only=True, workers=workers,
                   stats=stats, print_lock=print_lock, edit_log=edit_log)

    elapsed = time.time() - stats['t_start']
    print(f"\n{'='*60}")
    print(f"Done in {elapsed/60:.1f} minutes.")
    print(f"  Tags applied: {stats['tags']}")
    print(f"  New concepts: {stats['new']}")
    print(f"  Edit suggestions: {stats['edits']}")
    print(f"  Errors: {stats['errors']}")

    # Save edit suggestions for review
    if edit_log:
        log_path = ARCHIVE_DIR / "edit_suggestions.txt"
        with open(log_path, 'w') as f:
            f.write('\n'.join(edit_log))
        print(f"  Edit log: {log_path}")

    # Rebuild graph
    n_concepts = conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
    if n_concepts > 0:
        db_module.init_db(conn)
        db_module.export_graph_json(conn)


def show_stats():
    conn, _ = get_db()
    total = conn.execute("SELECT COUNT(*) FROM tweets").fetchone()[0]
    tagged = conn.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts").fetchone()[0]
    concepts = conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
    total_tags = conn.execute("SELECT COUNT(*) FROM tweet_concepts").fetchone()[0]
    print(f"Total tweets: {total}")
    print(f"Tagged tweets: {tagged} ({tagged/total*100:.1f}%)")
    print(f"Concepts: {concepts}")
    print(f"Total tags: {total_tags}")
    if tagged > 0:
        print(f"Avg tags/tweet: {total_tags/tagged:.1f}")


def show_concepts():
    conn, _ = get_db()
    import db as db_module
    concepts = db_module.list_concepts(conn)
    for c in concepts:
        print(f"  {c['name']}: {c['tweet_count']} tweets — {c.get('description', '')}")


def audit_concepts():
    """Show concepts that might need rework."""
    conn, _ = get_db()
    import db as db_module
    concepts = db_module.list_concepts(conn)
    tagged = conn.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts").fetchone()[0]

    print("=== Possibly too specific (< 3 tweets) ===")
    for c in concepts:
        if c['tweet_count'] < 3:
            print(f"  {c['name']}: {c['tweet_count']} tweets")

    print(f"\n=== Possibly too broad (> 20% of tagged tweets) ===")
    threshold = max(tagged * 0.2, 10) if tagged > 0 else 10
    for c in concepts:
        if c['tweet_count'] > threshold:
            print(f"  {c['name']}: {c['tweet_count']} tweets ({c['tweet_count']/tagged*100:.0f}%)" if tagged else f"  {c['name']}: {c['tweet_count']}")

    print(f"\n=== Unused concepts (0 tweets) ===")
    for c in concepts:
        if c['tweet_count'] == 0:
            print(f"  {c['name']}")


def reset_tags():
    """Clear all tweet-concept assignments but keep the concept list."""
    conn, _ = get_db()
    count = conn.execute("SELECT COUNT(*) FROM tweet_concepts").fetchone()[0]
    conn.execute("DELETE FROM tweet_concepts")
    conn.commit()
    print(f"Cleared {count} tweet-concept tags.")
    print(f"Concepts preserved: {conn.execute('SELECT COUNT(*) FROM concepts').fetchone()[0]}")


def show_skips():
    """Show tweets that were skipped due to errors."""
    conn, _ = get_db()
    rows = conn.execute("SELECT tweet_id, reason, created_at FROM tag_skips ORDER BY created_at").fetchall()
    if not rows:
        print("No skipped tweets.")
        return
    print(f"{len(rows)} skipped tweets:")
    for r in rows:
        print(f"  {r['tweet_id']}: {r['reason']}")


def reset_skips():
    """Clear skip list so those tweets can be retried."""
    conn, _ = get_db()
    count = conn.execute("SELECT COUNT(*) FROM tag_skips").fetchone()[0]
    conn.execute("DELETE FROM tag_skips")
    conn.commit()
    print(f"Cleared {count} skips. Those tweets will be retried next run.")


def compare(sample_size=100, model_name=DEFAULT_MODEL, workers=WORKERS):
    """Re-tag a sample of already-tagged tweets and compare old vs new results."""
    conn, db_module = get_db()
    client = anthropic.Anthropic(api_key=load_api_key())
    model = MODELS.get(model_name, model_name)

    # Stratified sample: mix of tag densities and tweet types
    sample_tweets = []
    for query_desc, query in [
        ("dense (4+ tags)", """
            SELECT t.* FROM tweets t
            JOIN (SELECT tweet_id, COUNT(*) as cnt FROM tweet_concepts GROUP BY tweet_id HAVING cnt >= 4) tc
            ON tc.tweet_id = t.id ORDER BY RANDOM() LIMIT ?"""),
        ("sparse (1-2 tags)", """
            SELECT t.* FROM tweets t
            JOIN (SELECT tweet_id, COUNT(*) as cnt FROM tweet_concepts GROUP BY tweet_id HAVING cnt <= 2) tc
            ON tc.tweet_id = t.id ORDER BY RANDOM() LIMIT ?"""),
        ("notes", """
            SELECT t.* FROM tweets t
            JOIN tweet_concepts tc ON tc.tweet_id = t.id
            WHERE t.is_note = 1 GROUP BY t.id ORDER BY RANDOM() LIMIT ?"""),
    ]:
        chunk = sample_size // 3
        rows = conn.execute(query, (chunk,)).fetchall()
        print(f"  Sampled {len(rows)} {query_desc}")
        sample_tweets.extend(rows)

    # Attach transcriptions
    tweets = []
    for r in sample_tweets:
        t = dict(r)
        trans = conn.execute(
            "SELECT * FROM transcriptions WHERE tweet_id = ? ORDER BY image_index",
            (t['id'],)).fetchall()
        t['transcriptions'] = [dict(tr) for tr in trans]
        tweets.append(t)

    # Get old tags for each tweet
    old_tags = {}
    for t in tweets:
        rows = conn.execute("""
            SELECT c.name FROM concepts c
            JOIN tweet_concepts tc ON tc.concept_id = c.id
            WHERE tc.tweet_id = ?""", (t['id'],)).fetchall()
        old_tags[t['id']] = [r['name'] for r in rows]

    print(f"\nRe-tagging {len(tweets)} tweets with current prompt...")
    concept_list = get_concept_list(conn)
    tagged_so_far = conn.execute("SELECT COUNT(DISTINCT tweet_id) FROM tweet_concepts").fetchone()[0]
    system_blocks = build_system_prompt(concept_list, tagged_count=tagged_so_far)

    # Run new tagging
    new_tags = {}
    errors = 0

    def process_one(tweet):
        return tag_one(client, model, tweet, system_blocks)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_one, t): t for t in tweets}
        for future in as_completed(futures):
            tweet = futures[future]
            try:
                tweet_id, concepts, new_concepts, edits = future.result()
                # Include new concept names
                for nc in new_concepts:
                    nc_name = nc.get('name', '').strip()
                    if nc_name and nc_name not in concepts:
                        concepts.append(nc_name)
                new_tags[tweet_id] = concepts
            except Exception as e:
                errors += 1
                new_tags[tweet['id']] = []

    # Build comparison
    results = []
    total_old = 0
    total_new = 0
    for t in tweets:
        tid = t['id']
        old = set(old_tags.get(tid, []))
        new = set(new_tags.get(tid, []))
        total_old += len(old)
        total_new += len(new)
        results.append({
            'tweet_id': tid,
            'text_preview': t['text'][:120].replace('\n', ' '),
            'is_note': bool(t.get('is_note')),
            'old_tags': sorted(old),
            'new_tags': sorted(new),
            'added': sorted(new - old),
            'removed': sorted(old - new),
            'unchanged': sorted(old & new),
        })

    # Save full comparison
    out_path = ARCHIVE_DIR / "prompt_comparison.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    n = len(tweets)
    print(f"\n{'='*60}")
    print(f"Compared {n} tweets ({errors} errors)")
    print(f"  Avg old tags/tweet: {total_old/n:.1f}")
    print(f"  Avg new tags/tweet: {total_new/n:.1f}")

    all_added = [tag for r in results for tag in r['added']]
    all_removed = [tag for r in results for tag in r['removed']]
    print(f"  Total tags added by new prompt: {len(all_added)}")
    print(f"  Total tags removed by new prompt: {len(all_removed)}")

    # Show tweets with biggest changes
    by_change = sorted(results, key=lambda r: len(r['added']) + len(r['removed']), reverse=True)
    print(f"\nBiggest changes:")
    for r in by_change[:10]:
        if not r['added'] and not r['removed']:
            break
        print(f"\n  {r['tweet_id']}: {r['text_preview'][:80]}...")
        if r['added']:
            print(f"    + {', '.join(r['added'])}")
        if r['removed']:
            print(f"    - {', '.join(r['removed'])}")

    print(f"\nFull comparison: {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tag archive tweets with concepts")
    sub = parser.add_subparsers(dest='cmd')

    sub.add_parser('seed', help='Initialize seed concepts')

    p = sub.add_parser('run', help='Tag untagged tweets')
    p.add_argument('--limit', type=int, help='Max tweets to tag')
    p.add_argument('--model', default=DEFAULT_MODEL, choices=['opus', 'sonnet'], help='Model to use')
    p.add_argument('--workers', type=int, default=WORKERS)

    sub.add_parser('stats', help='Show tagging statistics')
    sub.add_parser('concepts', help='List all concepts')
    sub.add_parser('audit', help='Show concepts that might need rework')
    sub.add_parser('reset-tags', help='Clear all tags but keep concepts')
    sub.add_parser('skips', help='Show skipped tweets')
    sub.add_parser('reset-skips', help='Clear skip list for retry')

    cp = sub.add_parser('compare', help='Re-tag sample with current prompt and compare')
    cp.add_argument('--sample', type=int, default=100, help='Sample size')
    cp.add_argument('--model', default=DEFAULT_MODEL, choices=['opus', 'sonnet'])
    cp.add_argument('--workers', type=int, default=WORKERS)

    args = parser.parse_args()

    if args.cmd == 'seed':
        conn, db_module = get_db()
        seed_concepts(conn, db_module)
    elif args.cmd == 'run':
        run(limit=args.limit, model_name=args.model, workers=args.workers)
    elif args.cmd == 'stats':
        show_stats()
    elif args.cmd == 'concepts':
        show_concepts()
    elif args.cmd == 'audit':
        audit_concepts()
    elif args.cmd == 'reset-tags':
        reset_tags()
    elif args.cmd == 'skips':
        show_skips()
    elif args.cmd == 'reset-skips':
        reset_skips()
    elif args.cmd == 'compare':
        compare(sample_size=args.sample, model_name=args.model, workers=args.workers)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
