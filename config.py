"""Archive configuration loader.

Reads archive_config.json for account-specific values (username, branding, prompts).
All scripts import from here instead of hardcoding identities.
"""

import json
import os
from pathlib import Path


ARCHIVE_DIR = Path(__file__).parent
_default_path = ARCHIVE_DIR / 'archive_config.json'
_example_path = ARCHIVE_DIR / 'archive_config.example.json'
_config_path = os.environ.get('ARCHIVE_CONFIG', str(_default_path if _default_path.exists() else _example_path))


class _Namespace:
    """Dict-to-attribute access."""
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, _Namespace(v) if isinstance(v, dict) else v)

    def get(self, key, default=None):
        return getattr(self, key, default)


def _load():
    with open(_config_path) as f:
        return json.load(f)


_raw = _load()

# Typed access: cfg.account.username, cfg.archive.name, etc.
account = _Namespace(_raw.get('account', {}))
archive = _Namespace(_raw.get('archive', {}))
prompts = _Namespace(_raw.get('prompts', {}))

# Derived paths
db_filename = archive.db_filename
db_path = ARCHIVE_DIR / db_filename
data_dir = Path(os.environ.get('DATA_DIR', str(ARCHIVE_DIR)))


def tweet_url(tweet_id):
    """Build X/Twitter URL for a tweet."""
    return f"https://x.com/{account.username}/status/{tweet_id}"


def build_tagging_intro(total_tweets=None):
    """Build the opening paragraph for concept tagging prompts."""
    count = f"{total_tweets:,} tweets" if total_tweets else "tweets"
    return (
        f"You're helping build a concept ontology for the archive of "
        f"@{account.username} ({account.display_name}), "
        f"{prompts.account_context}. "
        f"The archive is {count}: "
        f"{prompts.archive_description}."
    )


def build_summary_intro():
    """Build the system prompt intro for summarization."""
    return (
        f"You're writing summaries for a research archive — the collected tweets of "
        f"@{account.username} ({account.display_name}), who "
        f"{prompts.account_context}."
    )


def build_analysis_intro():
    """Build the prompt intro for tweet analysis."""
    return (
        f"You are analyzing a tweet by @{account.username} ({account.display_name}), "
        f"{prompts.account_context}."
    )


def public_config():
    """Return the public subset for the /api/config endpoint (no prompts, no secrets)."""
    return {
        'account': {
            'username': account.username,
            'display_name': account.display_name,
            'avatar_filename': account.avatar_filename,
        },
        'archive': {
            'name': archive.name,
            'short_name': archive.short_name,
            'subtitle': archive.subtitle,
            'built_by': archive.built_by,
            'built_by_url': archive.built_by_url,
        },
    }
