"""Shared utilities for OurAgent tools.

The core data structure is a flat list of sentences loaded from
sentences.json (produced by OurAgent/scripts/merge_chunks_to_sentences.py).
All tools share the same list and use global sentence indices as identifiers.
"""

import json
from typing import List


def load_sentences(sentences_file: str) -> List[str]:
    """Load the flat sentence list from sentences.json."""
    with open(sentences_file, 'r', encoding='utf-8') as f:
        return json.load(f)
