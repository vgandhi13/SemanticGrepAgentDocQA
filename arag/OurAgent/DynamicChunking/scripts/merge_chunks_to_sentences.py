#!/usr/bin/env python3
"""
Extract the flat sentence list from A-RAG's existing sentence_index.pkl.

This ensures sentences.json uses the EXACT same sentences (and same order)
as the pre-built embedding index, so semantic_search can reuse the
existing embeddings directly.

Usage:
    python OurAgent/scripts/merge_chunks_to_sentences.py \
        --index data/musique/index/sentence_index.pkl \
        --output data/musique/sentences.json
"""

import argparse
import json
import pickle
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Extract flat sentence list from A-RAG's sentence_index.pkl"
    )
    parser.add_argument(
        "--index", "-i", required=True,
        help="Path to A-RAG's sentence_index.pkl"
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Output path for sentences.json"
    )
    args = parser.parse_args()

    # Load A-RAG's index
    print(f"Loading index from: {args.index}")
    with open(args.index, 'rb') as f:
        index_data = pickle.load(f)

    sentences = index_data['sentences']
    print(f"  {len(sentences)} sentences")
    print(f"  Embedding model: {index_data.get('model_name', 'unknown')}")
    print(f"  Embeddings shape: {index_data['embeddings'].shape}")

    # Write flat sentence list
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sentences, f, ensure_ascii=False, indent=2)

    print(f"\nWrote {len(sentences)} sentences to: {output_path}")

    # Stats
    avg_len = sum(len(s) for s in sentences) / len(sentences)
    print(f"  Average sentence length: {avg_len:.0f} chars")

    print(f"\nFirst 5 sentences:")
    for i, s in enumerate(sentences[:5]):
        print(f"  [{i}] {s[:100]}{'...' if len(s) > 100 else ''}")


if __name__ == "__main__":
    main()
