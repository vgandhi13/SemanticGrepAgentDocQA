#!/usr/bin/env python3
"""
Build sentence-level embedding index for OurAgent's semantic search.

Reads sentences.json (flat sentence list) and encodes each sentence
with a SentenceTransformer model, saving embeddings as a pickle file.

Usage:
    python OurAgent/scripts/build_sentence_index.py \
        --sentences data/musique/sentences.json \
        --output data/musique/sentence_embeddings.pkl \
        --model Qwen/Qwen3-Embedding-0.6B \
        --device cuda:0
"""

import argparse
import json
import pickle
from pathlib import Path

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(
        description="Build sentence-level embedding index for OurAgent"
    )
    parser.add_argument(
        "--sentences", "-s", required=True,
        help="Path to sentences.json (from merge_chunks_to_sentences.py)"
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Output path for embeddings pickle file"
    )
    parser.add_argument(
        "--model", "-m",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model name or path"
    )
    parser.add_argument(
        "--device", "-d", default=None,
        help="Device (cuda:0, cpu, etc.)"
    )
    parser.add_argument(
        "--batch-size", "-b", type=int, default=32,
        help="Batch size for encoding"
    )
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    # Load sentences
    print(f"Loading sentences from: {args.sentences}")
    with open(args.sentences, 'r', encoding='utf-8') as f:
        sentences = json.load(f)
    print(f"  Loaded {len(sentences)} sentences")

    # Load model
    print(f"Loading model: {args.model}")
    model = SentenceTransformer(args.model, device=args.device)
    print(f"  Embedding dimension: {model.get_sentence_embedding_dimension()}")

    # Encode
    print("Encoding sentences...")
    embeddings = model.encode(
        sentences,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    index_data = {
        'embeddings': embeddings,
        'model_name': args.model,
        'num_sentences': len(sentences),
    }

    print(f"Saving to: {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(index_data, f)

    print(f"\nDone!")
    print(f"  Sentences: {len(sentences)}")
    print(f"  Embedding dim: {embeddings.shape[1]}")
    print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
