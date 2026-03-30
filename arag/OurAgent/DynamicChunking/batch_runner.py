#!/usr/bin/env python3
"""
Batch Runner for the sentence-level OurAgent.

Uses three tools on a flat sentence list:
  - keyword_search     : keyword matching with sentence windows
  - semantic_search    : embedding similarity with sentence windows
  - context_expansion  : expand any window for more context

Usage (from project root):
    python OurAgent/batch_runner.py \
        --config configs/musique.yaml \
        --questions data/musique/questions.json \
        --output results/musique_window \
        --limit 40 \
        --workers 5 \
        --overwrite
"""

import sys
import argparse
from pathlib import Path

# Add project root and scripts/ to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from arag import Config
from arag.tools.registry import ToolRegistry
from OurAgent.DynamicChunking.tools.utils import load_sentences
from OurAgent.DynamicChunking.tools.keyword_search_window import KeywordSearchWindowTool
from OurAgent.DynamicChunking.tools.context_expansion import ContextExpansionTool
from batch_runner import BatchRunner


class OurAgentRunner(BatchRunner):
    """BatchRunner using sentence-level keyword search + semantic search + context expansion."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Override the system prompt
        prompt_file = Path(__file__).parent / "prompts" / "window.txt"
        if prompt_file.exists():
            self._system_prompt = prompt_file.read_text()

    def _init_shared_tools(self) -> ToolRegistry:
        data_config = self.config.get('data', {})
        chunks_file = data_config.get('chunks_file', 'data/chunks.json')

        # Derive sentences file path from chunks file
        chunks_path = Path(chunks_file)
        sentences_file = str(chunks_path.parent / "sentences.json")

        # Load shared sentence list
        print(f"Loading sentences from: {sentences_file}")
        sentences = load_sentences(sentences_file)
        print(f"  {len(sentences)} sentences loaded")

        tools = ToolRegistry()

        # Keyword search (always available)
        tools.register(KeywordSearchWindowTool(sentences=sentences))

        # Context expansion (always available)
        tools.register(ContextExpansionTool(sentences=sentences))

        # Semantic search (optional — requires A-RAG's pre-built embedding index)
        index_dir = data_config.get('index_dir', 'data/index')
        index_file = str(Path(index_dir) / "sentence_index.pkl")
        if Path(index_file).exists():
            from OurAgent.DynamicChunking.tools.semantic_search_window import SemanticSearchWindowTool

            embedding_config = self.config.get('embedding', {})
            model_name = embedding_config.get(
                'model', 'sentence-transformers/all-MiniLM-L6-v2'
            )
            device = embedding_config.get('device')

            print(f"Loading embedding model: {model_name}")
            tools.register(SemanticSearchWindowTool(
                sentences=sentences,
                index_file=index_file,
                model_name=model_name,
                device=device,
            ))
            print("  Semantic search enabled!")
        else:
            print(f"  No embedding index at {embeddings_file} — semantic search disabled")

        return tools


def main():
    parser = argparse.ArgumentParser(description="OurAgent Batch Runner")
    parser.add_argument("--config", "-c", required=True, help="Config file path")
    parser.add_argument("--questions", "-q", required=True, help="Questions file path")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of questions")
    parser.add_argument("--workers", "-w", type=int, default=10, help="Number of workers")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions")

    args = parser.parse_args()
    config = Config.from_yaml(args.config)

    runner = OurAgentRunner(
        config=config,
        questions_file=args.questions,
        output_dir=args.output,
        limit=args.limit,
        num_workers=args.workers,
        verbose=args.verbose,
        overwrite=args.overwrite,
    )

    runner.run()


if __name__ == "__main__":
    main()
