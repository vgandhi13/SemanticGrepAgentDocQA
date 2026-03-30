#!/usr/bin/env python3
"""
Batch Runner for StaticChunking using text-based ReAct prompting.

Uses A-RAG's chunk-based tools (keyword_search, semantic_search, read_chunk)
with text-based XML tag tool calling instead of native function calling.

Usage (from project root):
    python OurAgent/StaticChunking/batch_runner_text.py \
        --config configs/musique.yaml \
        --questions data/musique/questions.json \
        --output results/musique_static_text_react \
        --limit 40 \
        --workers 5 \
        --overwrite
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from arag import Config
from arag.tools.registry import ToolRegistry
from arag.tools.keyword_search import KeywordSearchTool
from arag.tools.semantic_search import SemanticSearchTool
from arag.tools.read_chunk import ReadChunkTool
from OurAgent.StaticChunking.agent_text import TextReActAgent
from batch_runner import BatchRunner


class StaticChunkingTextReActRunner(BatchRunner):
    """BatchRunner using A-RAG chunk tools with text-based ReAct prompting."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        prompt_file = Path(__file__).parent / "prompts" / "text_react.txt"
        if prompt_file.exists():
            self._system_prompt = prompt_file.read_text()

    def _init_shared_tools(self) -> ToolRegistry:
        data_config = self.config.get("data", {})
        chunks_file = data_config.get("chunks_file", "data/chunks.json")
        index_dir = data_config.get("index_dir", "data/index")

        tools = ToolRegistry()
        tools.register(KeywordSearchTool(chunks_file=chunks_file))
        tools.register(ReadChunkTool(chunks_file=chunks_file))

        # Add semantic search if index exists
        index_file = Path(index_dir) / "sentence_index.pkl"
        if index_file.exists():
            embedding_config = self.config.get("embedding", {})
            model_name = embedding_config.get(
                "model", "sentence-transformers/all-MiniLM-L6-v2"
            )
            device = embedding_config.get("device")

            print(f"Loading embedding model: {model_name}")
            tools.register(SemanticSearchTool(
                chunks_file=chunks_file,
                index_dir=index_dir,
                model_name=model_name,
                device=device,
            ))
            print("Embedding model loaded successfully!")
        else:
            print(f"Warning: Index not found at {index_file}, semantic search disabled")

        return tools

    def _create_agent(self) -> TextReActAgent:
        import os
        from arag.core.llm import LLMClient

        llm_config = self.config.get("llm", {})
        client = LLMClient(
            model=llm_config.get("model") or os.getenv("ARAG_MODEL", "gpt-4o-mini"),
            api_key=llm_config.get("api_key") or os.getenv("ARAG_API_KEY"),
            base_url=llm_config.get("base_url") or os.getenv(
                "ARAG_BASE_URL", "https://api.openai.com/v1"
            ),
            reasoning_effort=llm_config.get("reasoning_effort"),
        )

        agent_config = self.config.get("agent", {})
        return TextReActAgent(
            llm_client=client,
            tools=self._shared_tools,
            system_prompt=self._system_prompt,
            max_loops=agent_config.get("max_loops", 10),
            max_token_budget=agent_config.get("max_token_budget", 128000),
            verbose=self.verbose,
        )


def main():
    parser = argparse.ArgumentParser(description="StaticChunking Text-ReAct Batch Runner")
    parser.add_argument("--config", "-c", required=True, help="Config file path")
    parser.add_argument("--questions", "-q", required=True, help="Questions file path")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--limit", "-l", type=int, default=None, help="Limit number of questions")
    parser.add_argument("--workers", "-w", type=int, default=10, help="Number of workers")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions")

    args = parser.parse_args()
    config = Config.from_yaml(args.config)

    runner = StaticChunkingTextReActRunner(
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
