"""Semantic search with windowed context — sentence-level.

Uses pre-built sentence embeddings to find semantically similar sentences,
then returns a small window of surrounding sentences for each match.
"""

import os
import pickle
import threading
import numpy as np
from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from arag.tools.base import BaseTool

if TYPE_CHECKING:
    from arag.core.context import AgentContext

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class SemanticSearchWindowTool(BaseTool):
    """Semantic search returning a sentence window around each match.

    Operates on a flat list of sentences with pre-built embeddings.
    Returns the top-k most similar sentences with ±WINDOW context.
    """

    DEFAULT_WINDOW = 2
    _embedding_lock = threading.Lock()

    def __init__(
        self,
        sentences: List[str],
        index_file: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = None,
        window: int = DEFAULT_WINDOW,
    ):
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers required. Install: pip install sentence-transformers"
            )
        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")

        self.sentences = sentences
        self.window = window
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

        # Load embedding model
        self.embedding_model = SentenceTransformer(model_name, device=device)

        # Load pre-built embeddings from A-RAG's sentence_index.pkl
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"Embedding index not found: {index_file}")

        with open(index_file, 'rb') as f:
            index_data = pickle.load(f)

        self.embeddings = index_data['embeddings']

        # Verify alignment: sentences.json must have been extracted from
        # the same sentence_index.pkl so indices match
        if len(self.embeddings) != len(self.sentences):
            raise ValueError(
                f"Embedding count ({len(self.embeddings)}) does not match "
                f"sentence count ({len(self.sentences)}). "
                f"Regenerate sentences.json from the index:\n"
                f"  python OurAgent/scripts/merge_chunks_to_sentences.py "
                f"--index <path/to/sentence_index.pkl> --output <path/to/sentences.json>"
            )

    @property
    def name(self) -> str:
        return "semantic_search"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "semantic_search",
                "description": (
                    "Search for sentences using semantic similarity (embedding-based). "
                    f"Returns a window of {self.window} sentences before and after each match.\n\n"
                    "WHEN TO USE:\n"
                    "- When keyword search returns no results\n"
                    "- When exact wording in documents is unknown\n"
                    "- For conceptual/meaning-based matching\n\n"
                    "RETURNS: For each match:\n"
                    "  - sentence_idx (use with context_expansion to get more context)\n"
                    "  - A window of surrounding sentences\n\n"
                    "If the window does not contain enough information, call "
                    "context_expansion with the sentence_idx."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Natural language query describing what information "
                                "you're looking for"
                            ),
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Max number of results to return (default: 5, max: 20)",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    def _merge_into_regions(
        self, scored: List[Tuple[int, float]]
    ) -> List[Dict[str, Any]]:
        """Merge nearby matching sentences into regions.

        Two matches are merged if their windows overlap.
        Regions are capped to prevent runaway merging.
        """
        if not scored:
            return []

        by_position = sorted(scored, key=lambda x: x[0])
        merge_distance = 2 * self.window
        max_region_span = 3 * self.window

        regions = []
        current_region = {
            "indices": [by_position[0][0]],
            "similarities": [by_position[0][1]],
            "start": by_position[0][0],
        }

        for idx, sim in by_position[1:]:
            close_enough = idx - current_region["indices"][-1] <= merge_distance
            within_cap = idx - current_region["start"] <= max_region_span

            if close_enough and within_cap:
                current_region["indices"].append(idx)
                current_region["similarities"].append(sim)
            else:
                regions.append(current_region)
                current_region = {
                    "indices": [idx],
                    "similarities": [sim],
                    "start": idx,
                }

        regions.append(current_region)

        for region in regions:
            region["best_sim"] = max(region["similarities"])
            best_i = region["similarities"].index(region["best_sim"])
            region["best_idx"] = region["indices"][best_i]

        return regions

    def execute(
        self,
        context: "AgentContext",
        query: str,
        top_k: int = 5,
    ) -> Tuple[str, Dict[str, Any]]:
        top_k = min(top_k, 20)
        n = len(self.sentences)

        # Encode query
        with self._embedding_lock:
            query_embedding = self.embedding_model.encode(
                [query], normalize_embeddings=True
            )[0]

        # Compute similarities and take a generous set of candidates
        similarities = np.dot(self.embeddings, query_embedding)
        num_candidates = top_k * 3
        top_indices = np.argsort(similarities)[-num_candidates:][::-1]

        scored = [(int(idx), float(similarities[idx])) for idx in top_indices]

        # Merge nearby hits into regions, then pick top_k
        regions = self._merge_into_regions(scored)
        regions.sort(key=lambda r: r["best_sim"], reverse=True)
        top_regions = regions[:top_k]

        if not top_regions:
            return (
                f"No results for: {query}",
                {"retrieved_tokens": 0, "matches_found": 0},
            )

        result_parts = []
        all_window_text = []

        for region in top_regions:
            lo = max(0, min(region["indices"]) - self.window)
            hi = min(n, max(region["indices"]) + self.window + 1)

            window_sents = self.sentences[lo:hi]
            match_set = set(region["indices"])

            lines = "\n".join(
                f"  [{lo + i}]{'>' if (lo + i) in match_set else ' '} {s}"
                for i, s in enumerate(window_sents)
            )
            result_parts.append(
                f"sentence_idx: {region['best_idx']}  |  similarity: {region['best_sim']:.3f}\n{lines}"
            )
            all_window_text.extend(window_sents)

        tool_result = "\n\n".join(result_parts)
        retrieved_tokens = len(self.tokenizer.encode("\n".join(all_window_text)))

        context.add_retrieval_log(
            tool_name="semantic_search",
            tokens=retrieved_tokens,
            metadata={
                "query": query,
                "matches_found": len(top_regions),
            },
        )

        return tool_result, {
            "retrieved_tokens": retrieved_tokens,
            "matches_found": len(top_regions),
        }
