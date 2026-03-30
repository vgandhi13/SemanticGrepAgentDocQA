"""Keyword search with windowed context — sentence-level.

Searches a flat list of sentences for keyword matches, merges nearby
matches into regions, scores each region, and returns windowed context
for the top-k regions. The agent can call context_expansion to widen
any window.
"""

from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from arag.tools.base import BaseTool

if TYPE_CHECKING:
    from arag.core.context import AgentContext

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


class KeywordSearchWindowTool(BaseTool):
    """Keyword search returning a sentence window around each match.

    Operates on a flat list of sentences (no chunk boundaries).
    Merges nearby matches into regions, then returns top-k regions
    with surrounding context.
    """

    DEFAULT_WINDOW = 2

    def __init__(self, sentences: List[str], window: int = DEFAULT_WINDOW):
        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")
        self.sentences = sentences
        self.window = window
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    @property
    def name(self) -> str:
        return "keyword_search"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "keyword_search",
                "description": (
                    "Search for sentences using keyword matching (case-insensitive). "
                    f"Returns a window of {self.window} sentences before and after each match.\n\n"
                    "Use SHORT, SPECIFIC keywords (1-3 words each). "
                    "Each keyword is matched independently.\n\n"
                    "RETURNS: For each match:\n"
                    "  - sentence_idx (use with context_expansion to get more context)\n"
                    "  - A window of surrounding sentences\n\n"
                    "If the window does not contain enough information, call "
                    "context_expansion with the sentence_idx."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Keywords to search for (e.g. ['Einstein', 'relativity']). "
                                "Use specific entity names and terms, not full questions."
                            ),
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Max number of matching regions to return (default: 5, max: 20)",
                            "default": 5,
                        },
                    },
                    "required": ["keywords"],
                },
            },
        }

    def _merge_into_regions(
        self, scored: List[Tuple[int, int, List[str]]]
    ) -> List[Dict[str, Any]]:
        """Merge nearby matching sentences into regions.

        Two matches are merged if their windows (±self.window) overlap,
        i.e. they are within 2*window sentences of each other.
        Each region tracks its constituent sentence indices, combined
        score, and all matched keywords.

        Regions are capped at max_region_span sentences to prevent
        high-frequency keywords from chaining into enormous regions.
        """
        if not scored:
            return []

        # Sort by sentence index
        by_position = sorted(scored, key=lambda x: x[0])
        merge_distance = 2 * self.window
        max_region_span = 3 * self.window  # max span of a region in sentences

        regions = []
        current_region = {
            "indices": [by_position[0][0]],
            "scores": [by_position[0][1]],
            "keywords": set(by_position[0][2]),
            "start": by_position[0][0],
        }

        for idx, score, matched_kws in by_position[1:]:
            close_enough = idx - current_region["indices"][-1] <= merge_distance
            within_cap = idx - current_region["start"] <= max_region_span

            if close_enough and within_cap:
                current_region["indices"].append(idx)
                current_region["scores"].append(score)
                current_region["keywords"].update(matched_kws)
            else:
                regions.append(current_region)
                current_region = {
                    "indices": [idx],
                    "scores": [score],
                    "keywords": set(matched_kws),
                    "start": idx,
                }

        regions.append(current_region)

        # Compute region-level score and best sentence
        for region in regions:
            region["total_score"] = sum(region["scores"])
            # Best sentence = highest individual score in the region
            best_i = region["scores"].index(max(region["scores"]))
            region["best_idx"] = region["indices"][best_i]
            region["keywords"] = list(region["keywords"])

        return regions

    def execute(
        self,
        context: "AgentContext",
        keywords: List[str],
        top_k: int = 5,
    ) -> Tuple[str, Dict[str, Any]]:
        top_k = min(top_k, 20)
        n = len(self.sentences)

        # Score each matching sentence
        scored = []
        for idx, sent in enumerate(self.sentences):
            sent_lower = sent.lower()
            matched_kws = [kw for kw in keywords if kw.lower() in sent_lower]
            if not matched_kws:
                continue
            score = sum(
                sent_lower.count(kw.lower()) * len(kw) for kw in matched_kws
            )
            scored.append((idx, score, matched_kws))

        # Merge nearby matches into regions, then pick top_k regions
        regions = self._merge_into_regions(scored)
        regions.sort(key=lambda r: r["total_score"], reverse=True)
        top_regions = regions[:top_k]

        if not top_regions:
            return (
                f"No results found for keywords: {keywords}",
                {"retrieved_tokens": 0, "matches_found": 0},
            )

        # Build output for each region
        result_parts = []
        all_window_text = []

        for region in top_regions:
            # Compute the window spanning all sentences in the region
            lo = max(0, min(region["indices"]) - self.window)
            hi = min(n, max(region["indices"]) + self.window + 1)

            window_sents = self.sentences[lo:hi]
            match_set = set(region["indices"])

            lines = "\n".join(
                f"  [{lo + i}]{'>' if (lo + i) in match_set else ' '} {s}"
                for i, s in enumerate(window_sents)
            )

            result_parts.append(
                f"sentence_idx: {region['best_idx']}  |  keywords: {region['keywords']}\n{lines}"
            )
            all_window_text.extend(window_sents)

        tool_result = "\n\n".join(result_parts)
        retrieved_tokens = len(self.tokenizer.encode("\n".join(all_window_text)))

        context.add_retrieval_log(
            tool_name="keyword_search",
            tokens=retrieved_tokens,
            metadata={
                "keywords": keywords,
                "matches_found": len(top_regions),
                "sentence_indices": [r["best_idx"] for r in top_regions],
            },
        )

        return tool_result, {
            "retrieved_tokens": retrieved_tokens,
            "matches_found": len(top_regions),
        }
