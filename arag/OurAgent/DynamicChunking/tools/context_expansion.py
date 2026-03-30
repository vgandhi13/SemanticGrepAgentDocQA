"""Context expansion tool — sentence-level.

Given a sentence index (from keyword_search or semantic_search),
returns a wider window of surrounding sentences from the flat
sentence list. No chunk boundaries to worry about.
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


class ContextExpansionTool(BaseTool):
    """Expand the sentence window around a matched position.

    Accepts a sentence_idx (global index in the flat sentence list)
    and returns a wider window of sentences centered on that position.
    """

    DEFAULT_EXPAND_BY = 4

    def __init__(self, sentences: List[str]):
        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")
        self.sentences = sentences
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    @property
    def name(self) -> str:
        return "context_expansion"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "context_expansion",
                "description": (
                    "Expand the context window around a sentence found by "
                    "keyword_search or semantic_search. Use this when the small "
                    "window is not enough — e.g. the answer is nearby but cut off, "
                    "a pronoun needs resolving, or you need more surrounding context.\n\n"
                    "Provide the sentence_idx from a previous search result. "
                    "Increase expand_by for a larger window."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sentence_idx": {
                            "type": "integer",
                            "description": "sentence_idx from a keyword_search or semantic_search result",
                        },
                        "expand_by": {
                            "type": "integer",
                            "description": (
                                f"Number of sentences to retrieve on each side "
                                f"(default: {self.DEFAULT_EXPAND_BY}). Increase for more context."
                            ),
                            "default": self.DEFAULT_EXPAND_BY,
                        },
                    },
                    "required": ["sentence_idx"],
                },
            },
        }

    def execute(
        self,
        context: "AgentContext",
        sentence_idx: int,
        expand_by: int = DEFAULT_EXPAND_BY,
    ) -> Tuple[str, Dict[str, Any]]:
        n = len(self.sentences)

        if sentence_idx < 0 or sentence_idx >= n:
            return (
                f"Error: sentence_idx {sentence_idx} out of range (0–{n - 1}).",
                {"retrieved_tokens": 0},
            )

        lo = max(0, sentence_idx - expand_by)
        hi = min(n, sentence_idx + expand_by + 1)
        window_sents = self.sentences[lo:hi]

        # Mark the center sentence with * for clarity
        lines = "\n".join(
            f"  [{lo + i}]{'*' if (lo + i) == sentence_idx else ' '} {s}"
            for i, s in enumerate(window_sents)
        )

        result = (
            f"Sentences {lo}–{hi - 1} "
            f"({len(self.sentences)} total sentences in corpus)\n"
            f"(* = original matched sentence)\n"
            f"{lines}"
        )

        retrieved_tokens = len(self.tokenizer.encode("\n".join(window_sents)))

        context.add_retrieval_log(
            tool_name="context_expansion",
            tokens=retrieved_tokens,
            metadata={
                "center": sentence_idx,
                "expand_by": expand_by,
                "range": [lo, hi - 1],
            },
        )

        return result, {
            "retrieved_tokens": retrieved_tokens,
            "sentences_returned": hi - lo,
        }
