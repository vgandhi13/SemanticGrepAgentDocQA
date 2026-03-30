"""Text-based ReAct agent for OurAgent.

Uses XML tags in the model's text output for tool calls instead of
OpenAI native function calling. Works with prompts/text_react.txt.

Tool mapping (prompt name -> implementation):
  lookup(keywords, top_k)    -> keyword_search
  locate(query, top_k)       -> semantic_search
  read(sentence_id, window)  -> context_expansion
"""

import ast
import re
from typing import Any, Dict, List, Tuple

import tiktoken

from arag.core.context import AgentContext
from arag.core.llm import LLMClient
from arag.tools.registry import ToolRegistry


class TextReActAgent:
    """Agent that parses tool calls from XML tags in the model's text output.

    Each turn:
      1. Call LLM (no tools in the API payload).
      2. Parse <lookup>/<locate>/<read> tags from the response.
      3. Execute the mapped tools and wrap results in <information> tags.
      4. Append results as a user message and continue.
      5. Stop when the model outputs an <answer> tag or no tool calls remain.
    """

    TOOL_MAP = {
        "lookup": "keyword_search",
        "locate": "semantic_search",
        "read": "context_expansion",
    }

    _TAG_RE = re.compile(r"<(lookup|locate|read)>(.*?)</\1>", re.DOTALL)
    _ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    _INFO_RE = re.compile(r"<information>.*?</information>", re.DOTALL)

    def __init__(
        self,
        llm_client: LLMClient,
        tools: ToolRegistry,
        system_prompt: str = None,
        max_loops: int = 10,
        max_token_budget: int = 128000,
        verbose: bool = False,
    ):
        self.llm = llm_client
        self.tools = tools
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.max_loops = max_loops
        self.max_token_budget = max_token_budget
        self.verbose = verbose
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    def _count_tokens(self, messages: List[Dict[str, Any]]) -> int:
        total = len(self.tokenizer.encode(self.system_prompt))
        for msg in messages:
            content = msg.get("content", "")
            if content:
                total += len(self.tokenizer.encode(str(content)))
        return total

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _parse_tool_calls(self, text: str) -> List[Tuple[str, Dict[str, Any]]]:
        """Return list of (tag, kwargs) for every tool call found in text."""
        calls = []
        for match in self._TAG_RE.finditer(text):
            tag = match.group(1)
            body = match.group(2).strip()
            try:
                kwargs = self._parse_call_args(body)
                calls.append((tag, kwargs))
            except Exception as exc:
                if self.verbose:
                    print(f"  [parse error for <{tag}>: {exc}]")
        return calls

    # Positional arg names for each tool (used when the model omits keyword names)
    _POSITIONAL_ARGS = {
        "lookup": ["keywords", "top_k"],
        "locate": ["query", "top_k"],
        "read": ["sentence_id", "window"],
    }

    def _parse_call_args(self, call_text: str) -> Dict[str, Any]:
        """Parse arguments from a Python-like call string.

        Handles both keyword and positional forms:
          lookup(keywords=["a", "b"], top_k=3)
          lookup(["a", "b"], 3)
        """
        tree = ast.parse(call_text.strip(), mode="eval")
        call = tree.body
        if not isinstance(call, ast.Call):
            raise ValueError(f"Not a function call: {call_text!r}")

        kwargs: Dict[str, Any] = {}

        # Map positional args to keyword names
        func_name = getattr(call.func, "id", None) or ""
        pos_names = self._POSITIONAL_ARGS.get(func_name, [])
        for i, arg in enumerate(call.args):
            name = pos_names[i] if i < len(pos_names) else f"arg{i}"
            kwargs[name] = ast.literal_eval(arg)

        # Keyword args (override positional if duplicated)
        for kw in call.keywords:
            kwargs[kw.arg] = ast.literal_eval(kw.value)

        return kwargs

    # ------------------------------------------------------------------
    # Argument adaptation
    # ------------------------------------------------------------------

    def _adapt_args(self, tag: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Map prompt-facing argument names to tool implementation names."""
        if tag != "read":
            # lookup -> keyword_search: keywords, top_k  (identical)
            # locate -> semantic_search: query, top_k    (identical)
            return kwargs

        # read -> context_expansion
        # sentence_id ("s101" or integer) -> sentence_idx (int)
        # window                          -> expand_by
        adapted: Dict[str, Any] = {}

        sid = kwargs.get("sentence_id", kwargs.get("sentence_idx", 0))
        if isinstance(sid, str):
            sid = int(sid.lstrip("sS"))
        adapted["sentence_idx"] = int(sid)

        if "window" in kwargs:
            adapted["expand_by"] = int(kwargs["window"])

        return adapted

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _execute_call(
        self,
        tag: str,
        kwargs: Dict[str, Any],
        context: AgentContext,
    ) -> Tuple[str, Dict[str, Any]]:
        tool_name = self.TOOL_MAP[tag]
        adapted = self._adapt_args(tag, kwargs)

        if self.verbose:
            print(f"  Tool: {tool_name}({adapted})")

        try:
            result, log = self.tools.execute(tool_name, context, **adapted)
        except Exception as exc:
            result = f"Error executing {tool_name}: {exc}"
            log = {"retrieved_tokens": 0}

        if self.verbose:
            preview = result[:300] + "..." if len(result) > 300 else result
            print(f"  Result: {preview}\n")

        return result, log

    # ------------------------------------------------------------------
    # Forced answer (limit reached)
    # ------------------------------------------------------------------

    def _force_final_answer(
        self,
        messages: List[Dict[str, Any]],
        context: AgentContext,
        total_cost: float,
        reason: str,
    ) -> Tuple[str, float]:
        force_prompt = (
            "You have reached the limit. "
            "Based on what you have gathered so far, provide your final answer "
            "inside <answer> and </answer> tags now. Do NOT call any more tools."
        )
        messages.append({"role": "user", "content": force_prompt})

        try:
            response = self.llm.chat(messages=messages, tools=None)
            total_cost += response["cost"]
            text = response["message"].get("content", "") or ""
            m = self._ANSWER_RE.search(text)
            answer = m.group(1).strip() if m else text.strip()
        except Exception as exc:
            answer = f"Error: {reason} and failed to generate final answer: {exc}"

        return answer, total_cost

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, query: str) -> Dict[str, Any]:
        context = AgentContext()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": query},
        ]
        trajectory: List[Dict[str, Any]] = []
        total_cost = 0.0
        loop_count = 0

        if self.verbose:
            print(f"\n{'=' * 60}")
            print(f"Question: {query}")
            print(f"{'=' * 60}\n")

        for loop_idx in range(self.max_loops):
            loop_count = loop_idx + 1

            current_tokens = self._count_tokens(messages)
            if current_tokens > self.max_token_budget:
                if self.verbose:
                    print(f"Token budget exceeded ({current_tokens}), forcing answer...")
                final_answer, total_cost = self._force_final_answer(
                    messages, context, total_cost, "Token budget exceeded"
                )
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    "token_budget_exceeded": True,
                    **context.get_summary(),
                }

            if self.verbose:
                print(f"Loop {loop_count}/{self.max_loops} (tokens: {current_tokens})")

            try:
                # No tools in payload — model outputs calls as plain text
                response = self.llm.chat(messages=messages, tools=None)
            except Exception as exc:
                if self.verbose:
                    print(f"LLM error: {exc}")
                break

            total_cost += response["cost"]
            text = response["message"].get("content", "") or ""

            # ----------------------------------------------------------
            # Guard 1: Hallucinated <information> blocks
            # If the model generated its own <information> tags, it is
            # simulating tool results instead of calling real tools.
            # Strip the fake blocks, replace the message, and re-prompt.
            # ----------------------------------------------------------
            if self._INFO_RE.search(text):
                if self.verbose:
                    print(f"  [hallucinated <information> detected — stripping and re-prompting]")
                text = self._INFO_RE.sub("", text).strip()
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": (
                        "<information> blocks are provided ONLY by the system after "
                        "a real tool call. Do not generate them yourself. "
                        "Make a real tool call now using <lookup>, <locate>, or <read>."
                    ),
                })
                continue

            messages.append({"role": "assistant", "content": text})

            if self.verbose and text:
                print(f"Assistant:\n{text[:500]}\n")

            # Check for final answer first
            answer_match = self._ANSWER_RE.search(text)
            if answer_match:
                # ----------------------------------------------------------
                # Guard 2: Answer without any retrieval
                # If the model answers before retrieving anything, force it
                # to search first (unless it's the last loop).
                # ----------------------------------------------------------
                if context.total_retrieved_tokens == 0 and loop_count < self.max_loops:
                    if self.verbose:
                        print(f"  [answer given with no retrieval — forcing tool call]")
                    messages.append({
                        "role": "user",
                        "content": (
                            "You must base your answer on retrieved text. "
                            "You have not searched the corpus yet. "
                            "Please call a tool first before answering."
                        ),
                    })
                    continue

                final_answer = answer_match.group(1).strip()
                return {
                    "answer": final_answer,
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    **context.get_summary(),
                }

            # Parse and execute tool calls
            tool_calls = self._parse_tool_calls(text)
            if not tool_calls:
                # ----------------------------------------------------------
                # Guard 3: No tool calls and no <answer> on early loops
                # Re-prompt rather than accepting raw text as the answer.
                # ----------------------------------------------------------
                if loop_count < self.max_loops and context.total_retrieved_tokens == 0:
                    if self.verbose:
                        print(f"  [no tool call and no answer — re-prompting]")
                    messages.append({
                        "role": "user",
                        "content": (
                            "You have not called any tools and have not provided an "
                            "<answer>. Either call a tool to retrieve information, "
                            "or provide your final answer in <answer> tags."
                        ),
                    })
                    continue

                # Some retrieval done but no new tool call — accept as answer
                return {
                    "answer": text.strip(),
                    "trajectory": trajectory,
                    "total_cost": total_cost,
                    "loops": loop_count,
                    **context.get_summary(),
                }

            info_parts: List[str] = []
            for tag, kwargs in tool_calls:
                result, log = self._execute_call(tag, kwargs, context)
                info_parts.append(result)
                trajectory.append({
                    "loop": loop_count,
                    "tool_name": self.TOOL_MAP[tag],
                    "arguments": kwargs,
                    "tool_result": result,
                    **log,
                })

            # Return results to model as <information> block
            info_text = "\n\n---\n\n".join(info_parts)
            messages.append({
                "role": "user",
                "content": f"<information>\n{info_text}\n</information>",
            })

        # Max loops reached
        if self.verbose:
            print(f"Max loops reached ({self.max_loops}), forcing answer...")

        final_answer, total_cost = self._force_final_answer(
            messages, context, total_cost, "Maximum loops exceeded"
        )
        return {
            "answer": final_answer,
            "trajectory": trajectory,
            "total_cost": total_cost,
            "loops": loop_count,
            "max_loops_exceeded": True,
            **context.get_summary(),
        }
