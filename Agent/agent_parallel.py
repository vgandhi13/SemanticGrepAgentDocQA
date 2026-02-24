"""
Parallel sub-agent architecture — context-isolated research workers.

The orchestrator dispatches search/grep tasks to sub-agents that run in
parallel with fresh contexts. Sub-agents summarize findings into compact
JSON. The orchestrator uses read_file for deep dives and synthesizes the
final answer.

Usage:
    bash runor.sh   # OpenRouter
    bash runlm.sh   # LiteLLM
"""

import asyncio
import json
import os
import re

from openai import AsyncOpenAI

from prompts import ORCHESTRATOR_PROMPT, SUBAGENT_PROMPT
from server import execute_bash, grep_files, read_file

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY = (
    os.environ.get("OPENAI_API_KEY") or
    os.environ.get("OPENROUTER_API_KEY", "")
)
API_BASE = (
    os.environ.get("OPENAI_BASE_URL") or
    os.environ.get("OPENAI_API_BASE") or
    "https://openrouter.ai/api/v1"
)

# Orchestrator uses the main model; sub-agents can use a cheaper one
MODEL = os.environ.get("MODEL_NAME", "gpt-5-mini")
SUBAGENT_MODEL = os.environ.get("SUBAGENT_MODEL_NAME", MODEL)

NUM_SUBAGENTS = 4          # max parallel sub-agents per dispatch
MAX_ITERATIONS = 10        # orchestrator loop cap
MAX_TOOL_RESULT_CHARS = 50_000  # truncate raw tool output for sub-agents
TOP_K = 10                 # default top-k for search
N_LINES = 5                # default context lines for search


# ---------------------------------------------------------------------------
# Shared AsyncOpenAI client (created lazily)
# ---------------------------------------------------------------------------

_client: AsyncOpenAI | None = None

def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=API_KEY, base_url=API_BASE)
    return _client


# ---------------------------------------------------------------------------
# Sub-agent: single-shot research worker
# ---------------------------------------------------------------------------

def _run_tool(task: dict) -> str:
    """Execute a search or grep task and return raw output."""
    task_type = task.get("type", "search")
    query = task.get("query", "")
    file_paths = task.get("file_paths")

    if task_type == "search":
        cmd = f'search "{query}" --n-lines {N_LINES} --top-k {TOP_K}'
        return execute_bash(cmd)

    elif task_type == "grep":
        # Enforce: grep MUST have file_paths to avoid scanning entire corpus
        if not file_paths:
            return (
                "ERROR: grep requires file_paths. Use search first to identify "
                "relevant files, then grep those specific files."
            )
        return grep_files(
            pattern=query,
            file_paths=file_paths,
            is_regex=task.get("is_regex", False),
            case_sensitive=task.get("case_sensitive", True),
            context_lines=task.get("context_lines", 3),
        )

    return f"Unknown task type: {task_type}"


async def sub_agent_worker(
    agent_id: int,
    task: dict,
    research_question: str,
) -> dict:
    """
    Single-shot sub-agent:
      1. Run the search/grep tool (synchronous, in a thread)
      2. Make ONE LLM call to summarize findings into JSON
      3. Return parsed findings
    """
    task_type = task.get("type", "search")
    query = task.get("query", "")

    # Step 1: run the tool
    _print_subagent_tool(agent_id, task)
    raw_output = await asyncio.to_thread(_run_tool, task)
    _print_subagent_tool_result(agent_id, task_type, raw_output)

    # Truncate if needed
    if len(raw_output) > MAX_TOOL_RESULT_CHARS:
        raw_output = raw_output[:MAX_TOOL_RESULT_CHARS] + "\n... [TRUNCATED]"

    # If nothing found, short-circuit
    if "No matches found" in raw_output or not raw_output.strip():
        return {"agent_id": agent_id, "task": task, "findings": []}

    # Step 2: one LLM call to summarize
    client = _get_client()
    user_msg = (
        f"Research question: {research_question}\n\n"
        f"Task: {task_type} for \"{query}\"\n\n"
        f"Raw results:\n{raw_output}"
    )

    try:
        response = await client.chat.completions.create(
            model=SUBAGENT_MODEL,
            messages=[
                {"role": "system", "content": SUBAGENT_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=4096,
            temperature=1,
        )

        content = response.choices[0].message.content or "[]"

        # Strip markdown fences if the model wraps them
        content = re.sub(r"^```(?:json)?\s*", "", content.strip())
        content = re.sub(r"\s*```$", "", content.strip())

        findings = json.loads(content)
        if not isinstance(findings, list):
            findings = []

    except json.JSONDecodeError as e:
        # Try to salvage partial JSON (truncated output)
        try:
            # Find all complete JSON objects in the partial output
            partial = re.findall(
                r'\{\s*"summary"\s*:.*?"end_line"\s*:\s*\d+\s*\}',
                content, re.DOTALL
            )
            if partial:
                salvaged = "[" + ",".join(partial) + "]"
                findings = json.loads(salvaged)
                print(f"  [Sub-Agent {agent_id}] ⚠ JSON truncated, salvaged {len(findings)} finding(s)")
            else:
                print(f"  [Sub-Agent {agent_id}] ⚠ Failed to parse findings: {e}")
                findings = []
        except Exception:
            print(f"  [Sub-Agent {agent_id}] ⚠ Failed to parse findings: {e}")
            findings = []
    except Exception as e:
        print(f"  [Sub-Agent {agent_id}] ⚠ Sub-agent error: {e}")
        findings = []

    _print_subagent_summary(agent_id, findings)
    return {"agent_id": agent_id, "task": task, "findings": findings}


# ---------------------------------------------------------------------------
# dispatch_research: fan-out to sub-agents
# ---------------------------------------------------------------------------

async def dispatch_research(
    tasks: list[dict],
    research_question: str,
) -> str:
    """
    Run up to NUM_SUBAGENTS tasks in parallel. Each sub-agent runs its
    tool + one LLM call. Returns a formatted summary for the orchestrator.
    """
    # Cap at NUM_SUBAGENTS
    tasks = tasks[:NUM_SUBAGENTS]

    print(f"\n{'='*60}")
    print(f"  Dispatching {len(tasks)} sub-agent(s)")
    print(f"{'='*60}")

    coroutines = [
        sub_agent_worker(i + 1, task, research_question)
        for i, task in enumerate(tasks)
    ]
    results = await asyncio.gather(*coroutines)

    # Format findings for the orchestrator
    output_parts = []
    for result in results:
        aid = result["agent_id"]
        task = result["task"]
        findings = result["findings"]

        header = f"[Sub-Agent {aid}: {task['type']} \"{task['query']}\"]"
        if not findings:
            output_parts.append(f"{header}\n  No relevant findings.")
        else:
            lines = [header]
            for f in findings:
                lines.append(
                    f"  - {f['summary']}\n"
                    f"    → {f['file_path']}:{f['start_line']}-{f['end_line']}"
                )
            output_parts.append("\n".join(lines))

    return "\n\n".join(output_parts)


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _print_subagent_tool(agent_id: int, task: dict) -> None:
    task_type = task.get("type", "search")
    query = task.get("query", "")
    print(f"\n  [Sub-Agent {agent_id}: {task_type}]")
    print(f"    query: \"{query}\"")
    fp = task.get("file_paths")
    if fp:
        print(f"    file_paths: {json.dumps(fp)}")


def _print_subagent_tool_result(agent_id: int, task_type: str, result: str) -> None:
    chunks = re.findall(r"<chunk[^>]*>(.*?)</chunk>", result, re.DOTALL)
    if chunks:
        n_lines = sum(len(c.strip().splitlines()) for c in chunks)
        print(f"  [Sub-Agent {agent_id}] → {len(chunks)} chunk(s), {n_lines} lines")
    elif "No matches found" in result:
        print(f"  [Sub-Agent {agent_id}] → No matches found")
    else:
        n = len([l for l in result.splitlines() if l.strip()])
        print(f"  [Sub-Agent {agent_id}] → Raw output: {n} lines")


def _print_subagent_summary(agent_id: int, findings: list) -> None:
    n = len(findings)
    if n == 0:
        print(f"  [Sub-Agent {agent_id}] → Summarized: 0 findings")
    else:
        print(f"  [Sub-Agent {agent_id}] → Summarized: {n} finding(s)")


def _print_orchestrator_tool(name: str, args: dict) -> None:
    if name == "read_file":
        print(f"\n[Orchestrator: read]")
        print(f"  path: {args.get('path', '')}")
        print(f"  start_line: {args.get('start_line', 0)}")
        print(f"  end_line: {args.get('end_line', 50)}")
    elif name == "dispatch_research":
        tasks = args.get("tasks", [])
        print(f"\n[Orchestrator: dispatch_research → {len(tasks)} task(s)]")
        for i, t in enumerate(tasks):
            print(f"  Task {i+1}: {t.get('type', '?')} \"{t.get('query', '')}\"")
            fp = t.get("file_paths")
            if fp:
                print(f"          file_paths: {json.dumps(fp)}")


def _print_orchestrator_result(name: str, result: str) -> None:
    if name == "read_file":
        chunks = re.findall(r"<chunk[^>]*>(.*?)</chunk>", result, re.DOTALL)
        if chunks:
            n = sum(len(c.strip().splitlines()) for c in chunks)
            print(f"  → {len(chunks)} chunk(s), {n} lines")
    else:
        # dispatch_research — already printed by sub-agents
        pass


# ---------------------------------------------------------------------------
# Orchestrator tool schemas
# ---------------------------------------------------------------------------

ORCHESTRATOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "dispatch_research",
            "description": (
                "Dispatch 1-4 research tasks to parallel sub-agents. "
                "Each sub-agent runs one search or grep query independently "
                "and returns a compact summary of findings with file locations. "
                "Use diverse queries to maximize coverage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["search", "grep"],
                                    "description": "search = semantic, grep = exact pattern",
                                },
                                "query": {
                                    "type": "string",
                                    "description": "The search/grep query.",
                                },
                                "file_paths": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "For grep: restrict to these files. Required after first dispatch.",
                                },
                            },
                            "required": ["type", "query"],
                        },
                        "maxItems": 4,
                        "description": "1-4 research tasks to run in parallel.",
                    }
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read specific lines from a file to get full context. "
                "Use after reviewing sub-agent summaries to deep-dive. "
                "0-based line numbers, end is exclusive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                    "start_line": {"type": "integer", "description": "Start line, 0-based.", "default": 0},
                    "end_line": {"type": "integer", "description": "End line, exclusive.", "default": 50},
                },
                "required": ["path"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Orchestrator tool dispatcher
# ---------------------------------------------------------------------------

async def call_orchestrator_tool(name: str, arguments_json: str, query: str) -> str:
    """Dispatch an orchestrator tool call."""
    args = json.loads(arguments_json)

    if name == "dispatch_research":
        tasks = args.get("tasks", [])
        return await dispatch_research(tasks, research_question=query)

    elif name == "read_file":
        return await asyncio.to_thread(
            read_file,
            path=args["path"],
            start_line=args.get("start_line", 0),
            end_line=args.get("end_line", 50),
        )

    return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Orchestrator agent loop
# ---------------------------------------------------------------------------

async def orchestrator_loop(query: str) -> str:
    client = _get_client()

    messages = [
        {"role": "system", "content": ORCHESTRATOR_PROMPT},
        {"role": "user", "content": query},
    ]

    for iteration in range(MAX_ITERATIONS):
        turns_left = MAX_ITERATIONS - iteration
        is_last_turn = (turns_left == 1)

        print(f"\n{'='*60}")
        print(f"  Turn {iteration + 1}/{MAX_ITERATIONS}  ({turns_left} remaining)")
        print(f"{'='*60}")

        # Inject turn budget into conversation so orchestrator knows
        turn_msg = (
            f"[SYSTEM: Turn {iteration + 1}/{MAX_ITERATIONS} — "
            f"{turns_left} turn(s) remaining. "
            f"Maximize sub-agents per dispatch.]"
        )
        if is_last_turn:
            turn_msg += " THIS IS YOUR FINAL TURN. You MUST produce your answer now based on all evidence gathered so far. Do NOT request any more tools."

        messages_with_budget = messages + [{"role": "system", "content": turn_msg}]

        # On the last turn, don't offer tools — force a text answer
        api_kwargs = dict(
            model=MODEL,
            messages=messages_with_budget,
            max_tokens=8192,
        )
        if not is_last_turn:
            api_kwargs["tools"] = ORCHESTRATOR_TOOLS

        response = await client.chat.completions.create(**api_kwargs)

        choice = response.choices[0]

        if choice.finish_reason == "tool_calls" or (
            choice.message.tool_calls and len(choice.message.tool_calls) > 0
        ):
            messages.append(choice.message)

            for tc in choice.message.tool_calls:
                args = json.loads(tc.function.arguments)
                _print_orchestrator_tool(tc.function.name, args)

                result = await call_orchestrator_tool(
                    tc.function.name, tc.function.arguments, query
                )

                _print_orchestrator_result(tc.function.name, result)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
        else:
            return choice.message.content or "<No response>"

    return f"Max iterations ({MAX_ITERATIONS}) reached without final response."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    # ── Configure models & limits here ─────────────────────────
    orchestrator_model = "gpt-5-mini"       # or "gpt-4o", etc.
    subagent_model     = "gpt-5-mini"              # can be cheaper/faster
    
    num_subagents         = 4                      # max parallel sub-agents per dispatch
    max_iterations        = 6                     # orchestrator loop cap
    max_tool_result_chars = 50_000                 # truncate raw tool output for sub-agents
    search_top_k          = 20                     # broader coverage: return more candidate chunks
    search_n_lines        = 8                      # more context per chunk for better sub-agent filtering
    # ───────────────────────────────────────────────────────────

    query = "What are the languages used for TaskFlow?"

    # Override globals so the rest of the code picks them up
    global MODEL, SUBAGENT_MODEL, NUM_SUBAGENTS, MAX_ITERATIONS, MAX_TOOL_RESULT_CHARS, TOP_K, N_LINES
    MODEL = orchestrator_model
    SUBAGENT_MODEL = subagent_model
    NUM_SUBAGENTS = num_subagents
    MAX_ITERATIONS = max_iterations
    MAX_TOOL_RESULT_CHARS = max_tool_result_chars
    TOP_K = search_top_k
    N_LINES = search_n_lines

    print(f"Orchestrator model: {MODEL}")
    print(f"Sub-agent model:    {SUBAGENT_MODEL}")
    print(f"Max Sub-agents:     {NUM_SUBAGENTS}")
    print(f"Max Iterations:     {MAX_ITERATIONS}")
    print(f"Max Tool Chars:     {MAX_TOOL_RESULT_CHARS}")
    print(f"Search Top-K:       {TOP_K}")
    print(f"Search N-Lines:     {N_LINES}")

    answer = await orchestrator_loop(query)
    print(f"\n{answer}")


if __name__ == "__main__":
    asyncio.run(main())
