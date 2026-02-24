"""
Fast in-process agent — no MCP server, no llama-index.

Calls tool functions directly from server.py and drives the LLM via the
OpenAI chat completions API (through OpenRouter). This mirrors the Rust
chat_agent.rs architecture for lower latency.

Usage:
    source venv/bin/activate
    export OPENROUTER_API_KEY="sk-or-..."
    python agent_fast.py
"""

import asyncio
import json
import os
import re

from openai import AsyncOpenAI

from prompts import SYSTEM_PROMPT
from server import execute_bash, grep_files, read_file

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Support standard OpenAI env vars (e.g., for LiteLLM) or fallback to OpenRouter
API_KEY = (
    os.environ.get("OPENAI_API_KEY") or 
    os.environ.get("OPENROUTER_API_KEY", "")
)
API_BASE = (
    os.environ.get("OPENAI_BASE_URL") or 
    os.environ.get("OPENAI_API_BASE") or 
    "https://openrouter.ai/api/v1"
)
MODEL = os.environ.get("MODEL_NAME", "gpt-5-mini")
MAX_ITERATIONS = 10

# ---------------------------------------------------------------------------
# Tool definitions (JSON schemas sent to the LLM)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_bash",
            "description": (
                "Run a semantic search command using the `search` binary. "
                "File paths are optional — the corpus is appended automatically. "
                "Example: search \"TaskFlow\" --n-lines 10 --top-k 5"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The search command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_files",
            "description": (
                "Search for exact patterns or regular expressions in files. "
                "Returns <chunk> tagged results with context. "
                "If file_paths is omitted, searches the entire corpus."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Exact string or regex to search for.",
                    },
                    "file_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Files to search (default: entire corpus).",
                    },
                    "is_regex": {
                        "type": "boolean",
                        "description": "Treat pattern as regex.",
                        "default": False,
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive match.",
                        "default": True,
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Lines of context around each match.",
                        "default": 5,
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a specific line range from a file. "
                "Returns a <chunk> tagged block. 0-based, end exclusive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to read.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Starting line, 0-based.",
                        "default": 0,
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Ending line, exclusive.",
                        "default": 50,
                    },
                },
                "required": ["path"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Tool dispatcher — calls functions in-process (no MCP / HTTP)
# ---------------------------------------------------------------------------


def call_tool(name: str, arguments_json: str) -> str:
    """Call a tool function directly, return its string result."""
    args = json.loads(arguments_json)

    if name == "execute_bash":
        return execute_bash(args["command"])

    elif name == "grep_files":
        return grep_files(
            pattern=args["pattern"],
            file_paths=args.get("file_paths"),
            is_regex=args.get("is_regex", False),
            case_sensitive=args.get("case_sensitive", True),
            context_lines=args.get("context_lines", 5),
        )

    elif name == "read_file":
        return read_file(
            path=args["path"],
            start_line=args.get("start_line", 0),
            end_line=args.get("end_line", 50),
        )

    else:
        return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Pretty-print helpers (same format as semtools ask CLI)
# ---------------------------------------------------------------------------


def _print_tool_call(name: str, args: dict) -> None:
    display = {"execute_bash": "search", "grep_files": "grep", "read_file": "read"}
    label = display.get(name, name)
    print(f"\n[Tool Call: {label}]")

    if name == "execute_bash":
        cmd = args.get("command", "")
        m = re.search(r'^search\s+("(?:[^"\\]|\\.)*"|\'[^\']*\'|\S+)', cmd)
        query = m.group(1) if m else cmd
        print(f"  query: {query}")
        flags = {}
        for flag, key in [("--n-lines", "n_lines"), ("--top-k", "top_k"),
                          ("--max-distance", "max_distance")]:
            fm = re.search(rf"{re.escape(flag)}\s+(\S+)", cmd)
            if fm:
                flags[key] = fm.group(1)
        if "--ignore-case" in cmd or "-i " in cmd:
            flags["ignore_case"] = "true"
        if flags:
            print("  config:")
            for k, v in flags.items():
                print(f"    {k}: {v}")

    elif name == "grep_files":
        print(f'  pattern: "{args.get("pattern", "")}"')
        print(f'  is_regex: {str(args.get("is_regex", False)).lower()}')
        print(f'  case_sensitive: {str(args.get("case_sensitive", True)).lower()}')
        print(f'  context_lines: {args.get("context_lines", 5)}')
        fp = args.get("file_paths")
        if fp:
            print(f"  file_paths: {json.dumps(fp)}")

    elif name == "read_file":
        print(f'  path: {args.get("path", "")}')
        print(f'  start_line: {args.get("start_line", 0)}')
        print(f'  end_line: {args.get("end_line", 50)}')


def _print_tool_summary(name: str, result: str) -> None:
    chunks = re.findall(r"<chunk[^>]*>(.*?)</chunk>", result, re.DOTALL)
    if chunks:
        n_lines = sum(len(c.strip().splitlines()) for c in chunks)
        print(f"  → Returned {len(chunks)} chunk(s) with {n_lines} total lines")
    elif "No matches found" in result:
        print("  → No matches found")
    else:
        n = len([l for l in result.splitlines() if l.strip()])
        print(f"  → Returned {n} lines")


# ---------------------------------------------------------------------------
# System prompt (reuses prompts.py + tool usage note)
# ---------------------------------------------------------------------------

TOOL_USAGE_NOTE = """

## Available Tools

The corpus is pre-configured. You do NOT need to specify file paths.

### `execute_bash` — semantic search via the `search` binary
File paths are optional — the corpus is appended automatically.
    execute_bash(command='search "query" --n-lines 10 --top-k 5')

### `grep_files` — exact pattern / regex matching
Leave file_paths empty to search the whole corpus, or pass a subset after search.
    grep_files(pattern="PostgreSQL", context_lines=5)
    grep_files(pattern="PostgreSQL", file_paths=["corpus/test_project.txt"])

### `read_file` — read a line range from a file (0-based)
    read_file(path="corpus/test_project.txt", start_line=5, end_line=30)
"""

FULL_SYSTEM_PROMPT = SYSTEM_PROMPT + TOOL_USAGE_NOTE


# ---------------------------------------------------------------------------
# Agent loop — mirrors chat_agent.rs
# ---------------------------------------------------------------------------


async def agent_loop(query: str) -> str:
    client = AsyncOpenAI(
        api_key=API_KEY,
        base_url=API_BASE,
    )

    messages = [
        {"role": "system", "content": FULL_SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    for _ in range(MAX_ITERATIONS):
        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=8192,
        )

        choice = response.choices[0]

        # If the model wants to call tools
        if choice.finish_reason == "tool_calls" or (
            choice.message.tool_calls and len(choice.message.tool_calls) > 0
        ):
            # Add the assistant message (with tool_calls) to history
            messages.append(choice.message)

            # Execute ALL tool calls from this turn in parallel
            async def _run_tool_async(tc):
                args = json.loads(tc.function.arguments)
                _print_tool_call(tc.function.name, args)

                # Run synchronous tool functions in a background thread
                result = await asyncio.to_thread(
                    call_tool, tc.function.name, tc.function.arguments
                )
                
                _print_tool_summary(tc.function.name, result)
                return {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }

            # Fire off all tools and wait for all to finish
            coroutines = [_run_tool_async(tc) for tc in choice.message.tool_calls]
            tool_messages = await asyncio.gather(*coroutines)
            
            messages.extend(tool_messages)
        else:
            # Final response — no more tool calls
            return choice.message.content or "<No response>"

    return f"Max iterations ({MAX_ITERATIONS}) reached without final response."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    query = "What are the languages used for TaskFlow?"
    # query = "Find papers discussing 'attention mechanisms'"
    answer = await agent_loop(query)
    print(f"\n{answer}")


if __name__ == "__main__":
    asyncio.run(main())
