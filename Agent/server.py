import glob
import os
import re
import subprocess
from pathlib import Path
from fastmcp import FastMCP

mcp = FastMCP("Semtools MCP Server")

# ---------------------------------------------------------------------------
# Corpus configuration
#
# Set CORPUS_GLOB to point at whichever files you want the agent to search.
# All tools default to this set when no explicit file_paths are supplied.
# ---------------------------------------------------------------------------

CORPUS_GLOB = "/Users/varungandhi/Documents/UMass Semesters/Spring 2026/CS698DS/Project/SemanticGrepAgentDocQA/Corpus/MiniCorpus" + "/*.txt"

def _corpus_files() -> list[str]:
    """Return the sorted list of files matching CORPUS_GLOB."""
    return sorted(glob.glob(CORPUS_GLOB))


# ---------------------------------------------------------------------------
# Command allowlist for execute_bash
# ---------------------------------------------------------------------------

ALLOWED_EXECUTABLES = {
    "semtools",   # combined semtools binary (if installed)
    "search",     # standalone search binary (installed on this machine)
}

SEMTOOLS_BINARIES = {"semtools", "search", "parse"}

_COMMAND_SPLIT_RE = re.compile(r"[|;&]|\band\b|\bor\b|\bthen\b")
_EXECUTABLE_RE = re.compile(r"^\s*(?:[A-Z_]+=\S+\s+)*(\S+)")

# Detect a bare `search "query"` with no file arguments so we can auto-append
# the corpus glob. A file argument is anything that doesn't start with `-`.
_SEARCH_NO_FILES_RE = re.compile(
    r"""^search\s+                   # binary
        (?:[^\s"'-][^\s]*|"[^"]*"|'[^']*')\s*  # query (quoted or unquoted)
        (?:-[^\s]+\s+[^\s]*\s*)*     # optional flags
        $""",
    re.VERBOSE,
)


def _extract_executables(command: str) -> list[str]:
    expanded = re.sub(r"\$\(([^)]*)\)", r"|\1", command)
    expanded = re.sub(r"`([^`]*)`", r"|\1", expanded)
    executables = []
    for part in _COMMAND_SPLIT_RE.split(expanded):
        part = part.strip()
        if not part:
            continue
        m = _EXECUTABLE_RE.match(part)
        if m:
            executables.append(os.path.basename(m.group(1)))
        xargs_m = re.search(r"\bxargs\b(?:\s+-[^\s]+)*\s+(\S+)", part)
        if xargs_m:
            candidate = os.path.basename(xargs_m.group(1))
            if not candidate.startswith("-") and candidate != "{}":
                executables.append(candidate)
    return executables


def _validate_command(command: str) -> str | None:
    exes = _extract_executables(command)
    if not exes:
        return "Could not parse any executable from the command."
    disallowed = [e for e in exes if e not in ALLOWED_EXECUTABLES]
    if disallowed:
        return (
            f"Command blocked: executable(s) not in allowlist: {disallowed}. "
            f"Allowed: {sorted(ALLOWED_EXECUTABLES)}"
        )
    if not SEMTOOLS_BINARIES.intersection(exes):
        return (
            "Command blocked: every command must invoke a semtools binary "
            f"(one of {sorted(SEMTOOLS_BINARIES)}). "
            "Use: search, parse, or semtools."
        )
    return None


def _inject_corpus_if_needed(command: str) -> str:
    """
    If the command is a bare `search "query"` with no file arguments,
    append the corpus glob as a relative path so the shell can expand it.
    Relative paths avoid spaces in parent directory names.
    """
    stripped = command.strip()
    if stripped.startswith("search ") and _SEARCH_NO_FILES_RE.match(stripped):
        # Convert absolute glob to relative so shell expansion works
        # e.g. "/Users/foo bar/project/corpus/*.txt" → "corpus/*.txt"
        if "*" in CORPUS_GLOB:
            dir_part, glob_part = CORPUS_GLOB.rsplit("/", 1)
            rel_dir = os.path.relpath(dir_part)
            rel_glob = f"{rel_dir}/{glob_part}"
        else:
            rel_glob = os.path.relpath(CORPUS_GLOB)
        return f"{stripped} {rel_glob}"
    return command




@mcp.tool
def execute_bash(command: str) -> str:
    """
    Run a semantic search command using the `search` (semtools) binary.
    Only `search` / `semtools` commands are permitted.

    If you omit file paths, the corpus is used automatically.
    Example (files omitted — corpus auto-applied):
        search "TaskFlow programming language dependency" --n-lines 10 --top-k 5
    Example (explicit files):
        search "TaskFlow programming language dependency" corpus/*.txt --n-lines 10
    """
    error = _validate_command(command)
    if error:
        return f"[BLOCKED] {error}"

    command = _inject_corpus_if_needed(command)

    result = subprocess.run(
        command, shell=True, capture_output=True, text=True, timeout=300,
        env=os.environ,
    )
    output = result.stdout
    if result.returncode != 0 and result.stderr:
        output += "\n[stderr]:\n" + result.stderr
    return output


# ---------------------------------------------------------------------------
# Tool 3: grep_files — exact pattern / regex search
# ---------------------------------------------------------------------------

@mcp.tool
def grep_files(
    pattern: str,
    file_paths: list[str] | None = None,
    is_regex: bool = False,
    case_sensitive: bool = True,
    context_lines: int = 5,
) -> str:
    """
    Search for exact patterns or regular expressions in files.
    Returns <chunk file=... start=... end=...> tagged results with context.

    If file_paths is omitted or empty, searches the entire corpus.
    After a `search` call, pass only the files it returned to narrow the scan.

    Args:
        pattern: Exact string or regex to search for.
        file_paths: Files to search (default: entire corpus).
        is_regex: Treat pattern as regex (default: False).
        case_sensitive: Case-sensitive match (default: True).
        context_lines: Lines of context around each match (default: 5).
    """
    resolved = file_paths if file_paths else _corpus_files()
    if not resolved:
        return f"No files found matching corpus glob: {CORPUS_GLOB}"

    flags = 0
    if not case_sensitive:
        flags |= re.IGNORECASE

    try:
        compiled = re.compile(pattern if is_regex else re.escape(pattern), flags)
    except re.error as e:
        return f"Error: Invalid regex pattern: {e}"

    response_parts = []

    for file_path in resolved:
        p = Path(file_path)
        if not p.exists() or not p.is_file():
            continue
        try:
            content = p.read_text(errors="replace")
        except Exception:
            continue

        lines = content.splitlines()
        for i, line in enumerate(lines):
            if compiled.search(line):
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                response_parts.append(
                    f"<chunk file={file_path} start={start} end={end}>\n"
                    + "\n".join(lines[start:end])
                    + "\n</chunk>"
                )

    return "\n".join(response_parts) if response_parts else "No matches found."


# ---------------------------------------------------------------------------
# Tool 4: read_file — read a line range from a file
# ---------------------------------------------------------------------------

@mcp.tool
def read_file(
    path: str,
    start_line: int = 0,
    end_line: int = 50,
) -> str:
    """
    Read a specific range of lines from a file.
    Returns a <chunk file=... start=... end=...> tagged block.
    Line numbers are 0-based; end_line is exclusive.

    Args:
        path: File path to read.
        start_line: Starting line, 0-based (default: 0).
        end_line: Ending line, exclusive (default: 50).
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        return f"Error: File not found or not a file: {path}"
    try:
        lines = p.read_text(errors="replace").splitlines()
    except Exception as e:
        return f"Error reading file: {e}"

    actual_start = max(0, start_line)
    actual_end = min(end_line, len(lines))

    return (
        f"<chunk file={path} start={actual_start} end={actual_end}>\n"
        + "\n".join(lines[actual_start:actual_end])
        + "\n</chunk>"
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
