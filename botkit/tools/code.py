"""Code navigation tools (4): outline, read_symbol, code_map, replace_lines.

Built for BIG files and codebases, where the model cannot (and should not) read everything:
  code_map      one line per file with its main functions/classes          -> "what is where"
  outline       every function/class of ONE file with line numbers         -> "where inside the file"
  read_symbol   the source of ONE function/class                           -> "read only what I need"
  replace_lines change a line range (works on long files, no exact text)   -> "edit only what I need"
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..security import Policy
from ..tool import Tool, clip, tool

SKIP_DIRS = {"node_modules", "__pycache__", "venv", "env", "dist", "build", "target", "site-packages", "vendor", "migrations"}
CODE_EXT = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".java", ".kt", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".cs",
    ".php", ".rb", ".swift", ".md", ".html", ".css", ".scss", ".sh", ".sql", ".lua",
}
MAX_BYTES = 1_000_000


@dataclass
class Sym:
    kind: str
    name: str
    start: int
    end: int
    depth: int = 0
    qual: str = ""


# ---------------------------------------------------------------- finding symbols
def _py_symbols(text: str) -> list[Sym] | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    out: list[Sym] = []

    def walk(node: ast.AST, depth: int, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(child, ast.ClassDef) else ("async def" if isinstance(child, ast.AsyncFunctionDef) else "def")
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                qual = f"{prefix}{child.name}"
                out.append(Sym(kind, child.name, start, child.end_lineno or child.lineno, depth, qual))
                walk(child, depth + 1, qual + ".")
            elif depth == 0 and isinstance(child, (ast.If, ast.Try, ast.With)):
                walk(child, depth, prefix)

    walk(tree, 0, "")
    return out


_GENERIC = [
    ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+|public\s+|final\s+|static\s+|sealed\s+|data\s+)*(?:class|interface|enum|trait|struct|object)\s+(\w+)")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+(\w+)")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|\w+\s*=>)")),
    ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)")),
    ("function", re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?(\w+)")),
    ("function", re.compile(r"^\s*(?:public|private|protected|internal|static|final|abstract|override|async|virtual|\s)*function\s+(\w+)")),
    ("function", re.compile(r"^\s*(?:fun|def)\s+(?:\w+\.)?(\w+)")),
    ("method", re.compile(r"^\s+(?:(?:public|private|protected|internal|static|final|abstract|override|async|virtual)\s+)+[\w<>\[\],.?\s]+?\s+(\w+)\s*\([^;]*$")),
    ("function", re.compile(r"^(?:[A-Za-z_][\w<>\[\]*&:\s]*?\s+)\**(\w+)\s*\([^;]*\)\s*(?:const\s*)?\{?\s*$")),
    ("function", re.compile(r"^\s*(?:function\s+)?(\w+)\s*\(\)\s*\{")),  # shell
]
_NOT_NAMES = {"if", "for", "while", "switch", "catch", "return", "else", "elif", "with", "do", "try", "new", "sizeof"}


def _block_end(lines: list[str], i: int, limit: int) -> int:
    """Line number (1-based) where the block that starts on line index i ends: brace matching, bounded."""
    depth, seen = 0, False
    for j in range(i, min(len(lines), limit)):
        line = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "", lines[j])
        depth += line.count("{") - line.count("}")
        if "{" in line:
            seen = True
        if seen and depth <= 0:
            return j + 1
        if not seen and j > i + 6:
            break
    return i + 1


def _md_symbols(lines: list[str]) -> list[Sym]:
    heads = [(i + 1, len(m.group(1)), m.group(2).strip()) for i, l in enumerate(lines) if (m := re.match(r"^(#{1,6})\s+(.*)", l))]
    out = []
    for k, (ln, level, title) in enumerate(heads):
        end = len(lines)
        for ln2, level2, _ in heads[k + 1:]:
            if level2 <= level:
                end = ln2 - 1
                break
        out.append(Sym("heading", title, ln, end, level - 1, title))
    return out


def symbols(text: str, suffix: str) -> list[Sym]:
    """All functions/classes (or headings) of a file. Python is exact (ast); other languages are best effort."""
    suffix = suffix.lower()
    if suffix == ".py":
        found = _py_symbols(text)
        if found is not None:
            return found
    lines = text.splitlines()
    if suffix == ".md":
        return _md_symbols(lines)
    out: list[Sym] = []
    for i, line in enumerate(lines):
        if len(line) > 300 or not line.strip():
            continue
        if suffix != ".py" and line.lstrip().startswith(("//", "#", "*", "/*", "<!--")) and suffix not in (".sh",):
            continue
        for kind, rx in _GENERIC:
            m = rx.match(line)
            if m and m.group(1) not in _NOT_NAMES:
                if suffix == ".py":
                    end = _py_end(lines, i)
                    indent = len(line) - len(line.lstrip())
                    depth = indent // 4
                else:
                    end = _block_end(lines, i, len(lines))
                    indent = len(line) - len(line.lstrip())
                    depth = 1 if indent and kind in ("function", "method") and any(s.depth == 0 and s.kind == "class" and s.start <= i + 1 <= s.end for s in out) else 0
                out.append(Sym(kind, m.group(1), i + 1, end, depth, m.group(1)))
                break
    if suffix != ".py":  # qualified names: Class.method
        for s in out:
            if s.depth:
                owner = next((c for c in reversed(out) if c.depth == 0 and c.start <= s.start <= c.end and c is not s), None)
                if owner:
                    s.qual = f"{owner.name}.{s.name}"
    return out


def _py_end(lines: list[str], i: int) -> int:
    """Fallback for Python that does not parse: block ends before the next line indented no deeper."""
    base = len(lines[i]) - len(lines[i].lstrip())
    end = i + 1
    for j in range(i + 1, len(lines)):
        if lines[j].strip():
            if len(lines[j]) - len(lines[j].lstrip()) <= base:
                break
            end = j + 1
    return end


def _read_text(policy: Policy, path: str) -> tuple[Path, str]:
    p = policy.resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    if p.stat().st_size > policy.max_file_bytes:
        raise ValueError("file is too large")
    raw = p.read_bytes()
    if b"\0" in raw[:2048]:
        raise ValueError("binary file")
    return p, raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- the tools
def make(policy: Policy, sandbox=None) -> list[Tool]:
    @tool
    def outline(path: str) -> str:
        """List every function, class and section of ONE code file with its line numbers (like a table of contents). Use it first on a big file, then read_symbol or read_file with start/lines.

        Args:
            path: File path relative to the workspace.
        """
        p, text = _read_text(policy, path)
        syms = symbols(text, p.suffix)
        n = len(text.splitlines())
        if not syms:
            return f"{path}: {n} lines. No functions/classes found; use search_files to find the part you need, then read_file with start and lines."
        rows = [f"{'  ' * s.depth}{s.kind} {s.name}  [lines {s.start}-{s.end}]" for s in syms[:400]]
        more = f"\n[showing 400 of {len(syms)}]" if len(syms) > 400 else ""
        return f"{path}: {n} lines, {len(syms)} items\n" + "\n".join(rows) + more

    @tool
    def read_symbol(path: str, name: str, max_lines: int = 400) -> str:
        """Read ONE function, class or section from a code file by name (for example "parse_reply" or "Agent.chat"). Lines are numbered so you can edit them with replace_lines.

        Args:
            path: File path relative to the workspace.
            name: Name of the function/class/heading. Use Class.method when the same name appears more than once.
            max_lines: Most lines to return.
        """
        p, text = _read_text(policy, path)
        syms = symbols(text, p.suffix)
        want = name.strip()
        hits = [s for s in syms if s.qual == want] or [s for s in syms if s.name == want]
        if not hits:
            hits = [s for s in syms if want.lower() in s.qual.lower()]
        if not hits:
            raise ValueError(f"'{name}' not found in {path}. Call outline('{path}') to see the names.")
        if len(hits) > 1:
            where = ", ".join(f"{s.qual or s.name} [lines {s.start}-{s.end}]" for s in hits[:12])
            raise ValueError(f"'{name}' matches several items: {where}. Use the full name, e.g. Class.method.")
        s = hits[0]
        lines = text.splitlines()
        last = min(s.end, s.start + max(int(max_lines), 1) - 1)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s.start, last + 1))
        note = f"\n[cut at {max_lines} lines; read the rest with read_file start={last + 1}]" if last < s.end else ""
        return clip(f"[{s.kind} {s.qual or s.name}, lines {s.start}-{s.end} of {len(lines)}]\n{body}{note}", policy.max_output)

    @tool
    def code_map(path: str = ".", max_chars: int = 12000) -> str:
        """Map of a whole codebase: one line per code file with its size and main functions/classes. Cheap way to learn where things are in a big project without reading files.

        Args:
            path: Folder (or file) relative to the workspace.
            max_chars: Maximum size of the answer.
        """
        base = policy.workdir.resolve()
        start = policy.resolve(path)
        files: list[Path] = []
        if start.is_file():
            files = [start]
        else:
            for dirpath, dirs, names in os.walk(start):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
                files += [Path(dirpath) / n for n in sorted(names) if Path(n).suffix.lower() in CODE_EXT and not n.startswith(".")]
                if len(files) > 600:
                    break
        out: list[str] = []
        for f in files:
            try:
                real = policy.resolve(str(f.relative_to(base)))
                if not real.is_file() or real.stat().st_size > MAX_BYTES:
                    continue
                raw = real.read_bytes()
                if b"\0" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except (PermissionError, ValueError, OSError):
                continue
            n = text.count("\n") + 1
            tops = [s for s in symbols(text, f.suffix) if s.depth == 0]
            members = {s.name: [m.name for m in symbols(text, f.suffix) if m.depth == 1 and s.start <= m.start <= s.end] for s in tops if s.kind == "class"}
            parts = []
            for s in tops[:14]:
                sub = members.get(s.name) or []
                parts.append(f"{s.name}({', '.join(sub[:6])}{'…' if len(sub) > 6 else ''})" if s.kind == "class" else s.name)
            more = f" +{len(tops) - 14} more" if len(tops) > 14 else ""
            out.append(f"{f.relative_to(base)} ({n} lines)" + (": " + ", ".join(parts) + more if parts else ""))
        if not out:
            return "No code files found."
        return clip("\n".join(out), max_chars)

    @tool
    def replace_lines(path: str, start: int, end: int, content: str) -> str:
        """Replace lines start..end (inclusive, 1-based) of a file with new text. Read the lines first (read_file with start/lines or read_symbol shows numbers). To insert, use end = start - 1. To delete, use empty content. Line numbers below the change move, so re-read before another edit or edit from the bottom up.

        Args:
            path: File path relative to the workspace.
            start: First line to replace.
            end: Last line to replace (start - 1 inserts before start).
            content: The new text for those lines (without line numbers).
        """
        p, text = _read_text(policy, path)
        eol = "\r\n" if "\r\n" in text else "\n"
        lines = text.splitlines()
        total = len(lines)
        start, end = int(start), int(end)
        if start < 1 or start > total + 1:
            raise ValueError(f"start must be 1-{total + 1}; the file has {total} lines")
        if end < start - 1 or end > total:
            raise ValueError(f"end must be {start - 1}-{total}; the file has {total} lines")
        new = content.splitlines() if content else []
        result = lines[: start - 1] + new + lines[end:]
        data = eol.join(result) + (eol if text.endswith(("\n", "\r\n")) or not text else "")
        if len(data.encode("utf-8")) > policy.max_file_bytes:
            raise ValueError("the file would become too large")
        p.write_text(data, encoding="utf-8", newline="")
        a, b = start, start + len(new) - 1
        warn = ""
        if p.suffix.lower() == ".py":
            try:
                ast.parse(data)
            except SyntaxError as e:
                warn = f"\nWARNING: the file now has a Python syntax error at line {e.lineno}: {e.msg}. Read it and fix it."
        shown = "\n".join(f"{i}: {result[i - 1]}" for i in range(max(1, a - 1), min(len(result), b + 1) + 1)) if new else "(lines removed)"
        return f"Replaced lines {start}-{end} with {len(new)} line(s); file has {len(result)} lines. Now:\n{clip(shown, 3000)}{warn}"

    return [outline, read_symbol, code_map, replace_lines]
