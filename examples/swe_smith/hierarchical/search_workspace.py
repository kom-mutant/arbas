"""Find paths and regex matches inside the sandbox worktree."""

import json
import os
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path

_EXCLUDED = {".git", "__pycache__"}
_MAX_FILE_BYTES = 2 * 1024**2
_TRUNCATED = "[Results truncated. Narrow the path or pattern.]"


def _matches_pattern(relative, name, pattern):
    if not pattern:
        return True
    posix = relative.as_posix()
    if "/" in pattern:
        return fnmatchcase(posix, pattern)
    if any(ch in pattern for ch in "*?["):
        return fnmatchcase(name, pattern)
    return name == pattern or pattern in relative.parts or pattern in posix


def matching_files(root, scope, pattern):
    entries = [(scope.parent, [], [scope.name])] if scope.is_file() else os.walk(scope)
    for directory, dirs, files in entries:
        dirs[:] = sorted(name for name in dirs if name not in _EXCLUDED)
        for name in sorted(files):
            file = Path(directory) / name
            relative = file.relative_to(root)
            if name in _EXCLUDED or not _matches_pattern(relative, name, pattern):
                continue
            if not file.is_symlink() and file.is_file():
                yield file, relative.as_posix()


def search_matches(files, expression):
    for file, relative in files:
        with file.open("rb") as stream:
            raw = stream.read(_MAX_FILE_BYTES + 1)
        if len(raw) > _MAX_FILE_BYTES or b"\x00" in raw:
            continue
        for number, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            match = expression.search(line)
            if match is None:
                continue
            start = max(0, match.start() - 60)
            end = start + 240
            snippet = ("…" if start else "") + line[start:end] + ("…" if end < len(line) else "")
            yield f"{relative}:{number}: {snippet}"


def format_matches(matches, limit, max_chars):
    lines = []
    length = 0
    for line in matches:
        if len(lines) >= limit or length + len(line) + 1 > max_chars:
            while lines and length + len(_TRUNCATED) > max_chars:
                length -= len(lines.pop()) + 1
            lines.append(_TRUNCATED[:max_chars])
            break
        lines.append(line)
        length += len(line) + 1
    return "\n".join(lines) if lines else "No matches."[:max_chars]


def main():
    request = json.load(sys.stdin)
    root = Path.cwd().resolve()
    path = Path(sys.argv[1])
    try:
        scope = (root / path).resolve()
        relative = scope.relative_to(root)
    except (ValueError, RuntimeError):
        raise SystemExit(f"Invalid search path inside the repository: {path}") from None
    if _EXCLUDED.intersection((*path.parts, *relative.parts)):
        raise SystemExit(f"Search path is excluded: {path}")
    if not (scope.is_dir() or scope.is_file()):
        raise SystemExit(f"Search path is not a file or directory: {path}")
    files = matching_files(root, scope, request["pattern"])
    query = request["query"]
    try:
        matches = search_matches(files, re.compile(query)) if query is not None else (name for _, name in files)
        print(format_matches(matches, 30 if query is not None else 50, request["max_chars"]))
    except re.error as exc:
        raise SystemExit(f"Invalid search regular expression: {exc}") from None
    except OSError as exc:
        raise SystemExit(f"Search failed: {exc}") from None


if __name__ == "__main__":
    main()
