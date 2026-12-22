"""Standalone file tools run via python -c inside the repository sandbox."""

import io
import json
import os
import re
import sys
from fnmatch import fnmatchcase
from functools import lru_cache
from itertools import islice
from pathlib import Path

_EXCLUDED = {".git", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
_MAX_FILE_BYTES = 2 * 1024**2


def _matches_pattern(relative, pattern):
    if not pattern:
        return True
    if "/" not in pattern:
        if any(ch in pattern for ch in "*?["):
            return fnmatchcase(relative.name, pattern)
        return pattern in relative.as_posix()

    # fnmatch alone lets '*' cross directory boundaries. Only '**' may do that.
    glob = Path(pattern).parts
    parts = relative.parts

    @lru_cache(None)
    def match(i, j):
        if j == len(glob):
            return i == len(parts)
        if glob[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return i < len(parts) and fnmatchcase(parts[i], glob[j]) and match(i + 1, j + 1)

    return match(0, 0)


def matching_files(root, scope, pattern):
    entries = [(scope.parent, [], [scope.name])] if scope.is_file() else os.walk(scope)
    for directory, dirs, files in entries:
        dirs[:] = sorted(name for name in dirs if name not in _EXCLUDED)
        for name in sorted(files):
            file = Path(directory) / name
            if name in _EXCLUDED or file.is_symlink() or not file.is_file():
                continue
            relative = file.relative_to(root)
            if _matches_pattern(relative, pattern):
                yield file, relative.as_posix()


def search_matches(files, expression, mode, context):
    for file, relative in files:
        with file.open("rb") as stream:
            raw = stream.read(_MAX_FILE_BYTES + 1)
        if len(raw) > _MAX_FILE_BYTES or b"\x00" in raw:
            continue
        lines = raw.decode("utf-8", errors="replace").splitlines()
        count = 0
        emitted = 0
        for index, line in enumerate(lines):
            match = expression.search(line)
            if match is None:
                continue
            if mode == "files_with_matches":
                yield relative, None, "", True
                break
            if mode == "count":
                count += 1
                continue
            for i in range(max(emitted, index - context), min(len(lines), index + context + 1)):
                hit = match if i == index else expression.search(lines[i])
                start = max(0, hit.start() - 60) if hit else 0
                end = start + 240
                snippet = ("…" if start else "") + lines[i][start:end] + ("…" if end < len(lines[i]) else "")
                yield relative, i + 1, snippet, hit is not None
                emitted = i + 1
        if count:
            yield relative, None, str(count), True


def search(root, scope, request):
    files = matching_files(root, scope, request.get("pattern", request.get("file_glob")))
    if "query" in request:
        rows = search_matches(files, re.compile(request["query"]), request["output_mode"], request["context"])
    else:
        rows = ((name, None, "", True) for _, name in files)
    offset = request.get("offset", 0)
    return list(islice(rows, offset, offset + request["limit"] + 1))


def window(stream, path, start, end, anchor):
    if anchor is not None:
        start = max(start, anchor - 75)
    stop = min(start + 149, end) if end is not None else start + 149
    rows = []
    total = 0
    for total, line in enumerate(stream, 1):
        if "\x00" in line:
            raise ValueError(f"cannot read binary file: {path}")
        if start <= total <= stop:
            text = line.rstrip("\r\n")
            if len(text) > 500:
                text = f"{text[:500]} ... [+{len(text) - 500} chars]"
            rows.append(f"{total:4d} | {text}")
    if total and (anchor or start) > total:
        raise ValueError(f"Requested line {anchor or start} exceeds file length ({total} lines) in {path}")
    return dict(path=path, lines=rows, first=start, end=min(total, end or total), total=total, anchor=anchor)


def edit(target, path, old, new):
    exists = target.exists()
    if not exists and old:
        raise ValueError(f"file not found: {path}")
    if exists and not old:
        raise ValueError(f"{path} already exists; pass a non-empty old_str")
    content = target.read_bytes().decode("utf-8") if exists else ""
    if "\x00" in content or "\x00" in new:
        raise ValueError(f"cannot edit binary file: {path}")
    if "\r\n" in content and "\n" not in content.replace("\r\n", ""):
        old = old.replace("\r\n", "\n").replace("\n", "\r\n")
        new = new.replace("\r\n", "\n").replace("\n", "\r\n")
    if old == new:
        raise ValueError("old_str and new_str must differ")
    first = content.find(old)
    if first == -1:
        raise ValueError(f"old_str not found in {path}; read the target lines and match exact indentation")
    if old and content.find(old, first + 1) >= 0:
        raise ValueError(f"old_str matched {max(content.count(old), 2)} locations in {path}; include surrounding lines")
    updated = content[:first] + new + content[first + len(old) :]
    if target.suffix == ".py":
        try:
            compile(updated, path, "exec")
        except SyntaxError as exc:
            raise ValueError(f"SyntaxError at line {exc.lineno}: {exc.msg}") from None
    line = content.count("\n", 0, first) + 1
    focus = min(line, max(1, len(updated.splitlines())))
    preview = window(io.StringIO(updated, newline=None), path, max(1, focus - 10), focus + 10, focus)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(updated.encode("utf-8"))
    return preview


def main():
    request = json.load(sys.stdin)
    root = Path.cwd().resolve()
    path = Path(sys.argv[1])
    target = path.resolve()
    try:
        relative = target.relative_to(root)
    except ValueError:
        raise ValueError("path escapes repository root") from None

    if "pattern" in request or "query" in request:
        if _EXCLUDED.intersection((*path.parts, *relative.parts)):
            raise ValueError(f"Search path is excluded: {path}")
        if not (target.is_dir() or target.is_file()):
            raise ValueError(f"Search path is not a file or directory: {path}")
        return search(root, target, request)

    if ".git" in relative.parts or not relative.parts:
        raise ValueError("invalid repository file path")
    if target.is_dir():
        raise ValueError(f"{relative} is a directory, not a file")
    if target.exists() and not target.is_file():
        raise ValueError(f"{relative} is not a regular file")
    path = relative.as_posix()
    if "old_str" in request:
        if target.name in request["protected"] or target.name.endswith(".pth"):
            raise ValueError(f"modifying protected test/build file {path!r} is forbidden")
        return edit(target, path, request["old_str"], request["new_str"])
    if not target.exists():
        raise ValueError(f"file not found: {path}")
    with target.open(encoding="utf-8", errors="replace") as stream:
        return window(stream, path, request["start_line"], request["end_line"], request["around_line"])


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except re.error as exc:
        raise SystemExit(f"Invalid search regular expression: {exc}") from None
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
