"""Render bounded source excerpts and their matching code-free references."""

from dataclasses import dataclass


@dataclass
class SearchHits:
    rows: list[tuple[str, int | None, str, bool]]
    limit: int
    offset: int = 0

    def render(self, cap: int, *, group_paths: bool = True) -> tuple[str, list[str]]:
        if not self.rows:
            return ("No entries at this offset." if self.offset else "No matches.")[:cap], []
        marker = "[Results truncated. Narrow the path or pattern.]"
        lines: list[str] = []
        locations: list[str] = []
        previous = None
        used = 0
        for path, number, snippet, matched in self.rows:
            location = path if number is None else f"{path}:{number}"
            separator = ":" if matched else "-"
            if number is None:
                line = f"{path}: {snippet}" if snippet else path
            elif group_paths and previous == path:
                line = f"  {number}{separator} {snippet}"
            else:
                line = f"{location}{separator} {snippet}"
            if len(lines) == self.limit or used + len(line) > cap:
                while lines:
                    if group_paths and number is not None:
                        marker = f"[Results truncated. Continue with offset={self.offset + len(lines)}.]"
                    if used + len(marker) <= cap:
                        break
                    used -= len(lines.pop()) + 1
                    locations.pop()
                lines.append(marker[:cap] if lines else "[Result too wide. Narrow the search.]"[:cap])
                break
            lines.append(line)
            locations.append(location if matched else "")
            used += len(line) + 1
            previous = path
        return "\n".join(lines), [loc for loc in locations if loc]


@dataclass
class FileWindow:
    path: str
    lines: list[str]
    first: int
    end: int
    total: int
    anchor: int | None
    edited: bool = False

    def render(self, cap: int) -> tuple[str, list[str]]:
        prefix = f"Updated {self.path} around line {self.anchor}:\n" if self.edited else ""
        text, locations = self._excerpt(max(0, cap - len(prefix)))
        return prefix[:cap] + text, [self.path] if self.edited else locations

    def _excerpt(self, cap: int) -> tuple[str, list[str]]:
        if not self.total:
            return f"[{self.path}: empty file (0 lines)]"[:cap], [self.path]
        left, right = self.first, self.first + len(self.lines) - 1
        size = sum(len(row) + 1 for row in self.lines)
        focus = self.anchor or left
        while left <= right:
            header = f"[{self.path}: lines {left}-{right} of {self.total}]"
            footer = ""
            if right < self.end:
                if self.anchor is not None:
                    footer = f"\n[Continue with start_line={right + 1}]"
                else:
                    reason = "max 150 lines per read" if right == self.first + 149 else f"output limit {cap} chars"
                    footer = (
                        f"\n[Stopped at line {right} of {self.total} ({reason}); "
                        f"call read_file with start_line={right + 1}, "
                        f"end_line={min(self.end, right + 150)} to continue]"
                    )
            if len(header) + size + len(footer) <= cap:
                rows = self.lines[left - self.first : right - self.first + 1]
                return "\n".join([header, *rows]) + footer, [f"{self.path}:{left}-{right}"]
            if focus - left > right - focus:
                size -= len(self.lines[left - self.first]) + 1
                left += 1
            else:
                size -= len(self.lines[right - self.first]) + 1
                right -= 1
        row = self.lines[focus - self.first]
        marker = " ... [line truncated]"
        if cap > len(marker) + 8:
            return row[: cap - len(marker)] + marker, [f"{self.path}:{focus}-{focus}"]
        return marker[:cap], []


def truncate_excerpt(text: str, label: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n... [{label} truncated: original length {len(text)} chars] ...\n"
    budget = limit - len(marker)
    if budget <= 0:
        return text[:limit]
    head = budget // 2
    tail = budget - head
    return text[:head] + marker + text[-tail:]


def render_observation(returncode: int, output: str, obs_cap: int) -> str:
    """Format a command result, eliding overlong outputs to a head+tail window."""
    if len(output) <= obs_cap:
        return f"<returncode>{returncode}</returncode>\n<output>\n{output}</output>"
    half = obs_cap // 2
    return (
        f"<returncode>{returncode}</returncode>\n"
        "<warning>\nOutput truncated. Use read_file for a line range or narrow the bash command.\n</warning>\n"
        f"<output_head>\n{output[:half]}\n</output_head>\n"
        f"<elided_chars>\n{len(output) - obs_cap} characters elided\n</elided_chars>\n"
        f"<output_tail>\n{output[-half:]}\n</output_tail>"
    )
