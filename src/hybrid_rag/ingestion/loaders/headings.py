"""Heading hierarchy tracking shared by format loaders."""

from __future__ import annotations


class HeadingTracker:
    """Maintains the current heading stack while walking a document in order."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    @property
    def current(self) -> list[str]:
        return [title for _, title in self._stack]

    def reset(self) -> None:
        self._stack.clear()

    def update(self, level: int, title: str) -> list[str]:
        level = max(1, min(level, 6))
        title = title.strip()
        if not title:
            return self.current

        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))
        return self.current
