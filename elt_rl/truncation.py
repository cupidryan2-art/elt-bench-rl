"""Output truncation shared by the sandbox and the tools."""

from __future__ import annotations

DEFAULT_MAX_OUTPUT_CHARS = 8000


def truncate_text(text: str, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    """Keep the head and tail of ``text`` so the result is at most ``max_chars`` chars."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = f"\n...[truncated {len(text) - max_chars} chars]...\n"
    budget = max_chars - len(marker)
    if budget <= 0:
        return text[:max_chars]
    head = (budget * 2) // 3
    tail = budget - head
    out = text[:head] + marker + (text[-tail:] if tail else "")
    assert len(out) <= max_chars
    return out


class CappedBuffer:
    """Accumulates a byte stream keeping only its head and tail (bounded memory)."""

    def __init__(self, cap: int):
        self.cap = max(cap, 0)
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self.cap - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        if chunk:
            self.tail += chunk
            keep = self.cap // 2
            if len(self.tail) > keep:
                del self.tail[: len(self.tail) - keep]

    def text(self) -> str:
        if self.total <= self.cap:
            return bytes(self.head).decode("utf-8", errors="replace")
        omitted = self.total - len(self.head) - len(self.tail)
        full = (
            bytes(self.head).decode("utf-8", errors="replace")
            + f"\n...[truncated {omitted} bytes]...\n"
            + bytes(self.tail).decode("utf-8", errors="replace")
        )
        return truncate_text(full, self.cap)
