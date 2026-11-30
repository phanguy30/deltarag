"""Turning HTML documents (for example SEC EDGAR filings) into paragraphs."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from . import text as T

_BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "ul", "ol", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "title",
}
_SKIP_TAGS = {"script", "style", "head", "ix:header"}
_MOSTLY_NUMBERS = re.compile(r"^[\d\s$%.,()\-–—]+$")


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._skip_depth = 0
        self._hidden_depth = 0
        self._stack: list[tuple[str, bool]] = []

    def _flush(self) -> None:
        if self._buf:
            self.blocks.append("".join(self._buf))
            self._buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        hidden = "display:none" in style
        self._stack.append((tag, hidden))
        if hidden:
            self._hidden_depth += 1
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        # Pop back to the matching tag; HTML in the wild is not always well nested.
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                for t, hidden in self._stack[i:]:
                    if hidden:
                        self._hidden_depth -= 1
                    if t in _SKIP_TAGS:
                        self._skip_depth -= 1
                del self._stack[i:]
                break
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._hidden_depth == 0:
            self._buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def html_to_paragraphs(html: str, *, min_chars: int = 80) -> list[str]:
    """Extracts prose paragraphs from HTML.

    Text is split at block-level tags. Hidden elements (inline XBRL headers),
    scripts and styles are skipped. Blocks shorter than ``min_chars`` (headings,
    table cells, page numbers) and blocks that are mostly numbers are dropped.
    """
    parser = _Extractor()
    parser.feed(html)
    parser.close()
    out = []
    for block in parser.blocks:
        p = T.normalize(block.replace("\xa0", " "))
        if len(p) < min_chars or _MOSTLY_NUMBERS.match(p):
            continue
        out.append(p)
    return out
