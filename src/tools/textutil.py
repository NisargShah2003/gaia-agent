"""HTML -> readable text (tables kept as 'a | b | c' rows) and windowing helpers."""
from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import urljoin

from .. import config

_SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}
_BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
          "section", "article", "tr", "table", "caption", "pre", "blockquote"}


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip_depth = 0
        self.skip_sup = 0
        self.in_cell = 0  # >0 while inside a <td>/<th>: line breaks there must not split the row

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self.skip_depth += 1
        elif tag == "sup":
            self.skip_sup += 1  # citation markers like [1]
        elif tag in ("td", "th"):
            self.in_cell += 1
            self.out.append(" | ")
        elif tag in _BLOCK:
            # inside a cell, <br>/<p>/<li> separate items on the SAME row
            self.out.append("; " if self.in_cell and tag not in ("tr", "table", "caption") else "\n")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n" + "#" * int(tag[1]) + " ")

    def handle_endtag(self, tag):
        if tag in _SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag == "sup" and self.skip_sup:
            self.skip_sup -= 1
        elif tag in ("td", "th"):
            self.in_cell = max(0, self.in_cell - 1)
        elif tag in _BLOCK:
            if not (self.in_cell and tag not in ("tr", "table", "caption")):
                self.out.append("\n")

    def handle_data(self, data):
        if not self.skip_depth and not self.skip_sup:
            # Browsers treat newlines inside text as plain spaces; only block tags break lines.
            self.out.append(re.sub(r"\s+", " ", data))


def html_to_text(html: str) -> str:
    p = _TextParser()
    p.feed(html)
    text = "".join(p.out)
    text = re.sub(r"\[\s*\|?\s*edit[^\]]{0,30}\]", "", text)  # "[edit | edit source]" noise
    text = re.sub(r"(?:;\s*){2,}", "; ", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r" ?\| ?(?:\| ?)+", " | ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return "\n".join(line.strip(" |") if line.strip(" |") else "" for line in text.split("\n")).strip()


_HEADING_RE = re.compile(r"^(#{1,6}) (.+)$")


def headings(text: str) -> list[str]:
    return [m.group(0) for ln in text.split("\n") if (m := _HEADING_RE.match(ln))]


def section_text(text: str, name: str) -> str | None:
    """Text from the heading called `name` up to the next heading of the same or higher level."""
    lines = text.split("\n")
    want = name.strip().lower()
    best = None
    for i, ln in enumerate(lines):
        m = _HEADING_RE.match(ln)
        if not m:
            continue
        title = m.group(2).strip().lower()
        if title == want:
            best = i
            break
        if want in title and best is None:
            best = i
    if best is None:
        return None
    level = len(_HEADING_RE.match(lines[best]).group(1))
    end = len(lines)
    for j in range(best + 1, len(lines)):
        m = _HEADING_RE.match(lines[j])
        if m and len(m.group(1)) <= level:
            end = j
            break
    return "\n".join(lines[best:end])


def window(text: str, start: int = 0, find: str | None = None, limit: int | None = None,
           section: str | None = None) -> str:
    """Return a slice of `text` that fits the tool-output budget.

    section="X" -> only the part of the page under heading X (tables included); combine with
                   start to page through a long section
    find=None  -> text[start:start+limit] with a note on how to read more
    find="kw"  -> lines containing kw (case-insensitive) with 2 lines of context each
    """
    limit = (limit or config.MAX_TOOL_CHARS) - 200  # leave room for the header line
    if section:
        sec = section_text(text, section)
        if sec is None:
            hs = "; ".join(h.lstrip("# ") for h in headings(text)[:40])
            return f"[no heading matching {section!r}. Headings on this page: {hs}]"
        text = sec
    total = len(text)
    if find:
        lines = text.split("\n")
        keys = [k.strip().lower() for k in re.split(r"[|,]", find) if k.strip()]
        hits = [i for i, ln in enumerate(lines) if any(k in ln.lower() for k in keys)]
        if not hits:
            return f"[no line contains {find!r}; page has {total} chars -- try another keyword or start=0]"
        keep: set[int] = set()
        for i in hits:
            keep.update(range(max(0, i - 2), min(len(lines), i + 3)))
        chunks, prev = [], -2
        for i in sorted(keep):
            if i != prev + 1:
                chunks.append("...")
            chunks.append(lines[i])
            prev = i
        out = "\n".join(chunks)
        return f"[{len(hits)} matching lines for {find!r}; page {total} chars]\n" + out[:limit]
    start = max(0, int(start))
    outline = ""
    if start == 0 and not section and total > limit:  # first look at a page too long to read at once: show its map
        hs = [h.lstrip("# ").strip() for h in headings(text)]
        names = []
        for h in hs[:60]:
            if sum(len(n) + 2 for n in names) + len(h) > 600:
                break
            names.append(h)
        if names:
            outline = (f"\n[Sections on this page ({len(names)}{' of ' + str(len(hs)) if len(hs) > len(names) else ''}): "
                       + "; ".join(names) + ' -- read one with section="<name>"]')
            limit = max(500, limit - len(outline))
    chunk = text[start : start + limit]
    more = start + limit < total
    note = f"[chars {start}-{start + len(chunk)} of {total}" + (f"; call again with start={start + limit} for more]" if more else "; end]")
    return note + outline + "\n" + chunk


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((re.sub(r"\s+", " ", "".join(self._text)).strip(), self._href))
            self._href = None


def extract_links(html: str, base_url: str, find: str | None = None, limit: int = 40) -> str:
    """List 'text -> absolute url' for the page's links. `find` keeps links whose text or url
    contains any of the keywords (separated by | or ,); find='all' (or None) keeps everything."""
    p = _LinkParser()
    p.feed(html)
    keys = [k.strip().lower() for k in re.split(r"[|,]", find or "") if k.strip() and k.strip().lower() != "all"]
    seen, out = set(), []
    for text, href in p.links:
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        url = urljoin(base_url, href)
        if url in seen:
            continue
        if keys and not any(k in text.lower() or k in url.lower() for k in keys):
            continue
        seen.add(url)
        out.append(f"{text or '(no text)'} -> {url}")
    if not out:
        return f"[no links matching {find!r}]"
    more = f"\n[{len(out) - limit} more links not shown; narrow with a keyword]" if len(out) > limit else ""
    return f"[{min(len(out), limit)} of {len(out)} links]\n" + "\n".join(out[:limit]) + more
