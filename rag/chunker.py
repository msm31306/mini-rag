"""Turn the Sphinx HTML of the Python docs into citable chunks.

The docs already have the structure we need: every section and every API
entry (function, class, method, glossary term...) has an `id` that is a URL
anchor. So a chunk is one section or one API entry, never a fixed window of
characters, and its link points at exactly that spot.

Rules:
- An API entry (<dt id=...> + <dd>) is its own chunk. A class entry leaves out
  its nested method entries, which become chunks of their own.
- A section chunk is the section's own text, without its subsections and
  without the API entries inside it.
- A chunk that is too long is split at paragraph breaks; a code block is only
  cut (at line breaks) if it alone is too long. Every part keeps the anchor.
- The heading path ("functools > partial Objects > functools.partial.func")
  is written at the top of every chunk so it reads well out of context.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from bs4 import BeautifulSoup, NavigableString, Tag

AREAS = ("tutorial", "library", "reference", "howto", "faq")
# 3.13.x moved the built-in functions, types, constants and exceptions pages from
# library/ to builtins/ (library/ keeps tiny redirect pages). They are still the
# library reference, so they get that area.
AREA_ALIASES = {"builtins": "library"}
TOP_LEVEL = {"glossary.html": "glossary"}  # in-scope pages outside the area folders
ENTRY_DL = ("py", "glossary", "std")  # <dl class="..."> whose <dt id> are linkable entries
BLOCK = {"p", "div", "pre", "li", "ul", "ol", "dl", "dt", "dd", "table", "tr", "blockquote",
         "h1", "h2", "h3", "h4", "h5", "h6", "section", "hr", "br", "figure", "aside"}

Counter = Callable[[str], int]


@dataclass(frozen=True)
class Chunk:
    id: int  # stable signed 64-bit id (mini-vectordb ids are int64)
    url: str  # relative to the docs root, with anchor: "library/functools.html#functools.cache"
    area: str
    title: str  # heading path
    text: str  # what gets embedded, indexed and shown to the model
    part: int  # 0 unless the entry had to be split
    aliases: str = ""  # other anchor ids inside this chunk, space-separated (labels, alias <dt>s)

    @property
    def anchor_url(self) -> str:
        return self.url


def chunk_id(url: str, part: int) -> int:
    h = hashlib.sha1(f"{url}|{part}".encode()).digest()
    return int.from_bytes(h[:8], "big", signed=True)


def area_of(rel: str) -> str | None:
    p = PurePosixPath(rel)
    if rel in TOP_LEVEL:
        return TOP_LEVEL[rel]
    if len(p.parts) >= 2 and p.suffix == ".html":
        top = AREA_ALIASES.get(p.parts[0], p.parts[0])
        if top in AREAS:
            return top
    return None


# ---------------------------------------------------------------- HTML -> text

def _clean(tree: Tag) -> None:
    for el in tree.select("a.headerlink, script, style, span.linenos, div.related, div.footer"):
        el.decompose()


def to_text(node: Tag) -> str:
    """Readable plain text: paragraphs on their own lines, ``code`` kept, code blocks fenced."""
    out: list[str] = []

    def walk(n):
        if isinstance(n, NavigableString):
            out.append(str(n))
            return
        if not isinstance(n, Tag):
            return
        if n.name == "pre":
            out.append("\n\n```\n" + n.get_text().rstrip("\n") + "\n```\n\n")
            return
        if n.name == "code" and "literal" in (n.get("class") or []):
            out.append("`" + n.get_text() + "`")
            return
        block = n.name in BLOCK
        if block:
            out.append("\n\n")
        if n.name == "li":
            out.append("- ")
        for c in n.children:
            walk(c)
        if block:
            out.append("\n\n")

    walk(node)
    return _normalize("".join(out))


def _normalize(text: str) -> str:
    """Collapse whitespace outside code fences; keep code exactly as written."""
    parts = re.split(r"(\n```\n.*?\n```\n)", text, flags=re.S)
    cleaned = []
    for i, p in enumerate(parts):
        if i % 2:  # a code fence
            cleaned.append("\n" + p.strip("\n") + "\n")
            continue
        paras = [re.sub(r"[ \t\r\f\v]+", " ", " ".join(x.split("\n"))).strip() for x in re.split(r"\n\s*\n", p)]
        cleaned.append("\n\n".join(x for x in paras if x))
    text = "\n\n".join(c.strip("\n") for c in cleaned if c.strip())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _heading(section: Tag) -> str:
    h = section.find(re.compile(r"^h[1-6]$"), recursive=False)
    return to_text(h) if h else ""


def _section_path(node: Tag) -> list[str]:
    path = []
    for sec in node.find_parents("section"):
        title = _heading(sec)
        if title:
            path.append(title)
    return path[::-1]


def _short_title(title: str) -> str:
    # "`functools` — Higher-order functions ..." -> "functools"
    return title.split(" — ")[0].replace("`", "").strip()


# ---------------------------------------------------------------- page -> raw chunks

_AUTO_ID = re.compile(r"^(index-\d+|id\d+)$")  # Sphinx's generated targets, never linked by hand


def _ids(node: Tag, skip: str) -> list[str]:
    return [t["id"] for t in node.find_all(id=True) if t["id"] != skip and not _AUTO_ID.match(t["id"])]


def page_entries(html: str) -> Iterator[tuple[str, list[str], list[str], str]]:
    """Yield (anchor, other ids in it, heading path, text) for every API entry and section of one page.

    The other ids matter for links: `bisect.insort` is the second <dt> of the
    `bisect.insort_right` entry, and `f-strings` is a label inside the
    "Formatted string literals" section."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one('div[role="main"]') or soup.body or soup
    _clean(body)

    # 1. API entries. Several <dt> can share one <dd> (aliases); the first id wins.
    entries = []
    for dl in body.find_all("dl"):
        if not set(dl.get("class") or ()) & set(ENTRY_DL):
            continue
        dts: list[Tag] = []
        for child in dl.find_all(["dt", "dd"], recursive=False):
            if child.name == "dt":
                dts.append(child)
                continue
            anchor = next((d["id"] for d in dts if d.get("id")), None)
            if anchor:
                entries.append((dl, dts, child, anchor))
            dts = []

    for dl, dts, dd, anchor in entries:
        sig = "\n".join(to_text(d) for d in dts)
        dd_copy = BeautifulSoup(str(dd), "html.parser")
        for nested in dd_copy.find_all("dl"):
            if nested.decomposed:  # already removed along with an outer entry
                continue
            if set(nested.get("class") or ()) & set(ENTRY_DL) and nested.find("dt", id=True):
                nested.decompose()
        path = [_short_title(p) for p in _section_path(dl)]
        ids = [d["id"] for d in dts if d.get("id") and d["id"] != anchor] + _ids(dd_copy, anchor)
        yield anchor, ids, path + [anchor.removeprefix("term-")], (sig + "\n\n" + to_text(dd_copy)).strip()

    # 2. Section text, with entries and subsections removed.
    for dl, *_ in entries:
        if not dl.decomposed and dl.parent is not None:  # may already be gone with an outer dl
            dl.decompose()
    for sec in body.find_all("section", id=True):
        copy = BeautifulSoup(str(sec), "html.parser").section
        for sub in copy.find_all("section"):
            sub.decompose()
        h = copy.find(re.compile(r"^h[1-6]$"), recursive=False)
        if h:
            h.decompose()
        path = [_short_title(p) for p in _section_path(sec)] + [_short_title(_heading(sec))]
        anchor, ids = sec["id"], _ids(copy, sec["id"])
        if _AUTO_ID.match(anchor) and ids:  # e.g. <section id="index-5"><span id="private-name-mangling">
            anchor, ids = ids[0], ids[1:]  # the hand-written label is the stable link
        yield anchor, ids, [p for p in path if p], to_text(copy)


# ---------------------------------------------------------------- splitting

def _hard_cut(text: str, fits: Callable[[str], bool], wrap: Callable[[str], str]) -> list[str]:
    """Last resort for one line or word that is too long on its own: cut by characters."""
    out, start = [], 0
    while start < len(text):
        end = len(text)
        while end - start > 1 and not fits(wrap(text[start:end])):
            end = start + (end - start) // 2
        out.append(wrap(text[start:end]))
        start = end
    return out


def _split_code(block: str, fits: Callable[[str], bool]) -> list[str]:
    fence = lambda lines: "```\n" + "\n".join(lines) + "\n```"  # noqa: E731
    parts, cur = [], []
    for line in block.strip("`\n").split("\n"):
        if not fits(fence([line])):
            if cur:
                parts.append(fence(cur))
                cur = []
            parts.extend(_hard_cut(line, fits, lambda t: fence([t])))
        elif cur and not fits(fence(cur + [line])):
            parts.append(fence(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        parts.append(fence(cur))
    return parts


def _split_words(para: str, fits: Callable[[str], bool]) -> list[str]:
    parts, cur = [], []
    for w in para.split(" "):
        if not fits(w):
            if cur:
                parts.append(" ".join(cur))
                cur = []
            parts.extend(_hard_cut(w, fits, lambda t: t))
        elif cur and not fits(" ".join(cur + [w])):
            parts.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        parts.append(" ".join(cur))
    return parts


def split_text(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Greedy packing of paragraphs; oversized paragraphs are cut further."""
    if fits(text):
        return [text]
    pieces: list[str] = []
    # Code fences may contain blank lines, so cut them out first, then split prose at blank lines.
    for i, seg in enumerate(re.split(r"(```\n.*?\n```)", text, flags=re.S)):
        paras = [seg] if i % 2 else [p for p in seg.split("\n\n") if p.strip()]
        for para in paras:
            para = para.strip("\n")
            if fits(para):
                pieces.append(para)
            elif i % 2:
                pieces.extend(_split_code(para, fits))
            else:
                pieces.extend(_split_words(para, fits))
    out, cur = [], ""
    for p in pieces:
        trial = f"{cur}\n\n{p}" if cur else p
        if cur and not fits(trial):
            out.append(cur)
            cur = p
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- whole archive

MIN_CHARS = 40  # sections that are only a heading (all content in subsections) are skipped


def chunk_page(rel: str, html: str, counters: list[tuple[Counter, int]]) -> list[Chunk]:
    area = area_of(rel)
    if area is None:
        return []
    out = []
    for anchor, aliases, path, text in page_entries(html):
        if len(text) < MIN_CHARS:
            continue
        title = " > ".join(path)
        header = title + "\n\n"

        def fits(body: str) -> bool:
            return all(count(header + body) <= limit for count, limit in counters)

        url = f"{rel}#{anchor}"
        for part, body in enumerate(split_text(text, fits)):
            out.append(Chunk(chunk_id(url, part), url, area, title, header + body, part, " ".join(aliases)))
    return out


def iter_pages(source: str | Path) -> Iterator[tuple[str, str]]:
    """(relative path, html) from the official docs zip or an unpacked folder."""
    source = Path(source)
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if n.endswith(".html")]
            root = _common_root(names)
            for n in sorted(names):
                rel = n[len(root):]
                if area_of(rel):
                    yield rel, z.read(n).decode("utf-8")
    else:
        for p in sorted(source.rglob("*.html")):
            rel = p.relative_to(source).as_posix()
            if area_of(rel):
                yield rel, p.read_text("utf-8")


def _common_root(names: list[str]) -> str:
    # The archive unpacks into one folder such as "python-3.13.1-docs-html/".
    first = names[0].split("/")[0] + "/"
    return first if all(n.startswith(first) for n in names) else ""


def chunk_docs(source: str | Path, counters: list[tuple[Counter, int]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for rel, html in iter_pages(source):
        chunks.extend(chunk_page(rel, html, counters))
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate chunk ids (the same anchor appears twice in one page)")
    return chunks
