from pathlib import Path

from bs4 import BeautifulSoup

from rag.chunker import area_of, chunk_docs, chunk_page, split_text

FIX = Path(__file__).parent / "fixtures"
words = lambda t: len(t.split())  # noqa: E731  stand-in for a real tokenizer


def chunks(limit=350):
    html = (FIX / "library/functools.html").read_text()
    return {c.url.split("#")[1]: c for c in chunk_page("library/functools.html", html, [(words, limit)])}


def test_every_anchor_exists_in_the_source_html():
    html = (FIX / "library/functools.html").read_text()
    ids = {t["id"] for t in BeautifulSoup(html, "html.parser").find_all(id=True)}
    for anchor in chunks():
        assert anchor in ids


def test_api_entries_and_sections_become_chunks():
    c = chunks()
    assert set(c) == {"functools.cache", "functools.partialmethod", "functools.partialmethod.describe",
                      "functools.partial.func", "module-functools", "partial-objects"}
    assert c["functools.cache"].title == "functools > functools.cache"
    assert c["functools.partial.func"].title == "functools > partial Objects > functools.partial.func"


def test_text_is_clean_and_keeps_code():
    t = chunks()["functools.cache"].text
    assert "¶" not in t and "var x" not in t
    assert "`lru_cache(maxsize=None)`" in t
    assert "```\n@cache\ndef factorial(n):\n    return n * factorial(n-1) if n else 1\n```" in t
    assert "Added in version 3.9." in t


def test_nested_entries_are_not_duplicated():
    c = chunks()
    assert "must not be duplicated" not in c["functools.partialmethod"].text
    assert "must not be duplicated" in c["functools.partialmethod.describe"].text
    # Section text leaves out entries and subsections.
    assert "Simple lightweight" not in c["module-functools"].text
    assert "read-only attributes" not in c["module-functools"].text


def test_alias_dt_without_id_shares_the_entry():
    t = chunks()["functools.partial.func"].text
    assert "partial.func\npartial.function" in t


def test_long_entries_split_and_every_part_fits():
    out = chunk_page("library/functools.html", (FIX / "library/functools.html").read_text(), [(words, 20)])
    assert len(out) > len(chunks())
    assert any(c.part > 0 for c in out)
    for c in out:
        assert words(c.text) <= 20
    assert len({c.id for c in out}) == len(out)


def test_code_block_with_blank_lines_is_not_split_when_it_fits():
    text = "intro para\n\n```\na = 1\n\nb = 2\n```\n\nafter"
    assert split_text(text, lambda s: len(s) < 1000) == [text]
    parts = split_text(text, lambda s: len(s) < 25)
    assert "```\na = 1\n\nb = 2\n```" in parts


def test_long_code_block_is_cut_at_line_breaks():
    code = "```\n" + "\n".join(f"x{i} = {i}" for i in range(50)) + "\n```"
    parts = split_text(code, lambda s: words(s) <= 30)
    assert len(parts) > 1
    assert all(p.startswith("```\n") and p.endswith("\n```") for p in parts)
    assert "\n".join(p.strip("`\n") for p in parts) == code.strip("`\n")


def test_scope():
    assert area_of("library/functools.html") == "library"
    assert area_of("glossary.html") == "glossary"
    assert area_of("c-api/list.html") is None
    assert area_of("whatsnew/3.13.html") is None


def test_ids_are_stable(tmp_path):
    (tmp_path / "library").mkdir()
    (tmp_path / "library/functools.html").write_text((FIX / "library/functools.html").read_text())
    (tmp_path / "c-api").mkdir()
    (tmp_path / "c-api/x.html").write_text("<html></html>")
    a = chunk_docs(tmp_path, [(words, 350)])
    b = chunk_docs(tmp_path, [(words, 350)])
    assert [c.id for c in a] == [c.id for c in b] and len(a) == 6


def test_one_huge_line_is_cut_by_characters():
    line = "x" * 500
    parts = split_text("```\n" + line + "\n```", lambda s: len(s) <= 100)
    assert all(len(p) <= 100 for p in parts)
    assert "".join(p.strip("`\n") for p in parts) == line


def test_entries_nested_two_levels_deep_do_not_crash():
    html = """<div role="main"><section id="s"><h1>m</h1>
    <dl class="py class"><dt id="m.A">class A</dt><dd><p>A text here, long enough to be kept as a chunk.</p>
      <dl class="py method"><dt id="m.A.f">f()</dt><dd><p>f text here, long enough to be kept as a chunk.</p>
        <dl class="py attribute"><dt id="m.A.f.x">x</dt><dd><p>x text here, long enough to be kept as a chunk.</p></dd></dl>
      </dd></dl>
    </dd></dl></section></div>"""
    out = {c.url.split("#")[1]: c.text for c in chunk_page("library/m.html", html, [(words, 350)])}
    assert {"m.A", "m.A.f", "m.A.f.x"} <= set(out)
    assert "f text" not in out["m.A"] and "x text" not in out["m.A.f"]


def test_builtins_pages_are_library_and_aliases_are_recorded():
    assert area_of("builtins/functions.html") == "library"
    html = """<div role="main"><section id="formatted-string-literals"><span id="f-strings"></span>
    <span id="index-3"></span><h2>Formatted string literals</h2><p>An f-string is a string literal prefixed with f.</p>
    <dl class="py function"><dt id="bisect.insort_right">insort_right()</dt><dt id="bisect.insort">insort()</dt>
    <dd><p>Insert x in a in sorted order, after any existing entries.</p></dd></dl></section></div>"""
    out = {c.url: c for c in chunk_page("library/x.html", html, [(words, 350)])}
    assert out["library/x.html#formatted-string-literals"].aliases == "f-strings"
    assert out["library/x.html#bisect.insort_right"].aliases == "bisect.insort"
    from rag.store import anchor_map
    m = anchor_map(list(out.values()))
    assert m["library/x.html#f-strings"] == "library/x.html#formatted-string-literals"
    assert m["library/x.html#bisect.insort"] == "library/x.html#bisect.insort_right"


def test_generated_section_id_is_replaced_by_its_label():
    html = """<div role="main"><section id="index-5"><span id="private-name-mangling"></span>
    <h3>Private name mangling</h3><p>An identifier like __spam in a class is rewritten with the class name.</p>
    </section></div>"""
    [c] = chunk_page("reference/expressions.html", html, [(words, 350)])
    assert c.url == "reference/expressions.html#private-name-mangling"
