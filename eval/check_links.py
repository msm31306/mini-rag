"""Check that every source link the app can show resolves on docs.python.org.

Fetches each page once from docs.python.org/3.13/ (the newest 3.13.x, which
may be newer than the indexed archive) and checks that every chunk's anchor id
exists in it.

    python -m eval.check_links                 # all chunk URLs
    python -m eval.check_links --gold-only     # just the eval gold URLs
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict

import httpx

from eval.common import load_questions
from rag import store
from rag.config import Settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/chunks.sqlite")
    ap.add_argument("--gold-only", action="store_true")
    ap.add_argument("--delay", type=float, default=0.2, help="seconds between page requests")
    args = ap.parse_args()

    base = Settings().docs_base
    if args.gold_only:
        urls = {g for q in load_questions() for g in q["gold"]}
    else:
        urls = {c.url for c in store.load(args.store)[0]}
    by_page = defaultdict(set)
    for u in urls:
        page, _, anchor = u.partition("#")
        by_page[page].add(anchor)

    missing, bad_pages = [], []
    with httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": "mini-rag link check"}) as http:
        for i, (page, anchors) in enumerate(sorted(by_page.items()), 1):
            r = http.get(base + page)
            if r.status_code != 200:
                bad_pages.append((page, r.status_code))
                continue
            ids = set(re.findall(r'\bid="([^"]+)"', r.text))
            missing += [f"{page}#{a}" for a in sorted(anchors) if a and a not in ids]
            if i % 50 == 0:
                print(f"{i}/{len(by_page)} pages", file=sys.stderr)
            time.sleep(args.delay)

    print(f"pages {len(by_page)}, links {len(urls)}, bad pages {len(bad_pages)}, missing anchors {len(missing)}")
    for p, code in bad_pages[:20]:
        print(f"  page {p}: HTTP {code}")
    for m in missing[:20]:
        print(f"  anchor {m}")
    sys.exit(1 if bad_pages or missing else 0)


if __name__ == "__main__":
    main()
