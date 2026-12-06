"""Screenshots and a short GIF of the UI answering a real question.

Needs the three services running (./run.sh) and:
    pip install playwright pillow
Uses the installed Google Chrome if there is one; otherwise run
    PLAYWRIGHT_BROWSERS_PATH=.cache/ms-playwright python -m playwright install chromium
first and keep that variable set.

    python bench/screenshot.py --out docs/img
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

QUESTION = "What does functools.cache do differently from lru_cache?"


def launch(p):
    try:
        return p.chromium.launch(channel="chrome")
    except Exception:
        return p.chromium.launch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200/")
    ap.add_argument("--out", default="docs/img")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--frame-ms", type=int, default=400)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = launch(p)

        page = browser.new_page(viewport={"width": 1000, "height": 760}, device_scale_factor=2)
        page.goto(args.url)
        page.wait_for_function("document.getElementById('meta').textContent.length > 0")
        page.screenshot(path=out / "empty.png")

        frames = []
        page.click("#q")
        for ch in args.question:  # type it like a person so the GIF shows the box filling
            page.keyboard.type(ch, delay=35)
            if ch == " ":
                frames.append(page.screenshot())
        frames.append(page.screenshot())
        page.keyboard.press("Enter")
        t0 = time.time()
        while time.time() - t0 < 120:
            time.sleep(args.frame_ms / 1000)
            frames.append(page.screenshot())
            if page.evaluate("document.getElementById('status').textContent.includes(' tokens')"):
                break
        page.screenshot(path=out / "answer.png", full_page=True)
        frames += [page.screenshot()] * 8  # hold the last frame

        imgs = [Image.open(io.BytesIO(f)).convert("RGB").resize((1000, 760), Image.LANCZOS) for f in frames]
        imgs = [i.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for i in imgs]
        imgs[0].save(out / "demo.gif", save_all=True, append_images=imgs[1:], duration=args.frame_ms,
                     loop=0, optimize=True)

        mobile = browser.new_page(viewport={"width": 375, "height": 800}, device_scale_factor=2)
        mobile.goto(args.url + "?q=" + args.question.replace(" ", "+"))
        mobile.wait_for_function("document.getElementById('status').textContent.includes(' tokens')",
                                 timeout=120_000)
        mobile.screenshot(path=out / "mobile.png", full_page=True)
        browser.close()

    for f in sorted(out.iterdir()):
        print(f"{f}  {f.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
