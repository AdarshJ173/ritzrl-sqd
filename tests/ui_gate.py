"""Headless browser gate for the static site. Fails (exit 1) unless every page:
- loads with zero console errors, zero page errors and zero failed requests,
- draws its charts (SVG paths with real geometry),
- and, on the results page, renders a WebGL canvas larger than 400x300 whose pixels are not uniform.
Saves a full-page screenshot of the results page."""
import argparse, functools, http.server, io, sys, threading
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def serve(root):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    h.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def check_page(page, url, problems):
    """Listeners stay attached, so errors raised later by interactions are caught too."""
    errs, fails = [], []
    problems.append(lambda: [f"{url}: console error: {e}" for e in errs] + [f"{url}: failed request: {f}" for f in fails])
    page.on("console", lambda m: m.type == "error" and errs.append(m.text))
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.on("requestfailed", lambda r: fails.append(f"{r.url} {r.failure}"))
    page.on("response", lambda r: r.status >= 400 and fails.append(f"{r.url} HTTP {r.status}"))
    page.goto(url, wait_until="networkidle")
    page.wait_for_timeout(1500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="docs")
    ap.add_argument("--shot", default="tests/ui_snapshot.png")
    ap.add_argument("--chrome", default=None, help="path to a Chromium binary (optional)")
    a = ap.parse_args()
    srv = serve(a.root)
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    problems = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=ARGS, executable_path=a.chrome)
        page = b.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        check_page(page, base, problems)
        # charts
        for sel in ["#pes", "#err", "#race"]:
            n = page.eval_on_selector_all(f"{sel} svg path", "ps => ps.filter(p => (p.getAttribute('d')||'').length > 40).length")
            if n < 2:
                problems.append(f"{sel}: only {n} drawn paths")
        # finding text must be filled from data
        t = page.inner_text("#finding")
        if "mHa" not in t:
            problems.append(f"#finding not filled: {t[:80]!r}")
        # readout table
        if page.eval_on_selector_all("#readout tr", "r => r.length") < 4:
            problems.append("#readout has fewer than 4 rows")
        # WebGL canvas
        box = page.locator("#mol canvas").bounding_box()
        if not box or box["width"] <= 400 or box["height"] <= 300:
            problems.append(f"#mol canvas too small or missing: {box}")
        else:
            img = np.asarray(Image.open(io.BytesIO(page.locator("#mol canvas").screenshot())).convert("RGB")).astype(float)
            if img.std() < 3 or len(np.unique(img.reshape(-1, 3), axis=0)) < 50:
                problems.append(f"#mol canvas looks blank (std {img.std():.2f})")
        # scrubbing changes the bond length
        before = page.inner_text("#mol-title")
        pes = page.locator("#pes svg").bounding_box()
        page.mouse.move(pes["x"] + pes["width"] * 0.2, pes["y"] + pes["height"] / 2)
        page.mouse.down(); page.mouse.up()
        page.wait_for_timeout(300)
        if page.inner_text("#mol-title") == before:
            problems.append("clicking the energy curve did not change the bond length")
        # noise pills switch data
        f0 = page.inner_text("#finding")
        page.locator("#noise-pills .pill").first.click()
        page.wait_for_timeout(200)
        if page.inner_text("#finding") == f0:
            problems.append("noise pill did not change the finding")
        page.locator("#noise-pills .pill").last.click()
        page.mouse.move(5, 5)
        page.wait_for_timeout(600)
        page.screenshot(path=a.shot, full_page=True)
        # benchmarks page: Pareto lines, filled finding, per-bond dots
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        check_page(pg, base + "benchmarks/", problems)
        n = pg.eval_on_selector_all("#pareto svg path", "ps => ps.filter(p => (p.getAttribute('d')||'').length > 10).length")
        if n < 3 and "No cost data" not in pg.inner_text("#pareto"):
            problems.append(f"#pareto: only {n} drawn paths")
        if "mHa" not in pg.inner_text("#finding"):
            problems.append("benchmarks #finding not filled")
        if pg.eval_on_selector_all("#perbond svg circle", "c => c.length") < 5:
            problems.append("#perbond has fewer than 5 points")
        pg.screenshot(path=a.shot.replace(".png", "_benchmarks.png"), full_page=True)
        pg.close()
        # impact page: cited facts present
        pg = b.new_page()
        check_page(pg, base + "impact/", problems)
        if pg.eval_on_selector_all(".fact .src a[href*='arxiv.org/abs/']", "a => a.length") < 4:
            problems.append("impact: fewer than 4 cited facts")
        pg.close()
        # paper page, once it exists
        pg = b.new_page()
        if pg.request.get(base + "paper/").status == 200:
            check_page(pg, base + "paper/", problems)
        pg.close()
        b.close()
    srv.shutdown()
    problems = [y for x in problems for y in (x() if callable(x) else [x])]
    if problems:
        print("UI GATE FAILED")
        for x in problems:
            print(" -", x)
        sys.exit(1)
    print("UI GATE PASSED; screenshot at", a.shot)


if __name__ == "__main__":
    main()
