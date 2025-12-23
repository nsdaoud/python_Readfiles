#!/usr/bin/env python3
"""
pptx_to_html5.py
Convert a .pptx into an HTML5 "slide deck" by exporting each slide to an image
(using LibreOffice headless), then generating an offline HTML5 viewer.

Requirements:
  - LibreOffice installed and available as `soffice` (recommended) or `libreoffice`
  - Python 3.8+

Works on macOS/Linux/Windows (as long as LibreOffice is installed and in PATH).

Example:
  python pptx_to_html5.py input.pptx --out deck
  python pptx_to_html5.py input.pptx --out deck --format svg
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple


def which_office() -> Optional[str]:
    """Find LibreOffice binary."""
    for exe in ("soffice", "libreoffice"):
        p = shutil.which(exe)
        if p:
            return p
    return None


def run(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Command failed:\n  {}\n\nSTDOUT:\n{}\n\nSTDERR:\n{}".format(
                " ".join(cmd), proc.stdout.strip(), proc.stderr.strip()
            )
        )


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def export_slides(office_bin: str, pptx: Path, outdir: Path, fmt: str) -> List[Path]:
    """Export slides via LibreOffice conversion."""
    outdir.mkdir(parents=True, exist_ok=True)

    # LibreOffice conversion:
    #   soffice --headless --nologo --nofirststartwizard --convert-to png --outdir outdir pptx
    # Notes:
    # - For some formats, LO writes `filename.png` for single-page docs; for PPTX it writes slide images.
    cmd = [
        office_bin,
        "--headless",
        "--nologo",
        "--nofirststartwizard",
        "--convert-to",
        fmt,
        "--outdir",
        str(outdir),
        str(pptx),
    ]
    run(cmd)

    exported = sorted(list(outdir.glob(f"*.{fmt}")), key=lambda p: natural_key(p.name))
    if not exported:
        # Some LO builds output uppercase extensions, try any
        exported = sorted(list(outdir.glob("*.*")), key=lambda p: natural_key(p.name))
        exported = [p for p in exported if p.suffix.lower() == f".{fmt.lower()}"]

    if not exported:
        raise FileNotFoundError(
            f"No slides were exported. Expected '*.{fmt}' in {outdir}.\n"
            "Make sure LibreOffice can open the PPTX and that conversion succeeded."
        )
    return exported


def normalize_filenames(files: List[Path], fmt: str, outdir: Path) -> List[Path]:
    """Rename exported slide files to slide_001.<fmt>, slide_002.<fmt>, ... in order."""
    normalized = []
    for i, f in enumerate(files, start=1):
        new_name = outdir / f"slide_{i:03d}.{fmt}"
        if f.resolve() != new_name.resolve():
            # Avoid collisions: move through a temp name
            tmp = outdir / (new_name.stem + f".tmp{fmt}")
            if tmp.exists():
                tmp.unlink()
            f.rename(tmp)
            if new_name.exists():
                new_name.unlink()
            tmp.rename(new_name)
        normalized.append(new_name)
    return normalized


def write_viewer(outdir: Path, slides: List[Path], title: str) -> None:
    """Generate an offline HTML5 viewer (index.html + viewer.js + style.css)."""
    # Paths relative to index.html
    slide_names = [p.name for p in slides]

    (outdir / "assets").mkdir(exist_ok=True)

    style_css = r"""
:root{
  --bg: #0b0c10;
  --fg: #ffffff;
  --muted: rgba(255,255,255,0.75);
  --shadow: 0 10px 30px rgba(0,0,0,0.45);
}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{
  background:var(--bg);
  color:var(--fg);
  font-family: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji","Segoe UI Emoji";
  overflow:hidden;
}
#app{height:100%;display:flex;flex-direction:column}
header{
  display:flex;align-items:center;justify-content:space-between;
  padding:10px 14px;
  border-bottom: 1px solid rgba(255,255,255,0.08);
  background: rgba(255,255,255,0.02);
}
header .title{font-weight:600;font-size:14px;letter-spacing:.2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:60vw}
header .controls{display:flex;gap:8px;align-items:center}
button{
  appearance:none;border:1px solid rgba(255,255,255,0.12);
  background: rgba(255,255,255,0.06);
  color:var(--fg);
  border-radius:10px;
  padding:8px 10px;
  font-size:13px;
  cursor:pointer;
}
button:hover{background: rgba(255,255,255,0.10)}
button:active{transform: translateY(1px)}
main{
  position:relative;
  flex:1;
  display:flex;
  align-items:center;
  justify-content:center;
  padding:16px;
}
#slideWrap{
  position:relative;
  width: min(96vw, 1400px);
  height: min(88vh, 820px);
  display:flex;
  align-items:center;
  justify-content:center;
}
#slide{
  max-width:100%;
  max-height:100%;
  width:auto;
  height:auto;
  border-radius:14px;
  box-shadow: var(--shadow);
  background: #111;
}
#hud{
  position:absolute;
  left:14px;
  bottom:14px;
  padding:6px 10px;
  border-radius:999px;
  font-size:12px;
  background: rgba(0,0,0,0.45);
  border: 1px solid rgba(255,255,255,0.10);
  color: var(--muted);
  user-select:none;
}
#help{
  position:absolute;
  right:14px;
  bottom:14px;
  padding:6px 10px;
  border-radius:999px;
  font-size:12px;
  background: rgba(0,0,0,0.45);
  border: 1px solid rgba(255,255,255,0.10);
  color: var(--muted);
  user-select:none;
}
a{color:inherit}
    """.strip()

    viewer_js = r"""
/* Offline HTML5 slide viewer */
(() => {
  const slides = window.__SLIDES__ || [];
  const title = window.__TITLE__ || "Slide deck";
  const img = document.getElementById("slide");
  const hud = document.getElementById("hud");
  const t = document.getElementById("docTitle");
  const btnPrev = document.getElementById("prev");
  const btnNext = document.getElementById("next");
  const btnFs = document.getElementById("fs");

  let idx = 0;

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function render() {
    idx = clamp(idx, 0, slides.length - 1);
    const name = slides[idx];
    img.src = name;
    hud.textContent = `Slide ${idx + 1} / ${slides.length}`;
    t.textContent = title;
    btnPrev.disabled = (idx === 0);
    btnNext.disabled = (idx === slides.length - 1);

    // update URL hash for deep-linking
    location.hash = `#${idx + 1}`;
  }

  function go(delta) {
    idx += delta;
    render();
  }

  function setFromHash() {
    const m = (location.hash || "").match(/^#(\d+)$/);
    if (m) idx = parseInt(m[1], 10) - 1;
    render();
  }

  function toggleFullscreen() {
    const el = document.documentElement;
    if (!document.fullscreenElement) el.requestFullscreen?.();
    else document.exitFullscreen?.();
  }

  // Events
  btnPrev.addEventListener("click", () => go(-1));
  btnNext.addEventListener("click", () => go(1));
  btnFs.addEventListener("click", toggleFullscreen);

  window.addEventListener("keydown", (e) => {
    if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(1); }
    if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); go(-1); }
    if (e.key.toLowerCase() === "f") { e.preventDefault(); toggleFullscreen(); }
    if (e.key.toLowerCase() === "g") {
      const v = prompt("Go to slide #:", String(idx + 1));
      if (!v) return;
      const n = parseInt(v, 10);
      if (!Number.isFinite(n)) return;
      idx = n - 1;
      render();
    }
  });

  window.addEventListener("hashchange", setFromHash);

  // Basic click navigation
  document.getElementById("slideWrap").addEventListener("click", (e) => {
    const x = e.clientX / window.innerWidth;
    if (x < 0.5) go(-1); else go(1);
  });

  // Init
  setFromHash();
})();
    """.strip()

    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html_escape(title)}</title>
  <link rel="stylesheet" href="style.css" />
</head>
<body>
  <div id="app">
    <header>
      <div class="title" id="docTitle">{html_escape(title)}</div>
      <div class="controls">
        <button id="prev" type="button" aria-label="Previous slide">◀ Prev</button>
        <button id="next" type="button" aria-label="Next slide">Next ▶</button>
        <button id="fs" type="button" aria-label="Toggle fullscreen">⛶ Fullscreen</button>
      </div>
    </header>
    <main>
      <div id="slideWrap" aria-label="Slide viewer">
        <img id="slide" alt="Slide image" />
        <div id="hud"></div>
        <div id="help">Keys: ←/→, PgUp/PgDn, Space, F(fullscreen), G(go to)</div>
      </div>
    </main>
  </div>

  <script>
    window.__TITLE__ = {json_string(title)};
    window.__SLIDES__ = {json_array(slide_names)};
  </script>
  <script src="viewer.js"></script>
</body>
</html>
"""

    (outdir / "style.css").write_text(style_css, encoding="utf-8")
    (outdir / "viewer.js").write_text(viewer_js, encoding="utf-8")
    (outdir / "index.html").write_text(index_html, encoding="utf-8")


def html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def json_string(s: str) -> str:
    import json
    return json.dumps(s, ensure_ascii=False)


def json_array(a) -> str:
    import json
    return json.dumps(a, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert PPTX to an offline HTML5 slide deck (images + viewer).")
    ap.add_argument("pptx", type=Path, help="Path to the input .pptx file")
    ap.add_argument("--out", type=Path, default=Path("deck"), help="Output folder (default: ./deck)")
    ap.add_argument("--format", choices=["png", "svg", "jpg"], default="png",
                    help="Export format for slides (default: png). svg looks sharp but can be heavy.")
    ap.add_argument("--title", default=None, help="Optional deck title (default: PPTX filename)")
    args = ap.parse_args()

    pptx = args.pptx.expanduser().resolve()
    if not pptx.exists():
        print(f"ERROR: PPTX not found: {pptx}", file=sys.stderr)
        return 2
    if pptx.suffix.lower() != ".pptx":
        print("WARNING: input does not end with .pptx; LibreOffice may still handle it.", file=sys.stderr)

    outdir = args.out.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    office_bin = which_office()
    if not office_bin:
        print(
            "ERROR: LibreOffice not found. Install it and ensure `soffice` (or `libreoffice`) is in your PATH.\n"
            "  - Windows: install LibreOffice, then add its program folder to PATH\n"
            "  - macOS: install LibreOffice; you may need to symlink soffice into /usr/local/bin\n"
            "  - Linux: sudo apt install libreoffice\n",
            file=sys.stderr,
        )
        return 3

    # Export slides into a subfolder for tidiness
    slides_dir = outdir / "slides"
    slides_dir.mkdir(exist_ok=True)

    exported = export_slides(office_bin, pptx, slides_dir, args.format)
    slides = normalize_filenames(exported, args.format, slides_dir)

    title = args.title or pptx.stem
    write_viewer(outdir, slides=[p.relative_to(outdir) for p in slides], title=title)

    print(f"OK: Wrote HTML5 deck to: {outdir}")
    print(f"Open: {outdir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
