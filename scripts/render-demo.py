"""Render docs/demo.gif from real command output.

Runs the ClauseCite pipeline on the three sample contracts bundled for the tests, in a
scratch directory, and draws a terminal session that types each command and shows what
it printed. Nothing in the GIF is written by hand. No API calls are made.

    python scripts/render-demo.py        (needs Pillow and the DejaVu Sans Mono font)
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
COMMANDS = [
    ["clausecite", "data", "--zip", "CUAD_mini.zip"],
    ["clausecite", "estimate", "--models", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    ["clausecite", "run", "--models", "keyword-baseline"],
    ["clausecite", "report"],
]
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SIZE, COLS, ROWS = 15, 104, 36
BG, FG, DIM, ACCENT, GREEN, RED, BAR = "#0f172a", "#e2e8f0", "#94a3b8", "#38bdf8", "#4ade80", "#f87171", "#1e293b"


def shell_quote(arg: str) -> str:
    return f"'{arg}'" if any(c in arg for c in ' {}"[]') else arg


def colour(line: str) -> str:
    s = line.lstrip()
    if s.startswith("$"):
        return GREEN
    if s.startswith(("{", "[", "Full tables", "Output assumed", "Reading")):
        return DIM
    if s.startswith(("model", "-")):
        return ACCENT
    return FG


def main() -> None:
    font = ImageFont.truetype(FONT_PATH, SIZE)
    bold = ImageFont.truetype(BOLD_PATH, SIZE)
    cw = int(font.getlength("M"))
    lh = SIZE + 6
    pad, bar = 18, 34
    width, height = pad * 2 + cw * COLS, bar + pad * 2 + lh * ROWS

    screen: list[str] = []
    frames: list[tuple[Image.Image, int]] = []

    def draw(hold_ms: int) -> None:
        img = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, width, bar], fill=BAR)
        for i, c in enumerate(["#ef4444", "#f59e0b", "#22c55e"]):
            d.ellipse([14 + i * 20, 11, 26 + i * 20, 23], fill=c)
        title = "clausecite  (sample contracts bundled with the tests)"
        d.text(((width - bold.getlength(title)) / 2, 8), title, font=bold, fill=DIM)
        for i, line in enumerate(screen[-ROWS:]):
            d.text((pad, bar + pad + i * lh), line, font=bold if line.startswith("$") else font, fill=colour(line))
        frames.append((img, hold_ms))

    def put(text: str) -> None:
        for raw in text.splitlines() or [""]:
            line = raw if len(raw) <= COLS else raw[: COLS - 1] + "…"
            screen.append(line)

    work = Path(tempfile.mkdtemp())
    shutil.copytree(ROOT / "configs", work / "configs")
    shutil.copy(ROOT / "tests" / "fixtures" / "CUAD_mini.zip", work)
    for n, cmd in enumerate(COMMANDS):
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # keep progress and results in order
        res = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True, env=env)
        out = res.stdout.rstrip()
        typed = "$ " + " ".join(shell_quote(a) for a in cmd)
        screen.append("$ ")
        step = 3
        for i in range(2, len(typed) + 1, step):
            screen[-1] = typed[:i]
            draw(35)
        screen[-1] = typed
        draw(450)
        put(out)
        draw(4500 if n == len(COMMANDS) - 1 else 2600)
        screen.append("")

    out_path = ROOT / "docs" / "demo.gif"
    out_path.parent.mkdir(exist_ok=True)
    images = [f.convert("P", palette=Image.ADAPTIVE, colors=32) for f, _ in frames]
    images[0].save(out_path, save_all=True, append_images=images[1:], duration=[ms for _, ms in frames], loop=0, optimize=True)
    print(f"wrote {out_path} ({len(frames)} frames, {out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
