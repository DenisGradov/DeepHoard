#!/usr/bin/env python3
"""Makes the pictures of the site from the program's own ones (docs/*.png, deephoard/logo.png, icon). Needs Pillow.

    python web/tools/make_images.py

Run it again when a screenshot or the logo changes, and commit the result (web/static/). The build itself
(web/build.py) does not need Pillow.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "web" / "static" / "assets" / "img"
OUT.mkdir(parents=True, exist_ok=True)


def webp(src: Path, name: str, width: int | None = None, quality: int = 82) -> None:
    im = Image.open(src)
    im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(OUT / f"{name}.webp", "WEBP", quality=quality, method=6)


for lang in ("uk", "en"):
    for shot in ("home", "finds"):
        webp(REPO / "docs" / f"{shot}.{lang}.png", f"{shot}.{lang}")
        webp(REPO / "docs" / f"{shot}.{lang}.png", f"{shot}.{lang}-900", 900)
webp(REPO / "docs" / "video1.uk.png", "video1", 360)
webp(REPO / "docs" / "video2.uk.png", "video2", 360)
webp(REPO / "deephoard" / "logo.png", "logo", 426, 90)

# icons: the largest picture inside the Mac icon, else the 256 px one
try:
    icon = Image.open(REPO / "deephoard" / "icon.icns")
    icon.load()
except Exception:
    icon = Image.open(REPO / "deephoard" / "icon.png")
icon = icon.convert("RGBA")
for size in (180, 192, 512):
    icon.resize((size, size), Image.LANCZOS).save(OUT / f"icon-{size}.png", optimize=True)
(REPO / "web" / "static" / "favicon.ico").write_bytes((REPO / "deephoard" / "icon.ico").read_bytes())


def font(names: tuple[str, ...], size: int):
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


# the picture for links shared in messengers and social networks, 1200 x 630
og = Image.new("RGB", (1200, 630), "#f4efe5")
logo = Image.open(REPO / "deephoard" / "logo.png").convert("RGBA")
logo = logo.resize((760, round(logo.height * 760 / logo.width)), Image.LANCZOS)
og.paste(logo, ((1200 - logo.width) // 2, 150), logo)
d = ImageDraw.Draw(og)
serif = font(("georgia.ttf", "Georgia.ttf", "DejaVuSerif.ttf"), 46)
sans = font(("segoeui.ttf", "DejaVuSans.ttf"), 30)
d.text((600, 410), "Surname search in handwritten parish registers", font=serif, fill="#201b15", anchor="mm")
d.text((600, 480), "Free and open source · runs on your own computer", font=sans, fill="#51483e", anchor="mm")
d.rectangle((0, 610, 1200, 630), fill="#8b2e1e")
og.save(OUT / "og.png", optimize=True)

for p in sorted(OUT.iterdir()):
    print(f"{p.stat().st_size / 1024:7.0f} KB  {p.name}")
