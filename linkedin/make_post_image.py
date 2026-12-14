"""Builds linkedin/post_image.png (1200x1200) from the real test-scan tiles in site/img/."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "site" / "img"
OUT = ROOT / "linkedin" / "post_image.png"


def font(names, size):
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


BOLD = ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]
REG = ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]

W = H = 1200
bg, ink, muted = (8, 9, 11), (245, 246, 248), (170, 175, 184)
hit, miss, fa = (255, 212, 0), (26, 217, 115), (255, 56, 80)

im = Image.new("RGB", (W, H), bg)
d = ImageDraw.Draw(im)
M = 60

d.text((M, 52), "A U-Net that finds tumors in brain MRI", font=font(BOLD, 54), fill=ink)
d.text((M, 122), "Scored with Dice, because 99% accuracy can mean it finds nothing",
       font=font(REG, 30), fill=muted)

# 2 x 2 scans: worst miss, small tumor, large tumor, best
tiles = ["scan1.png", "scan2.png", "scan5.png", "scan6.png"]
caps = ["tiny tumor: missed", "small tumor: Dice 0.66", "large tumor: Dice 0.91", "large tumor: Dice 0.96"]
gap, top = 16, 190
size = (W - 2 * M - gap) // 2 - 130
x0 = M
fcap = font(REG, 24)
for i, (t, c) in enumerate(zip(tiles, caps)):
    r, col = divmod(i, 2)
    x = x0 + col * (size + gap)
    y = top + r * (size + 46 + gap)
    im.paste(Image.open(IMG / t).convert("RGB").resize((size, size), Image.LANCZOS), (x, y))
    d.text((x, y + size + 8), c, font=fcap, fill=muted)

# numbers column on the right
nx = x0 + 2 * size + gap + 50
big, lab = font(BOLD, 66), font(REG, 24)
stats = [("0.84", "test Dice"), ("89.8%", "scans classified right"), ("86%", "tumor scans caught"),
         ("91%", "healthy scans cleared")]
y = top
for v, l in stats:
    d.text((nx, y), v, font=big, fill=hit if v == "0.84" else ink)
    d.text((nx, y + 74), l, font=lab, fill=muted)
    y += 172

# legend and footer
ly = y + 10
for c, t in [(hit, "tumor found"), (miss, "tumor missed"), (fa, "false alarm")]:
    d.rectangle([nx, ly + 6, nx + 20, ly + 26], fill=c)
    d.text((nx + 32, ly), t, font=font(REG, 26), fill=ink)
    ly += 42
d.text((M, H - 70), "Test set: 400 scans from 11 patients the model never saw  ·  PyTorch  ·  LGG MRI dataset (Buda et al., 2019)",
       font=font(REG, 22), fill=muted)

im.save(OUT, optimize=True)
print("saved", OUT, im.size)
