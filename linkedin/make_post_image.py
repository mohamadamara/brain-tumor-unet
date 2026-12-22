"""Builds linkedin/post_image.png (1200x1200): the improved model on real test scans, with the scores
saved by predict_best.py. Needs the dataset and both trained models."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from predict_best import segment  # noqa: E402
from src.data import load_npz, patient_split  # noqa: E402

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

# 2 x 2 scans, picked by rank over all tumor slices: worst, 20th, 80th percentile, best
images, masks, patients = load_npz(ROOT / "data/lgg_128.npz")
_, _, te = patient_split(patients, seed=42)
flair, true = images[te][:, 1], masks[te].astype(bool)
pred = segment(images[te], patients[te])
has = np.where(true.any((1, 2)))[0]
sd = np.array([2 * (pred[i] & true[i]).sum() / (pred[i].sum() + true[i].sum()) for i in has])
picks = has[np.argsort(sd)][np.linspace(0, len(has) - 1, 6).astype(int)][[0, 1, 4, 5]]
caps = []
for i in picks:
    dice = 2 * (pred[i] & true[i]).sum() / (pred[i].sum() + true[i].sum())
    caps.append("small tumor: missed" if not pred[i].any() else f"Dice {dice:.2f}")
    print("tumor pixels", int(true[i].sum()), "|", caps[-1])


def tile(i, s):
    up = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((s, s), Image.NEAREST)) > 0  # noqa: E731
    g = np.asarray(Image.fromarray(flair[i]).resize((s, s), Image.LANCZOS)).astype(float)
    rgb, t, p = np.stack([g] * 3, -1), up(true[i]), up(pred[i])
    for m, c in [(t & p, hit), (t & ~p, miss), (p & ~t, fa)]:
        rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(c)
    return Image.fromarray(rgb.astype(np.uint8))


gap, top = 16, 190
size = (W - 2 * M - gap) // 2 - 130
x0 = M
fcap = font(REG, 24)
for i, (k, c) in enumerate(zip(picks, caps)):
    r, col = divmod(i, 2)
    x = x0 + col * (size + gap)
    y = top + r * (size + 46 + gap)
    im.paste(tile(k, size), (x, y))
    d.text((x, y + size + 8), c, font=fcap, fill=muted)

# numbers column on the right
nx = x0 + 2 * size + gap + 50
big, lab = font(BOLD, 66), font(REG, 24)
r = json.loads((ROOT / "runs/test_results.json").read_text())["improved"]
n_t, n_h = r["caught"] + r["missed"], r["cleared"] + r["false_alarms"]
right = 1e-9 + (r["caught"] + r["cleared"]) / (n_t + n_h)  # 1e-9: round 96.25 up, as in the README
stats = [(f"{r['dice']:.2f}", "test Dice"),
         (f"{right:.1%}", "scans classified right"),
         (f"{r['caught'] / n_t:.1%}", "tumor scans caught"), (f"{r['cleared'] / n_h:.1%}", "healthy scans cleared")]
y = top
for v, l in stats:
    d.text((nx, y), v, font=big, fill=hit if l == "test Dice" else ink)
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

# extra facts quoted in AGENT_BRIEF.md
print(f"pixel accuracy {(pred == true).mean():.2%}, always-empty {1 - true.mean():.2%}")
