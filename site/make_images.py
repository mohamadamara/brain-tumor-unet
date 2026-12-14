"""Renders the test-set scan tiles used on the project page (site/img/*.png)."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import BrainMRIDataset, load_npz, patient_split  # noqa: E402
from src.metrics import per_slice_dice  # noqa: E402
from src.model import UNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "img"
OUT.mkdir(parents=True, exist_ok=True)

ck = torch.load(ROOT / "checkpoints/best.pt", map_location="cpu")
model = UNet(base=ck["base"]); model.load_state_dict(ck["model"]); model.eval()
images, masks, patients = load_npz(ROOT / "data/lgg_128.npz")
_, _, te = patient_split(patients, seed=ck.get("seed", 42))
with torch.no_grad():
    pred = torch.cat([(torch.sigmoid(model(x)) > 0.5) for x, _ in DataLoader(BrainMRIDataset(images, masks, te), batch_size=32)])[:, 0].numpy()
true = masks[te].astype(bool)
sd = per_slice_dice(torch.from_numpy(pred).unsqueeze(1), torch.from_numpy(true).unsqueeze(1)).numpy()
has = true.reshape(len(true), -1).any(1)
p_has = pred.reshape(len(pred), -1).any(1)

tumor = np.where(has)[0]
order = tumor[np.argsort(sd[tumor])]
picks = list(order[np.linspace(0, len(order) - 1, 6).astype(int)])
brain = (images[te][:, 1] > 40).reshape(len(te), -1).mean(1)       # how much brain is in the slice
cleared = np.where(~has & ~p_has)[0]
cleared = cleared[np.argsort(-brain[cleared])]                     # a full, mid-brain healthy slice
alarm = np.where(~has & p_has)[0]
fa_px = pred[alarm].reshape(len(alarm), -1).sum(1)
print("false alarms:", len(alarm), "pixel sizes:", sorted(fa_px.tolist()), file=sys.stderr)
print("brain fraction of false-alarm slices:", np.round(brain[alarm], 2).tolist(), file=sys.stderr)
alarm = alarm[np.argsort(fa_px)]
extra = [cleared[0], alarm[len(alarm) // 2]]                       # a typical (median) false alarm

S = 256
tiles = []
for n, k in enumerate(picks + extra):
    flair = images[te[k]][1].astype(np.float32) / 255
    g = np.asarray(Image.fromarray((flair * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)) / 255
    t = np.asarray(Image.fromarray(true[k].astype(np.uint8) * 255).resize((S, S), Image.NEAREST)) > 0
    p = np.asarray(Image.fromarray(pred[k].astype(np.uint8) * 255).resize((S, S), Image.NEAREST)) > 0
    rgb = np.stack([g] * 3, -1)
    for m, c in [(t & p, (1.0, 0.83, 0.0)), (t & ~p, (0.10, 0.85, 0.45)), (p & ~t, (1.0, 0.22, 0.30))]:
        rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(c)
    name = f"scan{n + 1}.png"
    Image.fromarray((rgb * 255).astype(np.uint8)).save(OUT / name, optimize=True)
    kind = "tumor" if has[k] else ("cleared" if not p_has[k] else "false alarm")
    tiles.append({"file": name, "kind": kind, "dice": round(float(sd[k]), 2),
                  "tumor_pct": round(float(true[k].mean() * 100), 2), "patient": str(patients[te[k]])})
print(json.dumps(tiles, indent=1))
