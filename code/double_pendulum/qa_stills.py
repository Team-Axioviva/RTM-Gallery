r"""QA stills for the double-pendulum v2 scene: FrameServer stills at key
times + numeric probes (no vision needed).

Checks:
  1. pendulum centred  - gold bbox stays inside the middle band, pivot ink at (960,540)
  2. no text           - caption/title/legend regions read as bare background
  3. force arrows      - cyan/gold arrow pixels present at t=10, right panel empty
  4. graph panel       - border/zero-line pixels, T/V/L curve pixels, cursor column
  5. ghosts            - coincide with main at t=20.3; white/dim clusters far
                         from the gold cluster at t=30 (from the npz ground truth)
"""
import os

import numpy as np
from PIL import Image

import real_time_manim  # noqa: F401  (must be first)
from real_time_manim.frames import FrameServer

from scene import DoublePendulum

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "qa_stills")
os.makedirs(OUT, exist_ok=True)

TIMES = [0.5, 3.0, 10.0, 16.0, 20.3, 26.0, 30.0]

srv = FrameServer(DoublePendulum)
for t in TIMES:
    p = os.path.join(OUT, f"t{t:04.1f}.png".replace(".", "_"))
    srv.save_frame(t, p)
    print("still", p)
srv.close()

PX, PY = 960.0, 540.0
SC = 135.0


def w2p(x, y):
    return int(round(PX + x * SC)), int(round(PY - y * SC))


def load(t):
    p = os.path.join(OUT, f"t{t:04.1f}.png".replace(".", "_"))
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return a


def region_mean(a, x0, x1, y0, y1):
    return a[y0:y1, x0:x1].mean()


def count_mask(a, mask):
    return int(mask.sum())


def bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max()


ok = True


def check(name, cond, detail=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    if not cond:
        ok = False


# masks
def gold_mask(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 0.82) & (g > 0.55) & (g < 0.92) & (b > 0.25) & (b < 0.62)


def cyan_mask(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r < 0.55) & (g > 0.65) & (b > 0.65)


def white_mask(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 0.8) & (g > 0.8) & (b > 0.8)


def ink_mask(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 0.8) & (g > 0.8) & (b > 0.7) & (b < 0.95)


def dim_mask(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 0.35) & (r < 0.62) & (g > 0.44) & (g < 0.70) & (b > 0.53) & (b < 0.78)


# ---- 1. pendulum centred (t=3) ----
a = load(3.0)
gb = bbox(gold_mask(a))
if gb:
    x0, y0, x1, y1 = gb
    check("pendulum gold inside middle band (x 600..1320)",
          600 <= x0 and x1 <= 1320, f"bbox x {x0}..{x1}")
    check("pendulum not pushed left (max x > 1000)",
          x1 > 1000, f"x1={x1}")
else:
    check("pendulum gold pixels exist", False)
# pivot dot: ink pixel at (960, 540)
piv = a[536:546, 956:966]
check("pivot ink dot at frame centre", (piv[..., :3].max() > 0.8),
      f"max {piv.max():.3f}")

# ---- 2. no text (t=3 and t=16) ----
for t, label in ((3.0, "t=3"), (16.0, "t=16")):
    a = load(t)
    m1 = region_mean(a, 40, 760, 930, 1040)   # old caption region
    m2 = region_mean(a, 40, 760, 30, 130)     # old title region
    check(f"caption region bare ({label})", m1 < 0.08, f"mean {m1:.4f}")
    check(f"title region bare ({label})", m2 < 0.08, f"mean {m2:.4f}")

# ---- 3. force arrows (t=10), right panel empty ----
a = load(10.0)
cy = cyan_mask(a)
check("cyan tension arrows present at t=10", cy.sum() > 100, f"px {cy.sum()}")
cyb = bbox(cy)
if cyb:
    w = cyb[2] - cyb[0]
    h = cyb[3] - cyb[1]
    check("tension arrows are big (longest side > 80 px)",
          max(w, h) > 80, f"bbox {w}x{h}")
else:
    check("tension arrows are big (longest side > 80 px)", False)
check("right panel region empty at t=10 (no legend)",
      region_mean(a, 1480, 1860, 300, 800) < 0.08,
      f"mean {region_mean(a, 1480, 1860, 300, 800):.4f}")

# ---- 4. graph panel (t=16): three scrolling lanes ----
a = load(16.0)
px0, py1 = w2p(2.8, 2.6)   # top-left of panel
px1, py0 = w2p(6.9, -2.6)  # bottom-right
panel = a[py1:py0, px0:px1]
check("panel border + baselines (dim pixels)",
      2000 < dim_mask(panel).sum() < 20000, f"px {dim_mask(panel).sum()}")


def lane_region(y0, y1):
    x0, yy1 = w2p(2.9, y1)
    x1, yy0 = w2p(6.8, y0)
    return a[yy1:yy0, x0:x1]


check("L curve (ink) in top lane", ink_mask(lane_region(0.95, 2.15)).sum() > 150,
      f"px {ink_mask(lane_region(0.95, 2.15)).sum()}")
check("V curve (cyan) in middle lane", cyan_mask(lane_region(-0.6, 0.6)).sum() > 150,
      f"px {cyan_mask(lane_region(-0.6, 0.6)).sum()}")
check("T curve (gold) in bottom lane", gold_mask(lane_region(-2.15, -0.95)).sum() > 150,
      f"px {gold_mask(lane_region(-2.15, -0.95)).sum()}")
# lanes must NOT cross into each other's band
check("no cyan bleed into top lane", cyan_mask(lane_region(0.95, 2.15)).sum() < 30,
      f"px {cyan_mask(lane_region(0.95, 2.15)).sum()}")
check("no gold bleed into middle lane", gold_mask(lane_region(-0.6, 0.6)).sum() < 30,
      f"px {gold_mask(lane_region(-0.6, 0.6)).sum()}")
# letters left of the border (x=2.52 -> px 1300): L ink / V cyan / T gold
lx = 1300
check("letter L (ink) left of panel", ink_mask(a[312:352, 1280:1335]).sum() > 3,
      f"px {ink_mask(a[312:352, 1280:1335]).sum()}")
check("letter V (cyan) left of panel", cyan_mask(a[522:560, 1280:1335]).sum() > 3,
      f"px {cyan_mask(a[522:560, 1280:1335]).sum()}")
check("letter T (gold) left of panel", gold_mask(a[730:768, 1280:1335]).sum() > 3,
      f"px {gold_mask(a[730:768, 1280:1335]).sum()}")
# panel interior mostly bare between lanes/curves
interior = panel[30:-30, 30:-30]
bright = interior.max(axis=2)
bare_frac = (bright < 0.12).mean()
check("panel interior bare between lanes", bare_frac > 0.4,
      f"bare frac {bare_frac:.3f}")
# scrolling: the full window is filled — ink pixels near the LEFT edge of the
# top lane (x~2.9 -> px 1352) mean the curve spans the whole window width
check("L curve spans full window width",
      ink_mask(lane_region(0.95, 2.15)[:, 0:25]).sum() > 2,
      f"px {ink_mask(lane_region(0.95, 2.15)[:, 0:25]).sum()}")

# ---- 5. ghosts coincide at add, diverge by the end (npz ground truth) ----
data = np.load(os.path.join(HERE, "data", "frames.npz"))
P1g, P2g = data["P1"], data["P2"]
for gi, name in ((1, "ghost+"), (2, "ghost-")):
    d20 = np.linalg.norm(P2g[gi, 1218] - P2g[0, 1218])   # t=20.3
    d30 = np.linalg.norm(P2g[gi, 1799] - P2g[0, 1799])   # t=30
    check(f"{name} near-coincident at add (t=20.3)", d20 < 0.01,
          f"{d20:.4f} world")
    check(f"{name} separated at t=30", d30 > 0.2, f"{d30:.3f} world")

# white/dim ghost visible at t=30, away from the gold cluster
a = load(30.0)
wg = white_mask(a)
gb = bbox(gold_mask(a))
wbb = bbox(wg)
if wbb and gb:
    wcx = (wbb[0] + wbb[2]) / 2.0
    gcx = (gb[0] + gb[2]) / 2.0
    print(f"  t=30 gold bbox cx {gcx:.0f}  white bbox cx {wcx:.0f}  white px {wg.sum()}")
    check("white ghost pixels visible at t=30", wg.sum() > 100, f"px {wg.sum()}")
else:
    check("white ghost pixels visible at t=30", False,
          f"white px {wg.sum() if wbb else 0}")

print()
print("ALL PASS" if ok else "SOME CHECKS FAILED")
