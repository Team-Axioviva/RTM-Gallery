import os

import numpy as np
from PIL import Image

import real_time_manim  # noqa: F401  (must be first)
from real_time_manim.frames import FrameServer

from scene import DoublePendulum

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "qa_stills")
os.makedirs(OUT, exist_ok=True)

srv = FrameServer(DoublePendulum)
for t in (16.0, 21.0, 26.0):
    p = os.path.join(OUT, "m%05.2f.png" % t)
    srv.save_frame(t, p)
srv.close()

W, H = 1920, 1080
for t in (16.0, 21.0, 26.0):
    a = np.asarray(Image.open(os.path.join(OUT, "m%05.2f.png" % t)).convert("RGB"),
                   dtype=np.float64) / 255.0
    print(f"===== t={t} panel map (1 char = 12x27 px) =====")
    x0, x1 = int(960 + 2.8 * 135), int(960 + 6.9 * 135)
    y1, y0 = int(540 - 2.6 * 135), int(540 + 2.6 * 135)
    for row in range(0, y0 - y1, 27):
        line = []
        for col in range(0, x1 - x0, 12):
            cell = a[y1 + row:y1 + row + 27, x0 + col:x0 + col + 12]
            r, g, b = cell[..., 0].mean(), cell[..., 1].mean(), cell[..., 2].mean()
            mx = cell.max(axis=2).max()
            if mx < 0.12:
                line.append(".")
            elif r > 0.75 and g > 0.75 and b > 0.6:
                line.append("I")   # ink
            elif r > 0.7 and 0.5 < g < 0.95 and b < 0.6:
                line.append("G")   # gold
            elif g > 0.6 and b > 0.6 and r < 0.6:
                line.append("C")   # cyan
            elif r < 0.7 and g > 0.4 and b > 0.5:
                line.append("d")   # dim
            else:
                line.append("o")
        print("".join(line))
    print()
