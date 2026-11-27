import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
a = np.asarray(Image.open(os.path.join(HERE, "qa_stills", "m16.00.png"))
               .convert("RGB"), dtype=np.float64) / 255.0

# middle lane: world y in [-0.6, 0.6] -> py [459, 621], px [1338, 1891]
lane = a[459:621, 1338:1891]
r, g, b = lane[..., 0], lane[..., 1], lane[..., 2]
inkish = (r > 0.75) & (g > 0.75) & (b > 0.6)
cyanish = (r < 0.6) & (g > 0.6) & (b > 0.6)
print("middle lane: inkish px", inkish.sum(), " cyanish px", cyanish.sum(),
      " lane size", lane.shape[0] * lane.shape[1])
# spatial histogram 18 x 12 cells
print("inkish density map (18 cols x 12 rows, 0-9):")
for iy in range(12):
    row = ""
    for ix in range(18):
        cell = inkish[iy * 13:(iy + 1) * 13, ix * 30:(ix + 1) * 30]
        row += str(min(9, int(round(cell.mean() * 10))))
    print(row)
print("cyanish density map:")
for iy in range(12):
    row = ""
    for ix in range(18):
        cell = cyanish[iy * 13:(iy + 1) * 13, ix * 30:(ix + 1) * 30]
        row += str(min(9, int(round(cell.mean() * 10))))
    print(row)
# raw colors of a few points inside the "solid" region (first inkish block)
ys, xs = np.nonzero(inkish)
print("inkish bbox:", xs.min(), ys.min(), xs.max(), ys.max())
for (y, x) in ((ys[len(ys) // 2], xs[len(xs) // 2]),
               (ys.min(), xs.min()), (ys.max(), xs.max())):
    print(f"  px({1338+x},{459+y}) rgb = {a[459+y, 1338+x].round(3)}")
