import os
import subprocess

import numpy as np
from PIL import Image

import real_time_manim  # noqa: F401  (must be first)
from real_time_manim.frames import FrameServer

from scene import DoublePendulum

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.expanduser("~/gallary/sample-video/double_pendulum.mp4")

TIMES = (3.0, 16.0, 20.3, 30.0)

srv = FrameServer(DoublePendulum)
for t in TIMES:
    st = os.path.join(HERE, "qa_stills", "t%05.2f.png" % t)
    srv.save_frame(t, st)
srv.close()

for t in TIMES:
    ex = os.path.join(HERE, "qa_stills", "vid_t%05.2f.png" % t)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t - 0.02),
                    "-i", VID, "-frames:v", "1", ex], check=True)
    st = os.path.join(HERE, "qa_stills", "t%05.2f.png" % t)
    a = np.asarray(Image.open(st).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(ex).convert("RGB"), dtype=np.float64)
    d = np.abs(a - b).mean() / 255.0
    print(f"t={t:5.1f}  mean|still - video| = {d:.4f}  (codec noise ~0.003)")
