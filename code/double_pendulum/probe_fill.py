import os

import numpy as np

import real_time_manim  # noqa: F401  (must be first)
from real_time_manim import Scene, VMobject, Line
from real_time_manim.vulkan_bind import MLWindow
from real_time_manim.frames import FrameServer

PTS = np.column_stack([
    np.linspace(-3, 3, 40),
    1.5 * np.sin(np.linspace(0, 4 * np.pi, 40)),
    np.zeros(40),
])


class FillTest(Scene):
    def construct(self):
        win = MLWindow(960, 540)
        win.scene = self
        self.play = win.play

        # 1: plain VMobject, stroke only
        a = VMobject()
        a.set_stroke("#6fd6cd", 3.0)
        a.set_points_as_corners(PTS + np.array([0.0, 1.6, 0.0]))
        # 2: fill_opacity=0 explicit
        b = VMobject()
        b.set_stroke("#6fd6cd", 3.0)
        b.set_fill(opacity=0.0)
        b.set_points_as_corners(PTS + np.array([0.0, 0.0, 0.0]))
        # 3: fill set to background colour
        c = VMobject()
        c.set_stroke("#6fd6cd", 3.0)
        c.set_fill("#070b14", opacity=1.0)
        c.set_points_as_corners(PTS + np.array([0.0, -1.6, 0.0]))
        self.add(a, b, c)
        win.close()


HERE = os.path.dirname(os.path.abspath(__file__))
srv = FrameServer(FillTest)
out = os.path.join(HERE, "qa_stills", "filltest.png")
srv.save_frame(0.01, out)
srv.close()
print("saved", out)
