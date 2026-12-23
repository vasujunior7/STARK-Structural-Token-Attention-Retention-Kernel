import json, os
from contextlib import contextmanager
from manim import *
from narration import N

HERE = os.path.dirname(os.path.abspath(__file__))
DUR = {k: v["s"] for k, v in json.load(open(f"{HERE}/audio/durations.json")).items()}
BG, INK, DIM, LINE = "#12171F", "#F1EDE4", "#98A2B0", "#3A4554"
HEAD, NEUR, DMG, KEEP = "#6FB1FF", "#FFB347", "#FF6B62", "#5FD3A6"   # heads / neurons / damage / kept
config.background_color = BG
DISP, BODY = "Bahnschrift", "Segoe UI"
Text.set_default(font=BODY, color=INK)
MathTex.set_default(color=INK)


def T(s, size=28, color=INK, **k):
    # Render at one size, then scale: Pango spaces small text unevenly and wraps very large text.
    return Text(s, font_size=40, color=color, **k).scale(size / 40)


def H(s, size=40, color=INK):
    return T(s, size, color, font=DISP)


def lines(*rows, size=26, color=INK, buff=.22):
    return VGroup(*[T(r, size, color) for r in rows]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


def box(w, h, color=LINE, fill=.12, r=.12):
    return RoundedRectangle(width=w, height=h, corner_radius=r, stroke_color=color, stroke_width=2,
                            fill_color=color, fill_opacity=fill)


def lbox(s, w, h, color=LINE, size=24, fill=.15):
    b = box(w, h, color, fill)
    return VGroup(b, T(s, size).move_to(b))


class Ch(Scene):
    chapter = ""

    def setup(self):
        self.marks = []
        self.head = None

    def title(self, s):
        """Set the headline for the current idea; replaces the previous one and clears the stage."""
        new = VGroup(T(self.chapter, 18, DIM), H(s, 38)).arrange(DOWN, aligned_edge=LEFT, buff=.12)
        new.to_corner(UL, buff=.5)
        old = [m for m in self.mobjects]
        if old:
            self.play(*[FadeOut(m) for m in old], run_time=.4)
        self.play(FadeIn(new, shift=.15 * RIGHT), run_time=.5)
        self.head = new

    @contextmanager
    def beat(self, key, pad=.45):
        self.t0, self.d = self.renderer.time, DUR[key]
        self.marks.append((key, self.t0, self.d))
        self.add_sound(f"{HERE}/audio/{key}.wav")
        yield
        self.until(1)
        self.wait(pad)

    def until(self, frac):
        """Hold until this fraction of the current narration has played."""
        r = self.d * frac - (self.renderer.time - self.t0)
        if r > .04:
            self.wait(r)

    def tear_down(self):
        json.dump(self.marks, open(f"{HERE}/audio/marks_{type(self).__name__}.json", "w"))


def ci_bar(x, val, lo, hi, color, y0, scale, w=.7, hatch=False):
    b = Rectangle(width=w, height=max(val * scale, .02), stroke_width=2, stroke_color=color, fill_color=color,
                  fill_opacity=.25 if hatch else .85).move_to([x, y0, 0], aligned_edge=DOWN)
    e = VGroup(Line([x, y0 + lo * scale, 0], [x, y0 + hi * scale, 0]),
               *[Line([x - .1, y0 + v * scale, 0], [x + .1, y0 + v * scale, 0]) for v in (lo, hi)])
    e.set_stroke(INK, 2.5)
    n = T(f"{val:.2f}", 24).next_to([x, y0 + hi * scale, 0], UP, buff=.1)
    return VGroup(b, e, n)
