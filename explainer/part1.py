from base import *
import random


class C0Intro(Ch):
    chapter = "HANDOVER BRIEFING"

    def construct(self):
        a = H("STARK", 110)
        b = T("What breaks when a language model forgets", 34, DIM)
        g = VGroup(a, b).arrange(DOWN, buff=.35)
        with self.beat("i1"):
            self.play(FadeIn(a, shift=.2 * UP), run_time=1); self.play(FadeIn(b))
        with self.beat("i2"):
            self.title("One name, two projects")
            l = VGroup(box(5.8, 3.6, DIM), H("Version 1: SubKV", 32), T("A new eviction method", 26, DIM),
                       T("Idea + prototype", 26), T("No valid evidence yet", 26, DMG))
            r = VGroup(box(5.8, 3.6, KEEP), H("Version 2: the audit", 32), T("A measurement study", 26, DIM),
                       T("Why do the best still fail?", 26), T("The trustworthy results", 26, KEEP))
            for s, x in ((l, -3.2), (r, 3.2)):
                VGroup(*s[1:]).arrange(DOWN, buff=.3); s.move_to([x, -.4, 0])
            self.until(.3); self.play(FadeIn(l)); self.until(.55); self.play(FadeIn(r))
            self.until(.84); self.play(r[0].animate.set_stroke(width=6))
        with self.beat("i3"):
            self.title("The route")
            names = ["The problem", "Version 1", "Reality check", "Competing\nmethods", "Measuring\ntool", "Three\nfindings", "What you\ninherit"]
            dots = VGroup(*[Dot([-5.7 + 1.9 * i, 0, 0], radius=.14, color=KEEP) for i in range(7)])
            path = Line(dots[0].get_center(), dots[-1].get_center(), color=LINE, stroke_width=4)
            self.play(Create(path), run_time=.8)
            for i, (d, n) in enumerate(zip(dots, names)):
                self.until(.14 + .11 * i)
                self.play(FadeIn(d, scale=2), FadeIn(T(n, 24, line_spacing=.7).next_to(d, DOWN if i % 2 else UP, buff=.35)), run_time=.5)


class C1Problem(Ch):
    chapter = "1 · THE PROBLEM"

    def construct(self):
        with self.beat("p1"):
            self.title("The KV cache is the model's working memory")
            words = ["Mira", "works", "at", "a", "lab", "in", "Oslo"]
            toks = VGroup(*[lbox(w, 1.35, .6, DIM, 24) for w in words]).arrange(RIGHT, buff=.18).shift(1.4 * UP)
            self.play(LaggedStart(*[FadeIn(t, shift=.2 * RIGHT) for t in toks], lag_ratio=.25), run_time=2.5)
            kv = VGroup()
            for t in toks:
                k = lbox("key", 1.35, .55, HEAD, 20).next_to(t, DOWN, buff=.55)
                v = lbox("value", 1.35, .55, KEEP, 20).next_to(k, DOWN, buff=.08)
                kv.add(VGroup(k, v))
            self.play(LaggedStart(*[TransformFromCopy(t[0], c) for t, c in zip(toks, kv)], lag_ratio=.15), run_time=3)
            fr = SurroundingRectangle(kv, color=INK, buff=.2, corner_radius=.1)
            self.until(.8)
            self.play(Create(fr), FadeIn(T("KV cache, repeated in every layer", 28).next_to(fr, DOWN, buff=.3)))
        with self.beat("p2"):
            self.title("How a token looks back")
            eq = MathTex(r"\text{output}", "=", r"\sum_i", r"\operatorname{softmax}\!\Big(\frac{q\cdot k_i}{\sqrt d}\Big)", r"\,v_i").scale(1.1).shift(1.55 * UP)
            eq[3].set_color(HEAD); eq[4].set_color(KEEP)
            q = lbox("query: where?", 2.6, .7, NEUR, 24).move_to([-5.2, -1.2, 0])
            w = [.03, .07, .05, .85]; lab = ["Mira", "works", "lab", "Oslo"]
            rows = VGroup(); arrows = VGroup(); wt = VGroup()
            for i, (a, b) in enumerate(zip(w, lab)):
                k = lbox(b, 1.7, .6, HEAD, 22); v = lbox("value", 1.5, .6, KEEP, 22).next_to(k, RIGHT, buff=.08)
                r = VGroup(k, v).move_to([1.2, .1 - .85 * i, 0]); rows.add(r)
                arrows.add(Line(q.get_right(), r.get_left(), color=NEUR, stroke_width=1 + 9 * a, stroke_opacity=.35 + .65 * a))
                wt.add(T(f"{a:.2f}", 24, INK if a > .5 else DIM).next_to(r, RIGHT, buff=.4))
            self.play(FadeIn(q), FadeIn(rows)); self.until(.2); self.play(Create(arrows))
            self.until(.34); self.play(FadeIn(wt), FadeIn(T("weights sum to 1", 22, DIM).next_to(wt, RIGHT, buff=.4)))
            self.until(.52); self.play(Write(eq), run_time=1.5)
            self.until(.78); self.play(Indicate(rows[3][0], color=INK)); self.play(Indicate(rows[3][1], color=INK))
        with self.beat("p3"):
            self.title("The cost grows with every token")
            t = ["32", "8", "128", "2", "2 bytes"]; n = ["layers", "KV heads", "numbers", "key + value", "each (fp16)"]
            g = VGroup(*[VGroup(H(a, 44), T(b, 22, DIM)).arrange(DOWN, buff=.15) for a, b in zip(t, n)]).arrange(RIGHT, buff=.95).move_to([0, 1.3, 0])
            xs = VGroup(*[T("×", 32, DIM).move_to([(g[i].get_right()[0] + g[i + 1].get_left()[0]) / 2, g[0][0].get_y(), 0]) for i in range(4)])
            for i in range(5):
                self.until(.17 + .06 * i); self.play(FadeIn(g[i], *( [xs[i - 1]] if i else [])), run_time=.4)
            self.until(.52); r = H("= 128 KB per token", 40, KEEP).move_to([0, 0, 0]); self.play(FadeIn(r))
            for f, l, s, y in ((.66, "4,096 tokens", "0.5 GB", -1.3), (.8, "128K tokens", "16 GB", -2.3)):
                self.until(f)
                a = T(l, 26).move_to([-4.9, y, 0]); w = .28 if s[0] == "0" else 8
                b = Rectangle(width=w, height=.55, fill_color=DMG, fill_opacity=.85, stroke_width=0).move_to([-3.3, y, 0], aligned_edge=LEFT)
                self.play(FadeIn(a), GrowFromEdge(b, LEFT), FadeIn(T(s, 26).next_to(b, RIGHT, buff=.2)))
        with self.beat("p4"):
            self.title("Eviction: keep a small, useful subset")
            random.seed(4)
            grid = VGroup(*[Square(.42, stroke_width=0, fill_color=KEEP, fill_opacity=.85) for _ in range(80)]).arrange_in_grid(5, 16, buff=.12).shift(.6 * UP)
            keep = set(random.sample(range(80), 10))
            self.play(FadeIn(grid)); self.until(.25)
            self.play(LaggedStart(*[s.animate.set_fill(LINE, .35) for i, s in enumerate(grid) if i not in keep], lag_ratio=.02), run_time=2)
            self.until(.55)
            eq = MathTex(r"\min_{R}\ ", r"\text{change in the answer}", r"\quad\text{subject to}\quad", r"|R|\le \text{budget}").scale(1.05).shift(2.1 * DOWN)
            eq[1].set_color(DMG); eq[3].set_color(KEEP); self.play(Write(eq))
        with self.beat("p5"):
            self.title("Question hidden is the hard case")
            for y, order, c in ((1.4, ["document", "question", "compress"], KEEP), (-.1, ["document", "compress", "question"], DMG)):
                g = VGroup(*[lbox(o, 2.1, .7, c if o == "compress" else DIM, 24) for o in order]).arrange(RIGHT, buff=.7).move_to([-2.4, y, 0])
                ar = VGroup(*[Arrow(g[i].get_right(), g[i + 1].get_left(), buff=.1, color=DIM, stroke_width=4) for i in range(2)])
                self.until(.12 if y > 1 else .35); self.play(FadeIn(g), FadeIn(ar))
                s = VGroup(H("88.9" if y > 1 else "69.5", 48, c), T("visible" if y > 1 else "hidden", 22, DIM)).arrange(DOWN, buff=.1).move_to([4.7, y, 0])
                setattr(self, "s1" if y > 1 else "s2", s)
            self.until(.76); self.play(FadeIn(self.s1)); self.until(.9); self.play(FadeIn(self.s2))
            self.play(FadeIn(T("SnapKV, 50% removed. Llama-3.1-8B, RULER 4k, our V100 runs.", 22, DIM).move_to([0, -2.2, 0])))


POS = [(-5.4, .9), (-4.2, 1.6), (-4.0, .1), (-5.2, -.7), (-1.0, .7), (.2, 1.5), (.5, .1), (3.6, 1.2), (4.8, .4), (3.7, -.5), (4.9, -1.1)]
GRP = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
EDG = [(0, 1), (0, 2), (1, 2), (2, 3), (0, 3), (4, 5), (5, 6), (4, 6), (7, 8), (8, 9), (7, 9), (9, 10), (8, 10)]
WEAK = [(2, 4), (6, 9), (5, 7)]
GC = [HEAD, NEUR, "#C79BFF"]


def graph(sc=1., dy=0.):
    n = VGroup(*[Circle(.3, color=DIM, fill_color=BG, fill_opacity=1).move_to([x * sc, y * sc + dy, 0]) for x, y in POS])
    e = VGroup(*[Line(n[a].get_center(), n[b].get_center(), color=DIM, stroke_width=6) for a, b in EDG])
    w = VGroup(*[Line(n[a].get_center(), n[b].get_center(), color=LINE, stroke_width=2) for a, b in WEAK])
    for m in (*e, *w): m.set_z_index(-1)
    return n, e, w


class C2SubKV(Ch):
    chapter = "2 · VERSION ONE: SubKV"

    def construct(self):
        with self.beat("a1"):
            self.title("The philosophy: meaning lives in groups")
            a = lbox("“Mira leads the ice team.”", 5.2, .9, HEAD, 26).move_to([-3.3, .7, 0])
            b = lbox("“The ice team works in Oslo.”", 5.6, .9, HEAD, 26).move_to([3.2, .7, 0])
            q = T("Where does Mira work?", 30, NEUR).move_to([0, 2, 0])
            self.until(.35); self.play(FadeIn(q)); self.play(FadeIn(a), FadeIn(b))
            l = Line(a.get_right(), b.get_left(), color=INK, stroke_width=5); self.play(Create(l))
            self.until(.78)
            self.play(b.animate.set_opacity(.15), l.animate.set_opacity(.15), FadeIn(T("Keep only half, and the answer is gone", 30, DMG).move_to([0, -1.2, 0])))
        with self.beat("a2"):
            self.title("Turn the text into a graph")
            toks = VGroup(*[Rectangle(width=.1, height=.5, stroke_width=0, fill_color=DIM, fill_opacity=.8) for _ in range(88)]).arrange(RIGHT, buff=.035).move_to([0, 2, 0])
            self.play(FadeIn(toks)); self.until(.25)
            ch = VGroup(*[toks[i * 8:(i + 1) * 8] for i in range(11)])
            self.play(*[c.animate.shift(RIGHT * (i - 5) * .08) for i, c in enumerate(ch)])
            lab = T("each block = one chunk of 32 tokens", 22, DIM).next_to(toks, DOWN, buff=.15); self.play(FadeIn(lab))
            n, e, w = graph(1, -1); self.until(.5)
            self.play(*[TransformFromCopy(ch[i], n[i]) for i in range(11)], run_time=1.5)
            self.until(.72); self.play(Create(e), Create(w), run_time=1.5)
        with self.beat("a3"):
            self.title("Edge weight = average attention between chunks")
            random.seed(2)
            m = VGroup(*[Square(.3, stroke_width=.5, stroke_color=BG, fill_color=HEAD, fill_opacity=(0 if c > r else random.uniform(.03, .22) + (.6 if r in (8, 9, 10, 11) and c < 4 else 0))) for r in range(12) for c in range(12)]).arrange_in_grid(12, 12, buff=0).move_to([-4, -.6, 0])
            cap = T("token-by-token attention", 22, DIM).next_to(m, DOWN, buff=.15)
            self.play(FadeIn(m), FadeIn(cap))
            blk = VGroup(*[m[r * 12 + c] for r in range(8, 12) for c in range(4)])
            fr = SurroundingRectangle(blk, color=NEUR, buff=0, stroke_width=5); self.play(Create(fr))
            eq = MathTex(r"C_{ij}=\frac{1}{32^2}\sum_{p\in X_i}\sum_{r\in X_j}A_{pr}").scale(1.05).move_to([2.7, .9, 0])
            self.until(.25); self.play(Write(eq))
            self.until(.72); self.play(FadeIn(MathTex(r"C_{ij}\le 0.02\ \Rightarrow\ \text{drop the edge}", color=DMG).move_to([2.7, -.9, 0])))
        with self.beat("a4"):
            self.title("Find groups tied together more than chance")
            n, e, w = graph(.82, .9); self.play(FadeIn(n), FadeIn(e), FadeIn(w))
            eq = MathTex(r"Q=\frac{1}{2m}\sum_{ij}\Big[", r"W_{ij}", "-", r"\frac{k_i k_j}{2m}", r"\Big]\,", r"\delta(g_i,g_j)").scale(1.0).move_to([0, -1.75, 0])
            eq[1].set_color(KEEP); eq[3].set_color(DMG)
            self.until(.2); self.play(Write(eq))
            la = [T("actual link", 22, KEEP).move_to([eq[1].get_x() - 1.1, -2.85, 0]), T("expected by chance", 22, DMG).move_to([eq[3].get_x() + .35, -2.85, 0]), T("same group?", 22, DIM).move_to([eq[5].get_x() + 1.3, -2.85, 0])]
            self.until(.4); self.play(FadeIn(la[0])); self.until(.55); self.play(FadeIn(la[1]), FadeIn(la[2]))
            self.until(.82); self.play(*[n[i].animate.set_fill(GC[GRP[i]], .9).set_stroke(GC[GRP[i]]) for i in range(11)], *[l.animate.set_color(GC[GRP[a]]) for l, (a, _) in zip(e, EDG)])
        with self.beat("a5"):
            self.title("Whole episodes, or nothing")
            ep = [("Episode A", 3.0, HEAD, "score 0.9"), ("Episode B", 4.6, "#C79BFF", "score 0.7"), ("Episode C", 2.0, NEUR, "score 0.4")]
            bs = VGroup()
            for i, (nme, wd, c, s) in enumerate(ep):
                b = lbox(nme, wd, .75, c, 24, .5); b.move_to([-6 + wd / 2, 1.5 - 1.0 * i, 0]); bs.add(VGroup(b, T(s, 22, DIM).next_to(b, RIGHT, buff=.25)))
            self.play(LaggedStart(*[FadeIn(x) for x in bs], lag_ratio=.4), run_time=1.5)
            fr = Rectangle(width=6.2, height=.95, color=INK).move_to([0, -2.1, 0]); L = fr.get_left()[0]
            self.until(.28); self.play(Create(fr), FadeIn(T("budget", 24, DIM).next_to(fr, LEFT, buff=.3)))
            self.until(.4); a = bs[0][0].copy(); self.play(a.animate.move_to([L + 1.5 + .05, -2.1, 0]))
            self.until(.62); b = bs[1][0].copy(); self.play(b.animate.move_to([L + 3.1 + 2.35, -2.1, 0]))
            x = T("does not fit: skip", 26, DMG).next_to(fr, DOWN, buff=.25); self.play(FadeIn(x)); self.play(FadeOut(b), bs[1].animate.set_opacity(.25))
            c = bs[2][0].copy(); self.play(FadeOut(x), c.animate.move_to([L + 3.1 + 1.05, -2.1, 0]))
            self.until(.87); f = VGroup(*[Rectangle(width=.12, height=.75, stroke_width=0, fill_color=KEEP, fill_opacity=.9) for _ in range(5)]).arrange(RIGHT, buff=.05).move_to([L + 5.7, -2.1, 0])
            self.play(FadeIn(f), FadeIn(T("best single tokens fill the gap", 22, KEEP).next_to(fr, DOWN, buff=.25)))


class C3Reality(Ch):
    chapter = "3 · REALITY CHECK"

    def construct(self):
        with self.beat("r1"):
            self.title("The README's headline claim is not supported")
            q = lbox("“SubKV outperforms SnapKV”    51.0%  vs  47.5%", 9.8, 1.2, DIM, 30).shift(.6 * UP)
            self.until(.2); self.play(FadeIn(q)); self.until(.68)
            self.play(Create(Line(q.get_left() + .3 * RIGHT, q.get_right() + .3 * LEFT, color=DMG, stroke_width=6)),
                      FadeIn(T("research/REPOSITORY_AUDIT.md, 20 November 2026", 24, DIM).next_to(q, DOWN, buff=.5)))
        with self.beat("r2"):
            self.title("What the code really measured")
            s = ["pick tokens", "back to text", "is the answer\nstring in there?"]
            g = VGroup(*[lbox(x, 3.1, 1.2, KEEP, 24) for x in s]).arrange(RIGHT, buff=.9).move_to([0, 1.1, 0])
            ar = VGroup(*[Arrow(g[i].get_right(), g[i + 1].get_left(), buff=.1, color=DIM) for i in range(2)])
            no = VGroup(T("✕  no cache entry is ever removed", 28, DMG), T("✕  the model never writes an answer", 28, DMG)).arrange(DOWN, aligned_edge=LEFT, buff=.25).move_to([0, -.9, 0])
            self.until(.1); self.play(FadeIn(no[0])); self.until(.25); self.play(FadeIn(no[1]))
            for i in range(3):
                self.until(.42 + .12 * i); self.play(FadeIn(g[i], *([ar[i - 1]] if i else [])), run_time=.5)
            self.until(.85); self.play(FadeIn(T("“accuracy” = did the answer text survive?", 30, NEUR).move_to([0, -2.6, 0])))
        with self.beat("r3"):
            self.title("The gap is one question out of 200")
            y0, sc = -2.4, .085
            x1 = ci_bar(-1.6, 41.5, 38, 45, KEEP, y0, sc, 1.4); x2 = ci_bar(1.6, 41.0, 37.5, 44.5, HEAD, y0, sc, 1.4)
            for b, t in ((x1, "41.5"), (x2, "41.0")): b.remove(b[2]); b.add(T(t, 28).next_to(b, UP, buff=.12))
            base = Line([-3.5, y0, 0], [3.5, y0, 0], color=DIM)
            self.play(Create(base), FadeIn(T("SubKV", 26).move_to([-1.6, y0 - .35, 0])), FadeIn(T("SnapKV", 26).move_to([1.6, y0 - .35, 0])))
            self.until(.35); self.play(GrowFromEdge(x1[0], DOWN), GrowFromEdge(x2[0], DOWN)); self.play(FadeIn(x1[2]), FadeIn(x2[2]))
            self.until(.8); self.play(Create(x1[1]), Create(x2[1]), FadeIn(T("bars: ±1 standard error, about 3.5 points", 22, DIM).move_to([0, -3.35, 0])))
        with self.beat("r4"):
            self.title("Four more problems the audit found")
            it = ["Baselines were simplified stand-ins", "Raw logs cannot be recovered", "“< 8 ms overhead” has no timing code", "The SubKV paper mixes two different runs"]
            g = VGroup(*[VGroup(H(str(i + 1), 34, DMG), T(x, 30)).arrange(RIGHT, buff=.4) for i, x in enumerate(it)]).arrange(DOWN, aligned_edge=LEFT, buff=.5).move_to([0, -.3, 0])
            for i, f in enumerate((.03, .32, .48, .76)): self.until(f); self.play(FadeIn(g[i], shift=.2 * RIGHT), run_time=.5)
        with self.beat("r5"):
            self.title("The fair verdict on version one")
            g = VGroup(H("An interesting idea", 40, KEEP), H("A working prototype", 40, KEEP), H("No valid evidence yet", 40, DMG), T("Not disproved. Not properly tested.", 30, DIM)).arrange(DOWN, buff=.45).shift(.3 * DOWN)
            for m, f in zip(g, (.14, .28, .4, .56)): self.until(f); self.play(FadeIn(m), run_time=.5)
