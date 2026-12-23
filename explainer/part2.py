from base import *


class C4Field(Ch):
    chapter = "4 · THE COMPETING METHODS"

    def construct(self):
        with self.beat("f1"):
            self.title("Every method answers one question")
            self.play(FadeIn(H("Which entries matter?", 60, NEUR).shift(.2 * DOWN), scale=.9))
        with self.beat("f2"):
            self.title("How each rival decides what to keep")
            R = [("H2O", "what has already received attention", "looks back"), ("SnapKV", "what the end of the prompt looks at", "looks at now"),
                 ("Expected Attention", "what a typical future query wants", "predicts"), ("LU-KV", "a separate budget for each head", "budgets"),
                 ("KVzip", "what is needed to repeat the context", "reconstructs")]
            for i, ((a, b, c), f) in enumerate(zip(R, (.0, .16, .34, .58, .76))):
                y = 1.6 - .95 * i
                r = VGroup(H(a, 28, HEAD).move_to([-6.2, y, 0], aligned_edge=LEFT), T(b, 26).move_to([-2.3, y, 0], aligned_edge=LEFT), T(c, 24, DIM).move_to([4.4, y, 0], aligned_edge=LEFT))
                self.until(f); self.play(FadeIn(r, shift=.15 * RIGHT), run_time=.6)
        with self.beat("f3"):
            self.title("With 87.5% of the cache removed")
            D = [("Full cache", 95.76, DIM, .24), ("Expected Attention", 45.28, DMG, .38), ("LU-KV + Exp. Attention", 91.80, HEAD, .54), ("KVzip", 92.76, HEAD, .66), ("KVzip+", 93.34, HEAD, .7)]
            for i, (n, v, c, f) in enumerate(D):
                y = 1.6 - .85 * i
                b = Rectangle(width=v * .075, height=.52, stroke_width=0, fill_color=c, fill_opacity=.9).move_to([-2.3, y, 0], aligned_edge=LEFT)
                self.until(f); self.play(FadeIn(T(n, 25).move_to([-2.5, y, 0], aligned_edge=RIGHT)), GrowFromEdge(b, LEFT), FadeIn(T(f"{v:.1f}", 26).next_to(b, RIGHT, buff=.15)), run_time=.7)
            self.play(FadeIn(T("RULER 4k score, question hidden, Llama-3.1-8B. Our runs match the public leaderboard within 0.15 points.", 19, DIM).move_to([0, -2.85, 0])))
            self.until(.85); self.play(FadeIn(T("SubKV: never run in this test", 24, DMG).move_to([0, -3.35, 0])))
        with self.beat("f4"):
            self.title("Most of the failure is already fixed")
            L, W = -6, 12
            y = 0
            seg = [(0, 45.28, DIM, "one budget for all"), (45.28, 91.8, HEAD, "recovered by LU-KV"), (91.8, 95.76, DMG, "left")]
            for (a, b, c, t), f in zip(seg, (.05, .15, .5)):
                r = Rectangle(width=(b - a) / 95.76 * W, height=1.1, stroke_width=0, fill_color=c, fill_opacity=.85).move_to([L + a / 95.76 * W, y, 0], aligned_edge=LEFT)
                self.until(f); self.play(GrowFromEdge(r, LEFT), FadeIn(T(t, 24, c if c != DIM else INK).next_to(r, UP, buff=.25)), run_time=.7)
            self.until(.75); self.play(FadeIn(H("So the team changed the question", 36, NEUR).move_to([0, -1.9, 0])))
        with self.beat("f5"):
            self.title("The new question: what is still lost, and why?")
            g = VGroup(*[VGroup(H(a, 50, c), T(b, 26, DIM)).arrange(DOWN, buff=.25) for a, b, c in (("Where", "does it live?", DMG), ("How", "does it travel?", NEUR), ("What", "carries it?", HEAD))]).arrange(RIGHT, buff=1.8).shift(.3 * DOWN)
            for m, f in zip(g, (.48, .62, .76)): self.until(f); self.play(FadeIn(m, shift=.2 * UP))


class C5Tool(Ch):
    chapter = "5 · THE MEASURING TOOL"

    def construct(self):
        with self.beat("m1"):
            self.title("Damage = extra surprise at the right answer")
            g = VGroup()
            for x, n, p, c in ((-3, "full cache", .80, KEEP), (3, "after eviction", .68, DMG)):
                b = Rectangle(width=1.4, height=2.6, color=LINE).move_to([x, .55, 0]); f = Rectangle(width=1.4, height=2.6 * p, stroke_width=0, fill_color=c, fill_opacity=.85).align_to(b, DOWN).set_x(x)
                g.add(VGroup(f, b, T(n, 24, DIM).next_to(b, DOWN, buff=.15), T(f"P(right) = {p:.2f}", 26).next_to(b, RIGHT, buff=.3)))
            self.until(.15); self.play(FadeIn(g[0])); self.play(FadeIn(g[1]))
            eq = MathTex(r"\Delta\mathrm{NLL}", "=", r"-\log P_{\text{evicted}}(\text{answer})", "+", r"\log P_{\text{full}}(\text{answer})").move_to([0, -2.3, 0]); eq[0].set_color(DMG)
            self.until(.6); self.play(Write(eq)); self.play(FadeIn(T("illustrative probabilities", 18, DIM).move_to([0, -3.3, 0])))
        with self.beat("m2"):
            self.title("A feel for the scale")
            self.play(Write(MathTex(r"e^{-0.16}\approx 0.85").scale(1.7).shift(.5 * UP))); self.until(.5)
            self.play(FadeIn(T("the right token gets about 15% less probability", 30, DMG).shift(1.1 * DOWN)))
        with self.beat("m3"):
            self.title("The oracle: evict by adding minus infinity")
            y = 1.1; sc = ["2.1", "0.4", "3.0", "1.2"]; ad = ["+ 0", "+ 0", "− ∞", "+ 0"]
            wt = np.exp([2.1, .4, -99, 1.2]); wt = wt / wt.sum()
            cols = []
            for i in range(4):
                x = -2.6 + 2.2 * i; c = DMG if i == 2 else HEAD
                cols.append((lbox(sc[i], 1.5, .65, HEAD, 26).move_to([x, y, 0]), T(ad[i], 30, c).move_to([x, y - .95, 0]), lbox(f"{wt[i]:.2f}", 1.5, .65, c, 26).move_to([x, y - 1.9, 0])))
            for j, t in enumerate(("attention score", "gate", "after softmax")): self.add(T(t, 24, DIM).move_to([-4.2, y - .95 * j, 0], aligned_edge=RIGHT))
            self.play(*[FadeIn(c[0]) for c in cols]); self.until(.15); self.play(*[FadeIn(c[1]) for c in cols]); self.until(.32); self.play(*[FadeIn(c[2]) for c in cols])
            self.until(.55); self.play(FadeIn(T("vs. real deletion, small fp64 model: largest gap 3.8 × 10⁻¹³", 25, KEEP).move_to([0, -2.1, 0])))
            self.until(.8); self.play(FadeIn(T("8B model: 99th-percentile gap 0.00007, limit 0.0025", 25, KEEP).move_to([0, -2.75, 0])))
        with self.beat("m4"):
            self.title("Repair one part. Does the patient recover?")
            def stack(x, bad, name):
                g = VGroup(*[lbox(f"part {i + 1}", 1.9, .55, DMG if bad else KEEP, 22, .35) for i in range(4)]).arrange(UP, buff=.12).move_to([x, .5, 0])
                return VGroup(g, T(name, 22, DIM).next_to(g, DOWN, buff=.2))
            a, b = stack(-5, False, "full cache"), stack(-1.6, True, "evicted")
            self.until(.12); self.play(FadeIn(a), FadeIn(b)); self.until(.3)
            c = a[0][2].copy(); self.play(c.animate.move_to(b[0][2]), run_time=1.3)
            eq = MathTex(r"\text{Recovery}=\frac{\text{damage}-\text{damage after repair}}{\text{damage}}").scale(.68).move_to([3.45, .9, 0])
            self.until(.55); self.play(Write(eq))
            bar = Line([1.4, -1, 0], [5.8, -1, 0], color=DIM, stroke_width=6); d = Dot([1.4, -1, 0], radius=.14, color=KEEP)
            self.until(.74); self.play(Create(bar), FadeIn(d), FadeIn(T("0  no help", 22, DIM).move_to([1.4, -1.45, 0])), FadeIn(T("1  healed", 22, DIM).move_to([5.8, -1.45, 0])), run_time=.6); self.play(d.animate.set_x(5.8), run_time=1.5)
        with self.beat("m5"):
            self.title("The two suspects")
            for x, c, n, s in ((-3.4, HEAD, "Attention heads", "move information between tokens"), (3.4, NEUR, "MLP neurons", "process information inside a token")):
                p = VGroup(*[Dot([x - 1.6 + 1.07 * i, .7, 0], radius=.2, color=c) for i in range(4)])
                self.until(.15 if x < 0 else .58); self.play(FadeIn(H(n, 34, c).move_to([x, 1.8, 0])), FadeIn(p))
                if x < 0: self.play(*[Create(CurvedArrow(p[i].get_bottom(), p[3].get_bottom(), angle=PI / 2.5, color=c, stroke_width=3, tip_length=.15)) for i in range(3)])
                else: self.play(*[Create(Circle(.36, color=c).move_to(q)) for q in p])
                self.play(FadeIn(T(s, 24, DIM).move_to([x, -1.4, 0])))
        with self.beat("m6"):
            self.title("Test the tool where the truth is known")
            names = ["few heads", "integrator", "diffuse", "rank 1", "rank 16", "few neurons"]
            g = VGroup(*[VGroup(lbox(n, 1.95, 1.1, KEEP, 22), T("✓", 34, KEEP)) for n in names]).arrange(RIGHT, buff=.15)
            for m in g: m[1].next_to(m[0], DOWN, buff=.12)
            g.arrange(RIGHT, buff=.15).move_to([0, .9, 0])
            self.until(.15); self.play(LaggedStart(*[FadeIn(m[0]) for m in g], lag_ratio=.2)); self.until(.42); self.play(LaggedStart(*[FadeIn(m[1]) for m in g], lag_ratio=.2))
            t = lines("Correct tool: 6 of 6, on 5 of 5 seeds", "Broken tool on purpose: fails 5 of 5", "Decision rules fixed before opening held-out data", size=27).move_to([0, -1.9, 0])
            for m, f in zip(t, (.48, .6, .78)): self.until(f); self.play(FadeIn(m), run_time=.5)
        with self.beat("m7"):
            self.title("The failures are on the record too")
            R = [("Leaderboard reproduced", "PASS", KEEP), ("Oracle equals real eviction", "PASS", KEEP), ("Hand-built test models", "PASS", KEEP), ("Fast gradient shortcut", "FAIL: exact replays only", DMG), ("Published neuron groups", "DROPPED: single neurons", DMG)]
            for i, ((a, b, c), f) in enumerate(zip(R, (.02, .08, .14, .3, .62))):
                y = 1.5 - .85 * i; self.until(f); self.play(FadeIn(T(a, 28).move_to([-5.6, y, 0], aligned_edge=LEFT)), FadeIn(H(b, 26, c).move_to([.6, y, 0], aligned_edge=LEFT)), run_time=.5)


class C6Where(Ch):
    chapter = "6 · FINDING ONE: WHERE"

    def construct(self):
        with self.beat("w1"):
            self.title("The damage is in aggregation and QA, not needles")
            D = [("common words", .162, DMG), ("QA 1", .115, DMG), ("QA 2", .025, NEUR), ("frequent words", .022, NEUR), ("single needle", .0007, KEEP)]
            y0, sc = -2.3, 24; self.play(Create(Line([-6, y0, 0], [6, y0, 0], color=DIM)), run_time=.5)
            for j, f in zip((4, 0, 3, 1, 2), (.25, .6, .66, .85, .89)):
                n, v, c = D[j]; x = -4.8 + 2.4 * j
                b = Rectangle(width=1.3, height=max(v * sc, .03), stroke_width=0, fill_color=c, fill_opacity=.9).move_to([x, y0, 0], aligned_edge=DOWN)
                self.until(f); self.play(GrowFromEdge(b, DOWN), FadeIn(T(n, 23).move_to([x, y0 - .32, 0])), FadeIn(T(f"{v}", 26).next_to(b, UP, buff=.12)), run_time=.6)
            self.play(FadeIn(T("ΔNLL left by the best method. Llama-3.1-8B, 20 items per task. Noise floor 0.0021.", 20, DIM).move_to([0, -3.3, 0])))
        with self.beat("w2"):
            self.title("Why? One place versus everywhere")
            for x, hot, n in ((-3.4, {37}, "needle: a few entries"), (3.4, set(range(1, 60, 4)), "common words: evidence everywhere")):
                g = VGroup(*[Square(.4, stroke_width=0, fill_color=KEEP if i in hot else LINE, fill_opacity=.95 if i in hot else .5) for i in range(60)]).arrange_in_grid(6, 10, buff=.1).move_to([x, .3, 0])
                self.until(.1 if x < 0 else .42); self.play(FadeIn(g), FadeIn(T(n, 25).next_to(g, DOWN, buff=.3)))
            self.until(.8); self.play(FadeIn(T("interpretation, not a measured result", 22, DIM).move_to([0, -3, 0])))


class C7How(Ch):
    chapter = "7 · FINDING TWO: HOW"

    def construct(self):
        def nodes(y=.6):
            c, q, a = lbox("context", 2.3, .8, KEEP, 26).move_to([-4.6, y - .7, 0]), lbox("question", 2.3, .8, NEUR, 26).move_to([0, y + 1, 0]), lbox("answer", 2.3, .8, HEAD, 26).move_to([4.6, y - .7, 0])
            d = Arrow(c.get_right(), a.get_left(), color=HEAD, buff=.15, stroke_width=6)
            r = VGroup(Arrow(c.get_top(), q.get_left(), color=NEUR, buff=.15, stroke_width=6), Arrow(q.get_right(), a.get_top(), color=NEUR, buff=.15, stroke_width=6))
            return c, q, a, d, r
        with self.beat("h1"):
            self.title("Two roads from context to answer")
            c, q, a, d, r = nodes(); self.play(FadeIn(c), FadeIn(q), FadeIn(a))
            self.until(.35); self.play(GrowArrow(d), FadeIn(T("direct", 26, HEAD).next_to(d, DOWN, buff=.15)))
            self.until(.62); self.play(GrowArrow(r[0])); self.play(GrowArrow(r[1]), FadeIn(T("relayed", 26, NEUR).next_to(q, UP, buff=.15)))
        with self.beat("h2"):
            self.title("Splitting the blame fairly: the Shapley value")
            t = VGroup(MathTex(r"D_{\text{direct}}", r"\ \text{only the direct road broken}"), MathTex(r"D_{\text{relay}}", r"\ \text{only the relayed road broken}"), MathTex(r"D_{\text{both}}", r"\ \text{both broken}")).arrange(DOWN, aligned_edge=LEFT, buff=.3).scale(.95).move_to([-2.5, .9, 0])
            for m, col, f in zip(t, (HEAD, NEUR, DMG), (.05, .15, .23)): m[0].set_color(col); self.until(f); self.play(FadeIn(m), run_time=.5)
            eq = MathTex(r"\phi_{\text{relay}}=\tfrac12\Big[", r"D_{\text{relay}}", "+", r"(D_{\text{both}}-D_{\text{direct}})", r"\Big]").scale(1.15).move_to([0, -1.5, 0]); eq[1].set_color(NEUR); eq[3].set_color(DMG)
            self.until(.52); self.play(Write(eq))
            self.until(.76); self.play(FadeIn(T("breaks first", 22, NEUR).next_to(eq[1], DOWN, buff=.45)))
            self.until(.88); self.play(FadeIn(T("breaks second", 22, DMG).next_to(eq[3], DOWN, buff=.45)))
        with self.beat("h3"):
            self.title("QA damage is mostly relayed through the question")
            D = [("QA 1", .62, .06), ("QA 2", .70, .12), ("common words", .09, .06), ("frequent words", .14, .10)]; y0, sc = -2.2, 5
            self.play(Create(Line([-6, y0, 0], [6, y0, 0], color=DIM)), run_time=.4)
            hid, vis = [], []
            for i, (n, h, v) in enumerate(D):
                x = -4.5 + 3 * i; self.add(T(n, 24).move_to([x, y0 - .35, 0]))
                for xx, val, c, L in ((x - .45, h, NEUR, hid), (x + .45, v, DIM, vis)):
                    b = Rectangle(width=.75, height=val * sc, stroke_width=0, fill_color=c, fill_opacity=.9).move_to([xx, y0, 0], aligned_edge=DOWN); L.append((b, T(f"{val:.0%}", 23).next_to(b, UP, buff=.1)))
            leg = VGroup(VGroup(Square(.22, stroke_width=0, fill_color=NEUR, fill_opacity=1), T("question hidden", 22)).arrange(RIGHT, buff=.15), VGroup(Square(.22, stroke_width=0, fill_color=DIM, fill_opacity=1), T("question visible", 22)).arrange(RIGHT, buff=.15)).arrange(DOWN, aligned_edge=LEFT, buff=.15).move_to([4.6, 1.3, 0]); self.add(leg)
            for L, f in ((hid[:2], .05), (hid[2:], .36), (vis, .62)): self.until(f); self.play(*[GrowFromEdge(b, DOWN) for b, _ in L], *[FadeIn(t) for _, t in L])
            self.play(FadeIn(T("Share of damage that is relayed. Llama-3.1-8B, 50 items per task.", 20, DIM).move_to([0, -3.3, 0])))


class C8What(Ch):
    chapter = "8 · FINDING THREE: WHAT"

    def construct(self):
        with self.beat("k1"):
            self.title("The planned test was inconclusive")
            y0, sc = -2.2, 18
            a, b = ci_bar(-1.7, .128, .089, .168, HEAD, y0, sc, 1.3), ci_bar(1.7, .122, .097, .145, NEUR, y0, sc, 1.3)
            for m, t in ((a, "0.128"), (b, "0.122")): m.remove(m[2]); m.add(T(t, 26).next_to(m, UP, buff=.1))
            self.play(Create(Line([-4, y0, 0], [4, y0, 0], color=DIM)), FadeIn(T("heads", 26, HEAD).move_to([-1.7, y0 - .35, 0])), FadeIn(T("neurons", 26, NEUR).move_to([1.7, y0 - .35, 0])))
            self.until(.4); self.play(GrowFromEdge(a[0], DOWN), GrowFromEdge(b[0], DOWN)); self.play(FadeIn(a[1:]), FadeIn(b[1:]))
            f = DashedLine([-4, y0 + .1 * sc, 0], [4, y0 + .1 * sc, 0], color=DMG); self.until(.68)
            self.play(Create(f), FadeIn(T("the whole error bar must clear 0.10", 22, DMG).move_to([0, 1.75, 0])))
            self.play(FadeIn(T("Recovery at size 32. 95% intervals. Held-out data.", 20, DIM).move_to([0, -3.3, 0])))
        with self.beat("k2"):
            self.title("Restore more, and neurons keep climbing")
            ax = Axes(x_range=[0, 3.3, 1], y_range=[0, .3, .1], x_length=8, y_length=4, axis_config={"color": DIM, "include_ticks": True, "tip_length": .15}).move_to([-1.9, -.4, 0])
            self.play(Create(ax), *[FadeIn(T(k, 22, DIM).next_to(ax.c2p(i, 0), DOWN, buff=.15)) for i, k in enumerate(("16", "32", "64", "128"))], *[FadeIn(T(f"{v}", 20, DIM).next_to(ax.c2p(0, v), LEFT, buff=.15)) for v in (.1, .2)], FadeIn(T("how much is restored", 22, DIM).next_to(ax, DOWN, buff=.35)), run_time=.8)
            for V, c, n in (([.123, .128, .143, .153], HEAD, "heads"), ([.096, .122, .176, .236], NEUR, "neurons")):
                P = [ax.c2p(i, v) for i, v in enumerate(V)]; l = VMobject(color=c, stroke_width=6).set_points_as_corners(P)
                self.play(Create(l), run_time=1.6); self.play(*[FadeIn(Dot(p, color=c)) for p in P], FadeIn(T(f"{n} {V[-1]:.2f}", 24, c).next_to(P[-1], RIGHT, buff=.2)), run_time=.4)
            self.until(.72)
            s = VGroup(T("Fresh test, 40 new items", 22, DIM), H("neurons 0.27", 28, NEUR), T("lead over heads +0.098", 23), T("95% interval 0.062 to 0.133", 20, DIM), H("confirmed", 28, KEEP)).arrange(DOWN, buff=.16).move_to([5.1, -1.5, 0]); self.play(FadeIn(s))
        with self.beat("k3"):
            self.title("Spread thin: a small patch cannot fix it")
            g = VGroup(*[Dot(radius=.11, color=NEUR, fill_opacity=.35) for _ in range(200)]).arrange_in_grid(8, 25, buff=.17).move_to([0, .3, 0]); self.play(FadeIn(g))
            self.until(.2); self.play(*[g[i].animate.set_opacity(1).set_color(KEEP) for i in range(3, 200, 25)]); 
            self.until(.62); self.play(LaggedStart(*[m.animate.set_opacity(1).set_color(KEEP) for m in g], lag_ratio=.004), run_time=1.5)
            self.until(.82); self.play(FadeIn(H("ceiling = recovery when a whole family is restored", 30).move_to([0, -2.5, 0])))
        self.chart()
        with self.beat("c5"):
            self.title("Why it matters")
            a = lbox("signals from heads", 3.6, .9, HEAD, 25).move_to([-4.4, .9, 0]); b = lbox("which entries to keep", 3.6, .9, DIM, 25).move_to([1, .9, 0]); c = lbox("damage in neurons", 3.6, .9, NEUR, 25).move_to([1, -1, 0])
            self.play(FadeIn(a)); self.play(GrowArrow(Arrow(a.get_right(), b.get_left(), color=HEAD, buff=.15)), FadeIn(b)); self.until(.42)
            self.play(FadeIn(c), Create(DashedLine(c.get_left(), a.get_bottom(), color=DMG)), FadeIn(T("possibly unseen", 24, DMG).move_to([-3.4, -.75, 0])))
            self.until(.76); self.play(FadeIn(H("A hypothesis for paper two, not a result", 32, NEUR).move_to([0, -2.6, 0])))

    def chart(self):
        M = [("Llama-3.1-8B", (.39, .37, .42), (.10, .06, .14), "neurons"), ("Yi-1.5-9B", (.57, .50, .66), (.33, .18, .46), "neurons"), ("Mistral-7B-v0.3", (.22, .18, .27), (.65, .56, .72), "heads"), ("Qwen2.5-7B", (.71, .63, .78), (.77, .70, .85), "ambiguous")]
        y0, sc = -2.0, 4.3; G = []
        for i, (n, nn, hh, w) in enumerate(M):
            x = -4.8 + 3.2 * i; q = i == 3
            G.append((VGroup(ci_bar(x - .48, *nn, NEUR, y0, sc, .8, q), T(n, 23).move_to([x, y0 - .32, 0])), ci_bar(x + .48, *hh, HEAD, y0, sc, .8, q), H(w, 26, {"neurons": NEUR, "heads": HEAD}.get(w, DIM)).move_to([x, y0 - .8, 0])))
        with self.beat("c1"):
            self.title("What carries the damage depends on the model")
            leg = VGroup(T("■ all neurons", 22, NEUR), T("■ all heads", 22, HEAD)).arrange(RIGHT, buff=.5).to_corner(UR, buff=.5).shift(1.05 * DOWN)
            self.play(Create(Line([-6.5, y0, 0], [6.5, y0, 0], color=DIM)), FadeIn(leg), FadeIn(T("Share of damage recovered, 95% intervals. Examples: Llama 40, Yi 11, Mistral 37, Qwen 28.", 20, DIM).move_to([0, -3.65, 0])))
            self.until(.35); self.play(FadeIn(G[0][0], shift=.2 * UP)); self.until(.8); self.play(FadeIn(G[0][1], shift=.2 * UP)); self.play(FadeIn(G[0][2]))
        with self.beat("c2"):
            self.play(FadeIn(G[1][0]), FadeIn(G[1][1])); self.until(.38); self.play(FadeIn(G[1][2])); self.until(.55); self.play(FadeIn(G[2][0]), FadeIn(G[2][1])); self.play(FadeIn(G[2][2]))
        with self.beat("c3"):
            self.play(*[Indicate(VGroup(g[0][0][1], g[1][1]), color=KEEP, scale_factor=1.05) for g in G[:3]], run_time=2); self.until(.6); self.play(*[Indicate(g[2], scale_factor=1.25, color=INK) for g in G[:3]], run_time=2)
        with self.beat("c4"):
            self.play(Create(DashedLine([3.2, y0 - 1, 0], [3.2, 1.3, 0], color=DIM)), FadeIn(G[3][0]), FadeIn(G[3][1])); self.play(FadeIn(G[3][2]))
            self.until(.4); self.play(FadeIn(T("exploratory", 20, DIM).move_to([4.8, y0 - 1.2, 0])))


class C9Handover(Ch):
    chapter = "9 · WHAT YOU INHERIT"

    def construct(self):
        def rows(items, fr, size=28, gap=.4, y=-.3):
            g = lines(*items, size=size, buff=gap).move_to([0, y, 0]).to_edge(LEFT, buff=1)
            for m, f in zip(g, fr): self.until(f); self.play(FadeIn(m, shift=.15 * RIGHT), run_time=.45)
            return g
        with self.beat("z1"):
            self.title("Know the limits before someone else points them out")
            rows(["•  Yi: only 11 examples, and a substitute model", "•  Llama and Yi share an architecture", "•  Synthetic tasks, one main setting", "•  Some rules changed on the way; every change is logged", "•  We know that the carrier differs, not why", "•  Version two claims no new method and no memory savings"], (.05, .25, .38, .53, .69, .82))
        with self.beat("z2"):
            self.title("The plan: two papers")
            for x, c, a, b, d, f in ((-3.3, KEEP, "Paper 1: the audit", "Workshop (non-archival)", "Full draft in paper/p1", .08), (3.3, NEUR, "Paper 2: the method", "Main conference", "Needs new experiments", .38)):
                t = VGroup(H(a, 32, c), T(b, 25, DIM), T(d, 26)).arrange(DOWN, buff=.35); self.until(f); self.play(FadeIn(VGroup(box(5.9, 2.8, c), t).move_to([x, .3, 0])))
            self.until(.62); self.play(FadeIn(T("Paper 2 goal: adapt eviction to each model's carrier, and beat the best rival", 26).move_to([0, -2.2, 0])))
        with self.beat("z3"):
            self.title("Fix these early")
            R = [("README.md", "still advertises the unsupported SubKV result"), ("paper/p1/main.tex", "says “keeps a 0.875 budget”; 87.5% is removed"), ("research/TEAM_HANDBOOK.md", "status section is out of date")]
            for i, ((a, b), f) in enumerate(zip(R, (.12, .4, .8))):
                g = VGroup(T(a, 27, NEUR, font="Consolas"), T(b, 27)).arrange(DOWN, aligned_edge=LEFT, buff=.14).move_to([-5.6, 1.3 - 1.5 * i, 0], aligned_edge=LEFT); self.until(f); self.play(FadeIn(g))
        with self.beat("z4"):
            self.title("Read in this order")
            R = [("research/FINDINGS_REPORT.md", "the whole story, with evidence labels"), ("paper/p1/main.tex", "the current draft"), ("configs/gates.yaml", "every decision rule"), ("stark/oracle/replay.py", "the replay oracle"), ("stark/paths/mediation.py", "the repair experiment")]
            for i, ((a, b), f) in enumerate(zip(R, (.18, .32, .43, .74, .86))):
                y = 1.6 - .9 * i; g = VGroup(H(str(i + 1), 32, KEEP).move_to([-6, y, 0]), T(a, 25, font="Consolas").move_to([-5.5, y, 0], aligned_edge=LEFT), T(b, 23, DIM).move_to([1.4, y, 0], aligned_edge=LEFT)); self.until(f); self.play(FadeIn(g), run_time=.4)
        with self.beat("z5", pad=2):
            self.title("If you remember one thing")
            a, b = H("Which tokens should we keep?", 38, DIM).move_to([0, 1.1, 0]), H("What breaks when we throw them away?", 46, KEEP).move_to([0, -.4, 0])
            self.until(.18); self.play(FadeIn(a)); self.until(.42); self.play(FadeIn(b, shift=.2 * UP)); self.until(.86); self.play(FadeIn(T("The answer depends on the model.", 32, NEUR).move_to([0, -1.9, 0])))
