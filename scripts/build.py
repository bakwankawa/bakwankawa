"""Draws every image on the profile. Standard library only: python3 scripts/build.py

The banner is kawung, a four-petal batik motif from Yogyakarta. Each topic below it has
its own kind of picture: a small game, heatmaps, browser windows, orbits and dials.
"""
import math
import random
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W = 960
THEMES = {
    "light": dict(ink="#1B2340", soft="#5A6178", indigo="#2F4596", soga="#A8641A", faint="#D3D9EC", panel="#EEF1FA", bg="#FFFFFF"),
    "dark": dict(ink="#E8EAF2", soft="#A0A8BD", indigo="#8EA6F2", soga="#E3A857", faint="#2C3553", panel="#171E33", bg="#0D1117"),
}


class Font:
    """Reads just enough of a TrueType file to turn text into outlines."""

    def __init__(self, path):
        self.d = d = Path(path).read_bytes()
        n = struct.unpack(">H", d[4:6])[0]
        self.t = {d[12 + i * 16:16 + i * 16].decode(): struct.unpack(">I", d[20 + i * 16:24 + i * 16])[0] for i in range(n)}
        self.upm = self.u16(self.t["head"] + 18)
        self.long = self.u16(self.t["head"] + 50)
        self.nh = self.u16(self.t["hhea"] + 34)
        c = self.t["cmap"]
        for i in range(self.u16(c + 2)):
            o = c + struct.unpack(">I", d[c + 8 + i * 8:c + 12 + i * 8])[0]
            if self.u16(o) == 4:
                self.c4 = o
        self.cache = {}

    def u16(self, o): return struct.unpack(">H", self.d[o:o + 2])[0]
    def i16(self, o): return struct.unpack(">h", self.d[o:o + 2])[0]

    def gid(self, ch):
        o, c = self.c4, ord(ch)
        s = self.u16(o + 6)
        for i in range(0, s, 2):
            if c <= self.u16(o + 14 + i):
                start = self.u16(o + 16 + s + i)
                if c < start: break
                delta, ro = self.u16(o + 16 + 2 * s + i), o + 16 + 3 * s + i
                r = self.u16(ro)
                if r == 0: return (c + delta) & 0xFFFF
                g = self.u16(ro + r + 2 * (c - start))
                return (g + delta) & 0xFFFF if g else 0
        raise ValueError(f"no glyph for {ch!r}")

    def adv(self, g): return self.u16(self.t["hmtx"] + 4 * min(g, self.nh - 1))

    def contours(self, g):
        if g in self.cache: return self.cache[g]
        l = self.t["loca"]
        a, b = (struct.unpack(">II", self.d[l + 4 * g:l + 4 * g + 8]) if self.long
                else (2 * self.u16(l + 2 * g), 2 * self.u16(l + 2 * g + 2)))
        out = []
        if a != b:
            o = self.t["glyf"] + a
            n, p = self.i16(o), o + 10
            if n >= 0:
                ends = [self.u16(p + 2 * i) for i in range(n)]
                p += 2 * n
                p += 2 + self.u16(p)
                fl = []
                while len(fl) <= ends[-1]:
                    f = self.d[p]; p += 1; fl.append(f)
                    if f & 8: fl += [f] * self.d[p]; p += 1
                axes = []
                for short, same in ((2, 16), (4, 32)):
                    v, vs = 0, []
                    for f in fl:
                        if f & short: v += self.d[p] if f & same else -self.d[p]; p += 1
                        elif not f & same: v += self.i16(p); p += 2
                        vs.append(v)
                    axes.append(vs)
                s = 0
                for e in ends:
                    out.append([(axes[0][i], axes[1][i], fl[i] & 1) for i in range(s, e + 1)]); s = e + 1
            else:
                while True:
                    f, sub = self.u16(p), self.u16(p + 2); p += 4
                    if f & 1: dx, dy = self.i16(p), self.i16(p + 2); p += 4
                    else: dx, dy = struct.unpack(">bb", self.d[p:p + 2]); p += 2
                    m = [1, 0, 0, 1]
                    k = 1 if f & 8 else 2 if f & 64 else 4 if f & 128 else 0
                    v = [self.i16(p + 2 * i) / 16384 for i in range(k)]; p += 2 * k
                    if k == 1: m = [v[0], 0, 0, v[0]]
                    if k == 2: m = [v[0], 0, 0, v[1]]
                    if k == 4: m = v
                    out += [[(x * m[0] + y * m[2] + dx, x * m[1] + y * m[3] + dy, on) for x, y, on in c] for c in self.contours(sub)]
                    if not f & 32: break
        self.cache[g] = out
        return out

    def width(self, s, size): return sum(self.adv(self.gid(c)) for c in s) * size / self.upm

    def path(self, s, x, y, size):
        k, out = size / self.upm, []
        for ch in s:
            g = self.gid(ch)
            for c in self.contours(g):
                pts = [(x + px * k, y - py * k, on) for px, py, on in c]
                full = []
                for i, q in enumerate(pts):  # add the implied on-curve midpoints
                    prev = pts[i - 1]
                    if not q[2] and not prev[2]: full.append(((q[0] + prev[0]) / 2, (q[1] + prev[1]) / 2, 1))
                    full.append(q)
                i0 = next(i for i, q in enumerate(full) if q[2])
                full = full[i0:] + full[:i0 + 1]
                out.append("M%.1f %.1f" % full[0][:2])
                i = 1
                while i < len(full):
                    if full[i][2]: out.append("L%.1f %.1f" % full[i][:2]); i += 1
                    else: out.append("Q%.1f %.1f %.1f %.1f" % (*full[i][:2], *full[i + 1][:2])); i += 2
                out.append("Z")
            x += self.adv(g) * k
        return "".join(out)


BOLD = Font(ROOT / "scripts/fonts/BricolageGrotesque-Bold.ttf")
REG = Font(ROOT / "scripts/fonts/BricolageGrotesque-Regular.ttf")
MONO = Font(ROOT / "scripts/fonts/IBMPlexMono-Regular.ttf")


class Art:
    def __init__(self, h, title): self.h, self.title, self.b, self.css = h, title, [], []

    def add(self, s): self.b.append(s)

    def anim(self, total, frames, delay=0, ease="ease-in-out"):
        """Class attribute for an endless animation. frames: [(seconds, css)]. Without motion, the finished picture shows."""
        keys = "".join(f"{100 * t / total:.2f}%{{{css}}}" for t, css in frames)
        if keys not in self.css: self.css.append(keys)
        n = self.css.index(keys)
        return f'class="m" style="animation:a{n} {total}s {ease} {delay:.2f}s infinite"'

    def show(self, start, total, pop=False):
        """Open a group that appears at `start` seconds and stays until the story restarts."""
        off, on = ("opacity:0;transform:scale(.6)", "opacity:1;transform:none") if pop else ("opacity:0", "opacity:1")
        self.add(f"<g {self.anim(total, [(0, off), (start, off), (start + .4, on), (total - .4, on), (total, off)])}>")

    def end(self): self.add("</g>")

    def text(self, s, x, y, size=26, color="ink", font=REG, anchor="start"):
        w = font.width(s, size)
        x -= {"start": 0, "middle": w / 2, "end": w}[anchor]
        assert x >= -1 and x + w <= W + 1, f"text runs off the image: {s!r}"
        fill = color if color[0] == "#" else f"{{{color}}}"
        self.add(f'<path fill="{fill}" d="{font.path(s, x, y, size)}"/>')

    def kawung(self, cx, cy, cell, v, color="indigo", delay=None):
        """One number, 0 to 1, as a four-petal flower."""
        r = cell / 2 * (0.3 + 0.7 * max(0, min(1, v)))
        anim = "" if delay is None else " " + self.anim(7, [(0, "transform:none"), (1.4, "transform:scale(.45) rotate(45deg)"), (2.8, "transform:rotate(90deg)"), (7, "transform:rotate(90deg)")], delay)
        self.add(f'<g transform="translate({cx:.1f} {cy:.1f}) scale({r:.2f})"><g{anim}><use href="#k" fill="{{{color}}}"/></g></g>')

    def rect(self, x, y, w, h, fill="none", rx=10, stroke=None, sw=3, extra=""):
        f = fill if fill == "none" or fill[0] == "#" else f"{{{fill}}}"
        st = f' stroke="{{{stroke}}}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{f}"{st} {extra}/>')

    def dot(self, x, y, r, fill="ink", extra=""):
        f = fill if fill[0] == "#" else f"{{{fill}}}"
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{f}" {extra}/>')

    def line(self, d, color="soft", width=3, extra=""):
        c = color if color[0] == "#" else f"{{{color}}}"
        self.add(f'<path fill="none" stroke="{c}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" d="{d}" {extra}/>')

    def save(self, name):
        petal = "M.1 .1C.12 .52 .42 .9 .93 .93C.9 .42 .52 .12 .1 .1Z"
        flower = "".join(f'<path d="{petal}" transform="rotate({a})"/>' for a in (0, 90, 180, 270))
        css = "".join(f"@keyframes a{n}{{{keys}}}" for n, keys in enumerate(self.css))
        css += (".box .m,.m.box{transform-box:fill-box;transform-origin:center}.still{display:none}"
                "@media(prefers-reduced-motion:reduce){.m{animation:none!important}.mover{display:none}.still{display:inline}}")
        body = "\n".join(self.b)
        for theme, colors in THEMES.items():
            b = body
            for k, v in colors.items(): b = b.replace("{" + k + "}", v)
            (ROOT / f"assets/{name}-{theme}.svg").write_text(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" role="img"><title>{self.title}</title>'
                f'<style>{css}</style><defs><g id="k">{flower}</g></defs>\n{b}\n</svg>\n')


def hero():
    a = Art(372, "Mahatma Kawa")
    cell = 60
    for r in range(3):
        for c in range(16):
            d = math.hypot(c - 11.5, (r - 1) * 1.3)
            v = 0.12 + 0.88 * math.exp(-(d / 5.2) ** 2)
            a.kawung(cell * (c + .5), cell * (r + .5), cell, v, "soga" if d < 1.6 else "indigo" if v > .3 else "faint", d * .28 - 7)
    a.text("Mahatma Kawa", 0, 282, 92, font=BOLD)
    a.text("I build with language models, and I like knowing why they work.", 0, 342, 31, "soft")
    a.save("hero")


def dream():
    """A tiny platform game: two runs fall in one hole, a dream writes a note, the third run jumps."""
    a = Art(742, "Two runs fall into the same hole. After a dream adds a note to the context, the third run jumps it")
    night, paper, dark = "#1A2350", "#F4E3C1", "#1B2340"
    total = 13  # seconds for one full loop of the story

    def robot(color):
        return (f'<path d="M-10 0V-8M10 0V-8" stroke="{{{color}}}" stroke-width="6" stroke-linecap="round"/>'
                f'<rect x="-20" y="-42" width="40" height="34" rx="9" fill="{{{color}}}"/><path d="M0 -42V-52" stroke="{{{color}}}" stroke-width="4"/>'
                f'<circle cy="-54" r="5" fill="{{{color}}}"/><circle cx="-3" cy="-27" r="4.5" fill="{{bg}}"/><circle cx="11" cy="-27" r="4.5" fill="{{bg}}"/>')

    def chip(x, y, label, fill, ink):
        w = REG.width(label, 25) + 28
        a.rect(x, y, w, 40, fill, 8)
        a.text(label, x + 14, y + 28, 25, ink)
        return x + w + 10

    def lane(y, name, note, verdict, start, seconds):
        color, ground = ("soga" if note else "indigo"), y + 112
        a.text(name, 0, y + 34, 30, font=BOLD)
        a.text("Context", 0, y + 72, 25, "soft")
        x = chip(0, y + 86, "task", "panel", "ink")
        if note:
            a.show(6.9, total); chip(x, y + 86, "note", paper, dark); a.end()
        a.rect(226, y, 734, 160, "panel", 14)
        a.add(f'<path fill="{{faint}}" d="M226 {ground}H590V{y + 160}H240A14 14 0 0 1 226 {y + 146}ZM676 {ground}H960V{y + 146}A14 14 0 0 1 946 {y + 160}H676Z"/>')
        a.line(f"M548 {ground}V{ground - 30}", "soft", 7)  # the tree that marks the hole
        a.dot(548, ground - 46, 24, "soft")
        a.line(f"M912 {ground}V{ground - 72}", "soft", 5)
        a.add(f'<path fill="{{soga}}" d="M914 {ground - 74}L946 {ground - 60}L914 {ground - 46}Z"/>')
        if note: path, end = f"M262 {ground}H572C600 {y - 4} 666 {y - 4} 694 {ground}H872", (872, ground)
        else: path, end = f"M262 {ground}H596C622 {ground} 633 {ground + 12} 633 {y + 152}", (633, y + 152)
        a.line(path, color, 4, 'stroke-dasharray="2 11"')
        a.show(start + seconds * (.8 if note else 1), total)
        a.text(verdict, 246, y + 38, 27, color, BOLD)
        a.end()
        t0, t1 = start / total, (start + seconds) / total
        a.add(f'<g class="still" transform="translate({end[0]} {end[1]})">{robot(color)}</g>')
        a.add(f'<g class="mover">{robot(color)}<animateMotion dur="{total}s" repeatCount="indefinite" calcMode="linear" '
              f'keyPoints="0;0;1;1" keyTimes="0;{t0:.3f};{t1:.3f};1" path="{path}"/></g>')

    lane(0, "Run 1", False, "Falls in the hole", .5, 2.4)
    lane(180, "Run 2", False, "Falls in the same hole", 3.4, 2.4)
    a.rect(0, 364, W, 116, night, 18)
    a.add('<path fill="#F2C879" d="M66 392A30 30 0 1 0 66 450A36 36 0 0 1 66 392Z"/>')
    a.text("Dream", 92, 414, 30, "#FFFFFF", BOLD)
    a.text("reads both runs, writes a note", 92, 450, 25, "#C9D4F7")
    a.show(6.2, total)
    a.rect(494, 384, 442, 76, paper, 6)
    a.text("hole after the tree: jump", 519, 431, 25, dark, MONO)
    a.end()
    lane(502, "Run 3", True, "Jumps it", 7.6, 3.4)
    a.text("The model is the same in all three runs. Only its context changed.", 0, 716, 26, "soft")
    a.save("dream")


def matmul(B, A): return [[sum(b * A[k][j] for k, b in enumerate(row)) for j in range(len(A[0]))] for row in B]


def fit(target, rank, steps=4000, lr=.03):
    """Plain gradient descent on B x A, with B starting at zero, as LoRA does."""
    n, rnd = len(target), random.Random(0)
    A = [[rnd.gauss(0, .3) for _ in range(n)] for _ in range(rank)]
    B = [[0.0] * rank for _ in range(n)]
    for _ in range(steps):
        P = matmul(B, A)
        E = [[P[i][j] - target[i][j] for j in range(n)] for i in range(n)]
        gB = [[sum(E[i][j] * A[k][j] for j in range(n)) for k in range(rank)] for i in range(n)]
        gA = [[sum(E[i][j] * B[i][k] for i in range(n)) for j in range(n)] for k in range(rank)]
        B = [[B[i][k] - lr * gB[i][k] for k in range(rank)] for i in range(n)]
        A = [[A[k][j] - lr * gA[k][j] for j in range(n)] for k in range(rank)]
    P = matmul(B, A)
    err = sum((P[i][j] - target[i][j]) ** 2 for i in range(n) for j in range(n))
    return P, err / sum(x * x for r in target for x in r)


def lora():
    """Heatmaps: darker squares are bigger numbers."""
    a = Art(700, "LoRA trains a small change, and a low rank is often enough to hold it")
    n, C, top = 10, 22, 6
    B = [[.5 + .5 * math.sin(i * 1.1), .5 + .5 * math.cos(i * .7)] for i in range(n)]
    A = [[.5 + .5 * math.cos(j * .9) for j in range(n)], [.5 + .5 * math.sin(j * 1.3 + 1) for j in range(n)]]
    base = [[.2 + .8 * abs(math.sin(i * 2.7 + j * 1.9 + i * j)) for j in range(n)] for i in range(n)]

    ripple = [(0, "opacity:1"), (.9, "opacity:.12"), (1.8, "opacity:1"), (6, "opacity:1")]

    def heat(m, x, y, color, c=C, start=None):
        """With a start time, the squares update in a wave, one diagonal after another."""
        for d in range(len(m) + len(m[0]) - 1):
            if start is not None: a.add(f"<g {a.anim(6, ripple, start + d * .11 - 6)}>")
            for i, r in enumerate(m):
                j = d - i
                if not 0 <= j < len(r): continue
                v = r[j]
                a.rect(x + c * j, y + c * i, c - 2, c - 2, color or ("soga" if v > 0 else "indigo"), 2, extra=f'opacity="{max(.06, min(1, abs(v))):.2f}"')
            if start is not None: a.end()
    mid = top + n * C / 2
    change = [[x / 2 for x in r] for r in matmul(B, A)]
    heat(base, 0, top, "indigo")
    a.text("+", 262, mid + 14, 44, "soft", anchor="middle")
    heat(B, 304, top, "soga", start=0)
    a.text("×", 382, mid + 14, 44, "soft", anchor="middle")
    heat(A, 416, mid - C, "soga", start=.4)
    a.text("=", 688, mid + 14, 44, "soft", anchor="middle")
    heat(base, 740, top, "indigo")
    heat([[v if v > .3 else 0 for v in r] for r in change], 740, top, "soga", start=1.4)
    for s1, s2, x, col in (("Frozen", "never updated", 0, "indigo"), ("Trained", "two thin matrices", 304, "soga"), ("Adapted", "same shape", 740, "ink")):
        a.text(s1, x, 266, 29, col, BOLD)
        a.text(s2, x, 298, 24, "soft")
    # Second row: the same change, learned at three ranks. Real fits, not drawings.
    rnd = random.Random(3)
    target = [[math.sin(i * 1.1) * math.cos(j * .9) + .7 * math.cos(i * .7) * math.sin(j * 1.3 + 1) + rnd.gauss(0, .1)
               for j in range(n)] for i in range(n)]
    peak = max(abs(v) for r in target for v in r)
    a.text("How much of a change can each rank learn?", 0, 384, 30, font=BOLD)
    cells = [("The change", "100 numbers", target)]
    for rank in (1, 2, 3):
        got, err = fit(target, rank)
        print(f"lora rank {rank}: {1 - err:.1%} learned")
        cells.append((f"Rank {rank}", f"{1 - err:.0%} of it", got))
    for k, (name, note, m) in enumerate(cells):
        x = k * 253
        heat([[v / peak for v in r] for r in m], x, 416, None, 20, k * .9 if k else None)
        a.text(name, x, 656, 28, font=BOLD)
        a.text(note, x, 688, 25, "soft")
    a.save("lora")


def harness():
    """A frame around the model, then two browser windows: the claim against the page."""
    a = Art(690, "A harness checks what happened instead of trusting what the model says")
    T = 13
    a.rect(3, 22, 954, 172, "none", 22, "soga", 5)
    a.rect(34, 0, 150, 44, "bg", 0)
    a.text("Harness", 46, 34, 31, "soga", BOLD)
    a.rect(34, 62, 178, 104, "indigo", 12)
    a.text("Model", 123, 125, 32, "bg", BOLD, "middle")
    for i, (name, what) in enumerate((("Tools", "what it can do"), ("Context", "what it sees"), ("Guardrails", "what stops it"))):
        x = 236 + i * 234
        a.rect(x, 62, 218, 104, "panel", 12)
        a.text(name, x + 20, 106, 29, font=BOLD)
        a.text(what, x + 20, 144, 25, "soft")
        # each part lights up in turn, over and over
        a.add(f'<g opacity="0" {a.anim(6, [(0, "opacity:0"), (.5, "opacity:1"), (1.5, "opacity:1"), (2, "opacity:0"), (6, "opacity:0")], i * 2 - 6)}>')
        a.rect(x, 62, 218, 104, "none", 12, "soga", 5)
        a.end()
    a.add('<g class="mover"><circle r="11" fill="{soga}"><animateMotion dur="9s" repeatCount="indefinite" path="M25 22H935A22 22 0 0 1 957 44V172A22 22 0 0 1 935 194H25A22 22 0 0 1 3 172V44A22 22 0 0 1 25 22Z"/></circle></g>')

    def window(x, title):
        a.text(title, x, 262, 30, font=BOLD)
        a.rect(x, 282, 390, 246, "panel", 14)
        for k in range(3): a.dot(x + 24 + k * 24, 304, 7, "faint")
        a.line(f"M{x} 326H{x + 390}", "faint", 2)

    def claim(x, start):
        a.add('<g class="box">'); a.show(start, T, True)
        a.rect(x, 548, 306, 56, "indigo", 28)
        a.add(f'<path fill="{{indigo}}" d="M{x + 34} 556L{x + 30} 532L{x + 72} 552Z"/>')
        a.text("“Done, I upvoted it.”", x + 153, 585, 27, "bg", BOLD, "middle")
        a.end(); a.end()

    window(0, "First try")
    a.text("Please sign in", 34, 372, 28, font=BOLD)
    for k in range(2): a.rect(34, 392 + k * 46, 322, 36, "bg", 6, "faint", 2)
    a.rect(34, 486, 110, 30, "faint", 6)
    window(570, "Second try")
    for k in range(3):
        y = 366 + k * 56
        arrow = f'd="M{600} {y + 12}L{616} {y - 14}L{632} {y + 12}Z"/>'
        a.add('<path fill="{faint}" ' + arrow)
        if k == 0: a.show(7.6, T); a.add('<path fill="{soga}" ' + arrow); a.end()
        a.rect(652, y - 10, (270, 220, 248)[k], 18, "ink" if k == 0 else "faint", 9)
    claim(0, .6); claim(570, 8.6)
    a.show(2.4, T); a.text("Page check: no vote", 0, 654, 29, font=BOLD); a.end()
    a.show(10.2, T); a.text("Page check: vote is there", 570, 654, 29, "soga", BOLD); a.end()
    a.show(4.2, T)
    a.line("M412 404H546M530 388L548 404L530 420", "soga", 5)
    a.text("Harness", 480, 350, 26, "soga", BOLD, "middle")
    a.text("signs in", 480, 380, 26, "soga", anchor="middle")
    a.end()
    # a pointer crosses the second page and clicks the vote arrow
    far, there = "transform:translate(250px,130px)", "transform:translate(0,0)"
    a.add(f'<g opacity="0" {a.anim(T, [(0, "opacity:0;" + far), (5.4, "opacity:0;" + far), (5.8, "opacity:1;" + far), (7.3, "opacity:1;" + there), (7.5, "opacity:1;transform:translate(0,5px)"), (7.7, "opacity:1;" + there), (8.6, "opacity:1;" + there), (9, "opacity:0;" + there), (T, "opacity:0;" + far)])}>')
    a.add('<path fill="{ink}" stroke="{bg}" stroke-width="3" stroke-linejoin="round" d="M618 366V402L627 394L634 409L642 405L635 391L647 390Z"/>')
    a.end()
    a.save("harness")


def loops():
    """Orbits for the four loops, then what a careless outer loop does to the scores."""
    a = Art(850, "Four loops, each wrapped around the last, and how the outer one can fool itself")
    cx, cy = 235, 236
    rows = [("Hill climbing loop", "reads traces, tunes the harness", 218, "soga", 9, "", 20),
            ("Event-driven loop", "a message or a schedule starts a run", 164, "indigo", 5, "1 15", 10),
            ("Verification loop", "grades the result, sends it back", 110, "indigo", 5, "22 12", 5),
            ("Agent loop", "calls tools until the task is done", 56, "indigo", 5, "", 2.5)]
    for i, (name, what, r, color, sw, dash, sec) in enumerate(rows):
        y = 46 + i * 116
        circle = f"M{cx} {cy - r}A{r} {r} 0 0 1 {cx} {cy + r}A{r} {r} 0 0 1 {cx} {cy - r}"
        step = sum(map(int, dash.split()))  # dashed rings turn too
        a.line(circle, color, sw, f'stroke-dasharray="{dash}" {a.anim(1.6, [(0, "stroke-dashoffset:0"), (1.6, f"stroke-dashoffset:{-step}")], ease="linear")}' if dash else "")
        a.line(f"M{cx - 9} {cy + r - 13}L{cx - 24} {cy + r}L{cx - 9} {cy + r + 13}", color, sw if sw < 9 else 7)
        a.line(f"M506 {y - 10}H554", color, sw, f'stroke-dasharray="{dash}"' if dash else "")
        a.text(name, 572, y, 30, "soga" if color == "soga" else "ink", BOLD)
        for k, part in enumerate((what[:what.index(",") + 1], what[what.index(",") + 2:]) if "," in what else (what.rsplit(" ", 3)[0], " ".join(what.rsplit(" ", 3)[1:]))):
            a.text(part, 572, y + 33 + k * 29, 25, "soft")
        a.add(f'<g class="mover"><circle r="{11 if sw < 9 else 14}" fill="{{ink}}"><animateMotion dur="{sec}s" repeatCount="indefinite" path="{circle}"/></circle></g>')
    # Scores from the small program in the README, after each change it kept.
    a.text("Climbing on the practice score alone", 0, 548, 30, font=BOLD)
    X, Y = [40, 270, 500, 730], lambda v: 790 - v * 190
    for v in (0, .5, 1): a.line(f"M20 {Y(v):.0f}H750", "faint", 2)
    T, at = 12, (0, 1.6, 4, 6.4)  # when each change lands
    for scores, color, name in (((.25, .5, .75, 1), "indigo", "Practice"), ((.5, .75, 1, .5), "soga", "Hidden")):
        pts = [(x, Y(v)) for x, v in zip(X, scores)]
        for k, (x, y) in enumerate(pts):
            if k:
                (x0, y0), n = pts[k - 1], math.dist(pts[k - 1], (x, y))
                off, on = f"opacity:0;stroke-dashoffset:{n:.0f}", "opacity:1;stroke-dashoffset:0"
                a.line(f"M{x0} {y0:.0f}L{x} {y:.0f}", color, 6, f'stroke-dasharray="{n:.0f} {n + 20:.0f}" '
                       + a.anim(T, [(0, off), (at[k] - .01, off), (at[k], off.replace("opacity:0", "opacity:1")), (at[k] + 1, on), (T - .4, on), (T, on.replace("opacity:1", "opacity:0"))]))
                a.show(at[k] + .8, T)
            a.dot(x, y, 9, color)
            if k: a.end()
        a.show(at[-1] + 1.2, T)
        a.text(f"{name} {scores[-1]:.0%}", 768, Y(scores[-1]) + 9, 27, color, BOLD)
        a.end()
    for x, t in zip(X, ("start", "1st change", "2nd change", "3rd change")):
        a.text(t, x, 836, 25, "soft", anchor="start" if t == "start" else "middle")
    a.save("loops")


def softmax(z):
    t = sum(math.exp(x) for x in z)
    return [math.exp(x) / t for x in z]


def semif():
    """A race on one time axis: reading the decision takes one pass, writing it takes nine."""
    a = Art(806, "One pass is enough: the decision is read while the written answer is still on its way")
    T, begin, each, col = 11, .6, .8, W / 9  # seconds for the story, its start, one pass; width of one pass

    a.rect(0, 0, 560, 66, "panel", 30)
    a.add('<path fill="{panel}" d="M40 58L30 86L78 60Z"/>')
    a.text("Compare our last three reports", 30, 43, 29)
    a.text("How much work is this?", 960, 43, 29, "ink", BOLD, "end")

    def block(k, y, label, fill, ink):
        a.add('<g class="box">'); a.show(begin + (k + 1) * each - .4, T, True)
        a.rect(k * col + 4, y, col - 8, 60, fill, 8)
        a.text(label, (k + .5) * col, y + 40, 28, ink, BOLD, "middle")
        a.end(); a.end()

    words, probs = ["easy", "medium", "hard"], softmax([0, 1.25, 2.35])
    a.text("Read the scores", 0, 146, 30, "soga", BOLD)
    a.text("1 pass", 960, 148, 40, "soga", BOLD, "end")
    a.rect(4, 166, W - 8, 60, "none", 8, "faint", 2)
    block(0, 166, "read", "soga", "bg")
    a.show(begin + each, T); a.text("Done. The rest of this time is saved.", col + 20, 205, 27, "soga", BOLD); a.end()
    a.text("Write the answer", 0, 292, 30, font=BOLD)
    a.text("9 passes", 960, 294, 40, "ink", BOLD, "end")
    a.rect(4, 312, W - 8, 60, "none", 8, "faint", 2)
    for k, t in enumerate(["{", "“", "level", "”", ":", "“", "hard", "”", "}"]):
        block(k, 312, t, "indigo" if t == "hard" else "panel", "bg" if t == "hard" else "ink")
    a.line("M4 402H774M760 392L774 402L760 412", "soft", 3)
    a.text("inference time", 960, 411, 25, "soft", anchor="end")
    far = f"transform:translate({W - 8}px,0)"
    a.add(f'<g opacity="0" {a.anim(T, [(0, "opacity:0;transform:none"), (begin - .1, "opacity:0;transform:none"), (begin, "opacity:1;transform:none"), (begin + 9 * each, "opacity:1;" + far), (begin + 9 * each + .4, "opacity:0;" + far), (T, "opacity:0;" + far)], ease="linear")}>')
    a.line("M4 160V232M4 306V402", "ink", 4)
    a.end()

    for k, (word, q) in enumerate(zip(words, probs)):
        cx, best, r = 160 + k * 320, q == max(probs), 84
        full, half = 2 * math.pi * r, math.pi * r
        arc = f"M{cx - r} 540A{r} {r} 0 0 1 {cx + r} 540"
        a.line(arc, "faint", 22)
        zero, there = f"stroke-dasharray:0 {full:.1f}", f"stroke-dasharray:{half * q:.1f} {full:.1f}"
        t0 = begin + each - .1
        a.line(arc, "soga" if best else "indigo", 22, f'stroke-dasharray="{half * q:.1f} {full:.1f}" ' + a.anim(T, [
            (0, "opacity:0;" + zero), (t0, "opacity:0;" + zero), (t0 + .1, "opacity:1;" + zero), (t0 + .6, "opacity:1;" + there), (T - .4, "opacity:1;" + there), (T, "opacity:0;" + there)]))
        a.show(t0 + .4, T)
        a.text(f"{q:.0%}", cx, 536, 38, "soga" if best else "ink", BOLD, "middle")
        a.end()
        a.text(word, cx, 592, 29, "ink", BOLD if best else REG, "middle")

    a.show(2.1, T); a.line("M480 620V656M466 643L480 657L494 643", "soft", 4); a.end()
    a.rect(0, 674, W, 126, "panel", 14)
    a.show(2.4, T); a.rect(10, 686, W - 20, 54, "none", 10, "soga", 4); a.end()  # the branch taken
    a.text("if", 32, 724, 30, "soga", BOLD)
    a.text("hard is above 50%", 66, 724, 30)
    a.text("use the large model", 420, 724, 30, font=BOLD)
    a.text("else", 32, 776, 30, "soga", BOLD)
    a.text("use the small one", 420, 776, 30, font=BOLD)
    a.save("semif")


if __name__ == "__main__":
    for draw in (hero, dream, lora, harness, loops, semif): draw()
    print("ok")
