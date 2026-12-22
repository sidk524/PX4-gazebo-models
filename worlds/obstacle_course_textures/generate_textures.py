#!/usr/bin/env python3
"""Generates the surface textures of the obstacle_course world.

usage: generate_textures.py [--force]     (slam_navigation_launch.py runs it when a file is missing)

The world's obstacles used to be flat single colours, which gives a camera nothing to see: stereo
depth finds no matches and visual odometry no features. These are grey detail maps in the style of
real and man-made surfaces: a concrete floor, and for the obstacles very different kinds (bark,
plywood, blockwork, scuffed paint, hazard stripes, tiles, planks, corrugated sheet, camouflage,
panels, spots, graffiti, posters, dense collage), each with signs and marks on top. Detail runs from a few
millimetres to about a metre. The world multiplies
them by each obstacle's own colour (material diffuse).

Every visual in the world names its own file, <kind>_<where>.jpg, and each file is generated from a
seed made from its name: no two surfaces are alike (identical textures make a SLAM system match
different places), and the same name always gives the same picture. The files are not in git.
Floor tiles are 2048 px over 8 m, the rest 1024 px over at most 4 m: about 4 mm per texel.
"""
import os
import re
import sys
import zlib

import cv2
import numpy as np

N = 1024   # set per file in main()


def fractal(rng, octaves, persistence=0.55, stretch=(1, 1)):
    """Sum of smooth random fields, coarse to fine; values about -1..1. stretch elongates along (x, y)."""
    out = np.zeros((N, N), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = 2 ** (o + 2)
        field = rng.random((max(2, cells // stretch[1]), max(2, cells // stretch[0]))).astype(np.float32)
        out += amp * cv2.resize(field, (N, N), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= persistence
    out = out / total
    return (out - out.mean()) / (3 * out.std())


def save(name, img):
    img = np.clip(img, 0, 1).astype(np.float32)
    if MARKED:
        marks(np.random.default_rng(zlib.crc32(("marks" + os.path.basename(name)).encode())), img)
    cv2.imwrite(name, cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def speckle(rng, img, count, radius, strength):
    for x, y in rng.integers(0, N, size=(count, 2)):
        r = int(rng.integers(1, radius + 1))
        cv2.circle(img, (int(x), int(y)), r, float(np.clip(img[y, x] + rng.normal(0, strength), 0, 1)), -1, lineType=cv2.LINE_AA)


def concrete(rng, name):
    img = 0.78 + 0.10 * fractal(rng, 8) + 0.05 * fractal(rng, 3)            # mottling and large stains
    speckle(rng, img, 9000 * (N // 1024) ** 2, 2, 0.10)                       # aggregate
    img += rng.normal(0, 0.025, (N, N)).astype(np.float32)                    # grain
    for _ in range(int(rng.integers(4, 9)) * (N // 1024) ** 2):             # hairline cracks
        p = rng.uniform(0, N, 2)
        for _ in range(int(rng.integers(40, 120))):
            q = p + rng.normal(0, 1, 2) * 6 + rng.uniform(-1, 1, 2) * 8
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), 0.45, 1, lineType=cv2.LINE_AA)
            p = q
    for k in range(0, N, N // 2):                                             # slab joints every 4 m
        img[k:k + 3, :] *= 0.75
        img[:, k:k + 3] *= 0.75
    for _ in range(int(rng.integers(3, 8))):                                  # stains and patches: large, all different
        c = tuple(int(v) for v in rng.integers(0, N, 2)); ax = tuple(int(v) for v in rng.integers(N // 30, N // 6, 2))
        blob = np.zeros((N, N), np.float32); cv2.ellipse(blob, c, ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        img += float(rng.uniform(-0.12, 0.08)) * cv2.GaussianBlur(blob, (0, 0), N / 100)
    save(name, img)


def blockwork(rng, name):
    img = np.zeros((N, N), np.float32)
    rows = 16                                                                 # courses 0.25 m high on a 4 m face
    bh = N // rows
    for r in range(rows):
        x = -int(rng.integers(0, N // 8))
        while x < N:
            bw = int(rng.integers(N // 11, N // 6))                             # blocks 0.36-0.67 m long, all different
            x0, x1 = max(0, x), min(N, x + bw)
            if x1 > x0:
                img[r * bh:(r + 1) * bh, x0:x1] = 0.80 + rng.normal(0, 0.07)
            if 0 < x < N:
                img[r * bh:(r + 1) * bh, max(0, x - 2):x + 2] = 0.55            # vertical mortar
            x += bw
        img[r * bh:r * bh + 4, :] = 0.55                                      # horizontal mortar
    for _ in range(int(rng.integers(2, 6))):                                  # damp patches and repairs
        c = tuple(int(v) for v in rng.integers(0, N, 2)); ax = tuple(int(v) for v in rng.integers(N // 20, N // 5, 2))
        blob = np.zeros((N, N), np.float32); cv2.ellipse(blob, c, ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        img += float(rng.uniform(-0.15, 0.08)) * cv2.GaussianBlur(blob, (0, 0), N / 80)
    img += 0.07 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32)
    speckle(rng, img, 5000, 2, 0.08)
    save(name, img)


def bark(rng, name):
    ridges = np.abs(fractal(rng, 7, 0.6, stretch=(1, 8)))                     # long vertical ridges
    img = 0.80 - 0.30 * ridges + 0.08 * fractal(rng, 8) + rng.normal(0, 0.03, (N, N)).astype(np.float32)
    speckle(rng, img, 3000, 3, 0.08)                                          # knots and lichen
    save(name, img)


def plywood(rng, name):
    y = np.linspace(0, 1, N, dtype=np.float32)[:, None]
    warp = 0.04 * fractal(rng, 4, stretch=(8, 1))
    grain = 0.5 + 0.5 * np.sin(2 * np.pi * 60 * (y + warp))                   # wavy grain lines
    img = 0.80 + 0.07 * (grain - 0.5) + 0.08 * fractal(rng, 7, stretch=(8, 1)) + rng.normal(0, 0.02, (N, N)).astype(np.float32)
    speckle(rng, img, 400, 6, 0.10)                                           # knots
    img[:, N // 2 - 2:N // 2 + 2] *= 0.7                                      # panel seam
    for x, yy in rng.integers(20, N - 20, size=(40, 2)):                      # screws and scuffs
        cv2.circle(img, (int(x), int(yy)), 3, 0.4, -1, lineType=cv2.LINE_AA)
    save(name, img)


def scuffed_paint(rng, name):
    img = 0.82 + 0.06 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32)
    for _ in range(140):                                                      # scratches
        p = rng.uniform(0, N, 2)
        q = p + rng.normal(0, 1, 2) * rng.uniform(10, 120)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), float(rng.uniform(0.45, 0.95)), 1, lineType=cv2.LINE_AA)
    chips = fractal(rng, 6) > 0.42                                            # chipped patches
    img[chips] -= 0.22
    speckle(rng, img, 2500, 2, 0.08)
    save(name, img)


def stripes(rng, name):
    """Hazard stripes at a random angle and width, worn."""
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    ang = rng.uniform(0.3, 1.2) * rng.choice([-1, 1]); width = rng.uniform(N / 14, N / 6)
    band = np.floor((xx * np.cos(ang) + yy * np.sin(ang)) / width) % 2
    img = 0.35 + 0.55 * band + 0.06 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32)
    img[fractal(rng, 6) > 0.5] -= 0.15
    save(name, img)


def checker(rng, name):
    """Tiles of one random size, every tile a different grey, with grout."""
    t = int(rng.integers(N // 14, N // 5))
    img = np.zeros((N, N), np.float32)
    for r in range(0, N, t):
        for c in range(0, N, t):
            img[r:r + t, c:c + t] = (0.9 if ((r // t + c // t) % 2) else 0.45) + rng.normal(0, 0.06)
        img[r:r + 3, :] = 0.3
    for c in range(0, N, t):
        img[:, c:c + 3] = 0.3
    img += 0.05 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32)
    save(name, img)


def planks(rng, name):
    """Boards of random widths, each with its own tone and grain, gaps and nails."""
    img = np.zeros((N, N), np.float32)
    grain = fractal(rng, 7, stretch=(1, 8))
    x = 0
    while x < N:
        w = int(rng.integers(N // 12, N // 5))
        img[:, x:x + w] = rng.uniform(0.5, 0.9) + 0.10 * np.roll(grain, int(rng.integers(0, N)), axis=0)[:, x:x + w]
        img[:, x:x + 4] = 0.2
        for y in rng.integers(20, N - 20, 4):
            cv2.circle(img, (min(N - 1, x + w // 2), int(y)), 4, 0.25, -1, lineType=cv2.LINE_AA)
        x += w
    for _ in range(int(rng.integers(2, 6))):
        y = int(rng.integers(0, N)); img[y:y + 5, :] *= 0.5                        # cross battens
    save(name, img + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def corrugated(rng, name):
    """Corrugated sheet: ribs, sheet seams and rust."""
    xx = np.mgrid[0:N, 0:N][1].astype(np.float32)
    period = rng.uniform(N / 40, N / 18)
    img = 0.62 + 0.20 * np.sin(2 * np.pi * xx / period) + 0.05 * fractal(rng, 8)
    rust = fractal(rng, 6)
    img[rust > 0.35] -= 0.25 + 0.1 * rust[rust > 0.35]
    for y in rng.integers(0, N, int(rng.integers(1, 4))):
        img[int(y):int(y) + 6, :] *= 0.55
    save(name, img + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def camo(rng, name):
    """Camouflage: large blotches in four tones."""
    f1 = fractal(rng, 5)
    img = np.select([f1 < -0.25, f1 < 0.0, f1 < 0.3], [0.3, 0.5, 0.7], 0.9).astype(np.float32)
    save(name, img + 0.04 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def panels(rng, name):
    """Rectangular panels of different sizes and tones with bolted edges."""
    img = np.full((N, N), 0.7, np.float32)
    def split(x0, y0, x1, y1, depth):
        if depth == 0 or min(x1 - x0, y1 - y0) < N // 8 or rng.random() < 0.15:
            img[y0:y1, x0:x1] = rng.uniform(0.35, 0.95)
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), 0.2, 3)
            for bx, by in ((x0 + 12, y0 + 12), (x1 - 12, y0 + 12), (x0 + 12, y1 - 12), (x1 - 12, y1 - 12)):
                cv2.circle(img, (bx, by), 5, 0.15, -1, lineType=cv2.LINE_AA)
            return
        if (x1 - x0 > y1 - y0) == (rng.random() < 0.8):
            m = int(rng.uniform(0.3, 0.7) * (x1 - x0)) + x0; split(x0, y0, m, y1, depth - 1); split(m, y0, x1, y1, depth - 1)
        else:
            m = int(rng.uniform(0.3, 0.7) * (y1 - y0)) + y0; split(x0, y0, x1, m, depth - 1); split(x0, m, x1, y1, depth - 1)
    split(0, 0, N, N, 4)
    save(name, img + 0.05 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def spots(rng, name):
    """Discs and rings of many sizes on a plain ground."""
    img = np.full((N, N), rng.uniform(0.45, 0.6), np.float32)
    for _ in range(int(rng.integers(60, 140))):
        c = tuple(int(v) for v in rng.integers(0, N, 2)); r = int(rng.integers(N // 60, N // 9))
        cv2.circle(img, c, r, float(rng.uniform(0.2, 1.0)), -1 if rng.random() < 0.7 else max(3, r // 4), lineType=cv2.LINE_AA)
    save(name, img + 0.05 * fractal(rng, 8) + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def graffiti(rng, name):
    """Plaster with sprayed curves, shapes and lettering."""
    img = 0.8 + 0.07 * fractal(rng, 8)
    for _ in range(int(rng.integers(10, 22))):
        pts = np.cumsum(rng.normal(0, N / 9, (int(rng.integers(3, 8)), 2)), axis=0) + rng.uniform(0, N, 2)
        cv2.polylines(img, [pts.astype(np.int32)], False, float(rng.uniform(0.1, 0.6)), int(rng.integers(6, 28)), lineType=cv2.LINE_AA)
    for _ in range(int(rng.integers(3, 8))):
        pts = (rng.uniform(0, N, 2) + rng.normal(0, N / 10, (int(rng.integers(3, 7)), 2))).astype(np.int32)
        cv2.fillPoly(img, [pts], float(rng.uniform(0.15, 0.95)), lineType=cv2.LINE_AA)
    save(name, img + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def posters(rng, name):
    """Plaster wall with posters and notices: frames, lines of text, pictures."""
    img = 0.78 + 0.06 * fractal(rng, 8)
    for _ in range(int(rng.integers(5, 11))):
        w, h = int(rng.integers(N // 8, N // 3)), int(rng.integers(N // 8, N // 3))
        x, y = int(rng.integers(0, N - w)), int(rng.integers(0, N - h))
        img[y:y + h, x:x + w] = rng.uniform(0.3, 1.0)
        cv2.rectangle(img, (x, y), (x + w, y + h), 0.1, 4)
        ink = 0.1 if img[y + h // 2, x + w // 2] > 0.6 else 0.95
        for line in range(y + 24, y + h - 12, int(rng.integers(18, 40))):
            if rng.random() < 0.75:
                cv2.line(img, (x + 14, line), (x + int(rng.uniform(0.4, 0.95) * w), line), ink, int(rng.integers(3, 9)))
        if rng.random() < 0.6:
            cv2.circle(img, (x + w // 2, y + h // 2), min(w, h) // 4, ink, -1, lineType=cv2.LINE_AA)
    save(name, img + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def collage(rng, name):
    """Overlapping shapes from 0.4 m down to 1 cm, high contrast: plenty to see even with the camera close to it."""
    img = 0.55 + 0.15 * fractal(rng, 8)
    for size, count in ((N // 10, 60), (N // 24, 400), (N // 60, 1800), (N // 160, 5000)):
        for _ in range(count):
            c = rng.uniform(0, N, 2); r = rng.uniform(0.5, 1.0) * size; tone = float(rng.uniform(0.05, 1.0))
            if rng.random() < 0.3:
                cv2.circle(img, (int(c[0]), int(c[1])), max(1, int(r / 2)), tone, -1, lineType=cv2.LINE_AA)
            else:
                ang = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(3, 6))))
                pts = c + r * np.stack([np.cos(ang), np.sin(ang)], 1)
                cv2.fillPoly(img, [pts.astype(np.int32)], tone, lineType=cv2.LINE_AA)
    save(name, img + rng.normal(0, 0.02, (N, N)).astype(np.float32))


def marks(rng, img):
    """Signs on top of any surface: numbers, letters, arrows, labels. Different on every surface."""
    for _ in range(int(rng.integers(3, 8))):
        x, y = (int(v) for v in rng.integers(N // 12, N - N // 4, 2))
        ink = 0.08 if img[y, x] > 0.55 else 0.97
        kind = rng.integers(0, 4)
        if kind == 0:
            text = "".join(rng.choice(list("ABCDEFGHKLMNPRSTXYZ0123456789")) for _ in range(int(rng.integers(1, 5))))
            cv2.putText(img, text, (x, y + N // 8), int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX])),
                        float(rng.uniform(2.0, 5.5)) * N / 1024, ink, int(rng.integers(4, 12)), lineType=cv2.LINE_AA)
        elif kind == 1:
            d = rng.normal(0, 1, 2); d = d / np.linalg.norm(d) * rng.uniform(N / 10, N / 4)
            cv2.arrowedLine(img, (x, y), (int(x + d[0]), int(y + d[1])), ink, int(rng.integers(6, 16)), cv2.LINE_AA, 0, 0.35)
        elif kind == 2:
            w, h = int(rng.integers(N // 14, N // 5)), int(rng.integers(N // 20, N // 8))
            img[y:y + h, x:x + w] = 1.0 - ink
            cv2.rectangle(img, (x, y), (x + w, y + h), ink, 5)
            cv2.line(img, (x + 8, y + h // 2), (x + w - 8, y + h // 2), ink, 5)
        else:
            cv2.drawMarker(img, (x, y), ink, int(rng.integers(0, 7)), int(rng.integers(N // 16, N // 7)), int(rng.integers(5, 12)), cv2.LINE_AA)


KINDS = {"concrete": concrete, "blockwork": blockwork, "bark": bark, "plywood": plywood, "scuffed_paint": scuffed_paint,
         "stripes": stripes, "checker": checker, "planks": planks, "corrugated": corrugated, "camo": camo,
         "panels": panels, "spots": spots, "graffiti": graffiti, "posters": posters, "collage": collage}
MARKED = True   # set per file in main(): signs are added to obstacles, not to the floor


def main():
    global N, MARKED
    here = os.path.dirname(os.path.realpath(__file__))
    folder = os.path.basename(here)
    with open(os.path.join(here, "..", folder[:-len("_textures")] + ".sdf")) as f:
        names = sorted(set(re.findall(r"<albedo_map>" + folder + r"/([^<]+)</albedo_map>", f.read())))
    force = "--force" in sys.argv
    made = 0
    for name in names:
        path = os.path.join(here, name)
        if os.path.exists(path) and not force:
            continue
        kind = next(k for k in sorted(KINDS, key=len, reverse=True) if name.startswith(k + "_"))
        N = 2048 if kind == "concrete" else 1024
        MARKED = kind != "concrete"
        KINDS[kind](np.random.default_rng(zlib.crc32(name.encode())), path)
        made += 1
    print(f"{made} of {len(names)} textures generated in {here}")


if __name__ == "__main__":
    main()
