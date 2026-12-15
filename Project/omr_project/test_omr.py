"""
Self-test: fills a generated sheet with known answers, "photographs" it with
tilt / perspective / shadows / blur / noise (also upside-down and sideways),
then checks that omr.py reads every answer correctly.

    python test_omr.py
"""
import sys

import cv2
import numpy as np

import layout as L
import omr
from generate_sheet import render_sheet


def fill_sheet(blank, answers, rng):
    """answers: list of strings per question, e.g. 'B', '-' (blank), 'AC' (double mark)."""
    img = np.array(blank).copy()
    for q, a in enumerate(answers):
        for ch in ("" if a == "-" else a):
            cx, cy = L.bubble_center(q, L.CHOICES.index(ch))
            cx += int(rng.integers(-4, 5)); cy += int(rng.integers(-4, 5))
            tone = int(rng.integers(20, 130))            # dark pen ... light pencil
            axes = (int(rng.integers(25, 31)), int(rng.integers(25, 31)))
            cv2.ellipse(img, (cx, cy), axes, int(rng.integers(0, 180)), 0, 360, tone, -1, cv2.LINE_AA)
    return img


def photograph(sheet, rng, rot90=0, angle=4.0, persp=0.04, shade=(0.6, 1.05)):
    sheet = np.rot90(sheet, rot90).copy()
    h, w = sheet.shape
    s = 0.55                                              # phone photo is lower-res than the print
    bg_w, bg_h = int(w * s * 1.3), int(h * s * 1.2)
    bg = np.clip(rng.normal(95, 10, (bg_h, bg_w)), 0, 255).astype(np.uint8)
    cx, cy = bg_w / 2, bg_h / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-persp, persp, (4, 2)) * np.float32([w, h])
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = ((src - [w / 2, h / 2] + jitter) * s) @ R.T + [cx, cy]
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    cover = cv2.warpPerspective(sheet, M, (bg_w, bg_h), flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(sheet, 255), M, (bg_w, bg_h), flags=cv2.INTER_LINEAR)
    photo = np.where(mask > 127, cover, bg).astype(np.float32)
    gx = np.linspace(shade[0], shade[1], bg_w)[None, :]    # uneven lighting
    gy = np.linspace(0.95, 1.0, bg_h)[:, None]
    photo = photo * gx * gy
    photo = cv2.GaussianBlur(photo, (0, 0), 1.2) + rng.normal(0, 6, photo.shape)
    return cv2.cvtColor(np.clip(photo, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def main():
    rng = np.random.default_rng(7)
    blank = render_sheet()
    truth = [str(rng.choice(list(L.CHOICES))) for _ in range(L.NUM_QUESTIONS)]
    truth[4] = truth[19] = truth[44] = "-"                 # blanks
    truth[9], truth[33] = "AC", "BD"                       # double marks
    expected = ["*" if len(a) == 2 else a for a in truth]
    filled = fill_sheet(blank, truth, rng)

    cases = [("normal", dict()), ("tilted+perspective", dict(angle=-7, persp=0.06)),
             ("upside down", dict(rot90=2, angle=3)), ("sideways", dict(rot90=1, angle=-2)),
             ("dark shadow", dict(shade=(0.45, 1.0)))]
    failed = 0
    for name, kw in cases:
        photo = photograph(filled, rng, **kw)
        ok, buf = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 80])   # real-life JPEG compression
        photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        try:
            got, _, _ = omr.read_sheet(photo)
        except omr.OMRError as e:
            print(f"FAIL  {name}: {e}")
            failed += 1
            continue
        wrong = [(q + 1, expected[q], got[q]) for q in range(L.NUM_QUESTIONS) if got[q] != expected[q]]
        print(f"{'ok  ' if not wrong else 'FAIL'}  {name}: {L.NUM_QUESTIONS - len(wrong)}/{L.NUM_QUESTIONS} correct"
              + (f"  wrong (q, expected, got): {wrong}" if wrong else ""))
        failed += bool(wrong)
        if name == "tilted+perspective":
            cv2.imwrite("sample_photo.jpg", photo)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
