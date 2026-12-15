"""
OMR reader: reads photos/scans of the sheet made by generate_sheet.py,
detects the marked answers, grades them against a key, and writes a CSV.

    python omr.py scans/ --key answer_key.json --out results.csv --debug debug/
    python omr.py photo1.jpg photo2.jpg --key answer_key.json

Answer codes in the output:  A-D = answer,  "-" = left blank,  "*" = more than one bubble marked.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import layout as L

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MARK_THRESHOLD = 0.22      # darkness (0..1) above which a bubble counts as marked
MULTI_RATIO = 0.60         # 2nd darkest bubble >= 60% of the darkest (and marked) -> "*"
INNER_R = L.BUBBLE_R - 8   # only look inside the printed outline


class OMRError(Exception):
    pass


# ---------------------------------------------------------------- image I/O --
def imread(path):
    """cv2.imread that also works with Arabic / non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise OMRError("cannot open image")
    return img


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))


# ------------------------------------------------------ find the 4 markers --
def _marker_candidates(bw, img_area):
    # RETR_LIST (not EXTERNAL): on a dark table the background and the markers can merge into
    # one outer blob, and the markers then only show up as inner contours.
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < img_area * 0.00005 or area > img_area * 0.004:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if rw < 1 or rh < 1 or not (0.7 < rw / rh < 1.4):
            continue
        if area / (rw * rh) < 0.84:          # solid square (a filled circle is ~0.785)
            continue
        m = cv2.moments(c)
        out.append((m["m10"] / m["m00"], m["m01"] / m["m00"], area))
    return out


def _pick_corners(cands):
    best = []
    for ref in cands:                         # markers all have about the same area
        grp = [c for c in cands if 0.65 < c[2] / ref[2] < 1.55]
        if len(grp) > len(best):
            best = grp
    if len(best) < 4:
        return None
    pts = np.array([(c[0], c[1]) for c in best], dtype=np.float32)
    s, d = pts[:, 0] + pts[:, 1], pts[:, 0] - pts[:, 1]
    idx = [np.argmin(s), np.argmax(d), np.argmax(s), np.argmin(d)]   # TL, TR, BR, BL (in the image)
    if len(set(idx)) < 4:
        return None
    return pts[idx]


def find_corners(gray):
    h, w = gray.shape
    scale = min(1.0, 1600.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    area = small.shape[0] * small.shape[1]
    attempts = (
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 101, 15),
    )
    for bw in attempts:
        quad = _pick_corners(_marker_candidates(bw, area))
        if quad is not None:
            return quad / scale
    raise OMRError("could not find the 4 black corner markers (is the whole sheet in the photo?)")


# ------------------------------------------------------ straighten + clean --
def _normalize_light(gray):
    """Divide by an estimate of the paper brightness -> removes shadows / uneven light."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, k), (0, 0), 4)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def _darkness(img, rect):
    x0, y0, x1, y1 = rect
    return 1.0 - float(img[y0:y1, x0:x1].mean()) / 255.0


def align(gray, quad):
    """Warp to the canonical sheet. Tries the 4 possible rotations; keeps the one where
    the orientation bar lands at the top centre."""
    dst = np.array(L.MARKER_CENTERS, dtype=np.float32)
    best, best_score = None, -1.0
    for k in range(4):
        src = np.roll(quad, -k, axis=0).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(gray, M, (L.W, L.H), flags=cv2.INTER_LINEAR, borderValue=255)
        norm = _normalize_light(warped)
        score = _darkness(norm, L.BAR)
        if score > best_score:
            best, best_score = norm, score
    if best_score < 0.5:
        raise OMRError("orientation bar not found - is this the right answer sheet?")
    return best


# ------------------------------------------------------------ read bubbles --
_yy, _xx = np.ogrid[-INNER_R:INNER_R + 1, -INNER_R:INNER_R + 1]
_MASK = (_xx * _xx + _yy * _yy) <= INNER_R * INNER_R


def measure(norm):
    """Darkness 0..1 of every bubble -> array (questions, choices)."""
    n_c = len(L.CHOICES)
    s = np.zeros((L.NUM_QUESTIONS, n_c))
    for q in range(L.NUM_QUESTIONS):
        for j in range(n_c):
            cx, cy = L.bubble_center(q, j)
            patch = norm[cy - INNER_R:cy + INNER_R + 1, cx - INNER_R:cx + INNER_R + 1]
            s[q, j] = 1.0 - patch[_MASK].mean() / 255.0
    return np.clip(s - np.median(s), 0, 1)       # remove the sheet-wide baseline


def decide(row, thr):
    order = np.argsort(row)[::-1]
    top, second = row[order[0]], row[order[1]]
    if top < thr:
        return "-"
    if second >= thr and second >= MULTI_RATIO * top:
        return "*"
    return L.CHOICES[order[0]]


def read_sheet(bgr, thr=MARK_THRESHOLD):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    norm = align(gray, find_corners(gray))
    scores = measure(norm)
    return [decide(r, thr) for r in scores], scores, norm


# ----------------------------------------------------------------- grading --
def load_key(path):
    """JSON: {"1": "A", "2": "C", ...} or ["A", "C", ...]. "AB" = either A or B accepted."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    items = enumerate(raw, 1) if isinstance(raw, list) else ((int(k), v) for k, v in raw.items())
    key = {q: set(str(v).upper()) for q, v in items if v}
    bad = [q for q, v in key.items() if not v <= set(L.CHOICES) or not 1 <= q <= L.NUM_QUESTIONS]
    if bad:
        raise SystemExit(f"answer key has invalid entries for question(s): {bad}")
    return key


def grade(answers, key):
    correct = sum(1 for q, a in enumerate(answers, 1) if q in key and a in key[q])
    return correct, len(key)


# ------------------------------------------------------------------- debug --
def draw_debug(norm, answers, scores, key, thr, title):
    img = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
    for q in range(L.NUM_QUESTIONS):
        accepted = key.get(q + 1)
        for j, ch in enumerate(L.CHOICES):
            cx, cy = L.bubble_center(q, j)
            marked = scores[q, j] >= thr
            if marked:
                colour = (0, 160, 0) if (accepted and ch in accepted) else (0, 0, 220) if accepted else (0, 200, 220)
                cv2.circle(img, (cx, cy), L.BUBBLE_R + 6, colour, 7)
            elif accepted and ch in accepted and answers[q] not in accepted:
                cv2.circle(img, (cx, cy), L.BUBBLE_R + 6, (230, 120, 0), 5)   # the right answer that was missed
    cv2.putText(img, title, (330, 345), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 200), 6, cv2.LINE_AA)
    return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


# -------------------------------------------------------------------- main --
def gather(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        elif p.exists():
            files.append(p)
        else:
            print(f"! not found: {p}", file=sys.stderr)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or folders of images")
    ap.add_argument("--key", help="answer key JSON (optional - without it you just get the detected answers)")
    ap.add_argument("--out", default="results.csv", help="CSV output (default results.csv)")
    ap.add_argument("--debug", help="folder to save annotated images (green=correct, red=wrong, blue=missed answer)")
    ap.add_argument("--threshold", type=float, default=MARK_THRESHOLD,
                    help=f"darkness needed to count a bubble as marked (default {MARK_THRESHOLD}; lower for faint pencil)")
    args = ap.parse_args()

    key = load_key(args.key) if args.key else {}
    files = gather(args.inputs)
    if not files:
        raise SystemExit("no images found")
    if args.debug:
        Path(args.debug).mkdir(parents=True, exist_ok=True)

    header = ["file", "score", "graded", "percent"] + [f"Q{i}" for i in range(1, L.NUM_QUESTIONS + 1)] + ["note"]
    rows = []
    for f in files:
        try:
            answers, scores, norm = read_sheet(imread(f), args.threshold)
        except OMRError as e:
            print(f"{f.name}: FAILED - {e}")
            rows.append([f.name, "", "", ""] + [""] * L.NUM_QUESTIONS + [str(e)])
            continue
        correct, total = grade(answers, key)
        blanks, multis = answers.count("-"), answers.count("*")
        note = "; ".join(x for x in [f"{blanks} blank" if blanks else "", f"{multis} multiple marks" if multis else ""] if x)
        pct = f"{100 * correct / total:.1f}" if total else ""
        rows.append([f.name, correct if total else "", total or "", pct] + answers + [note])
        print(f"{f.name}: " + (f"{correct}/{total} ({pct}%)" if total else "read OK") + (f"  [{note}]" if note else ""))
        if args.debug:
            title = f"{correct}/{total}" if total else "read"
            imwrite(Path(args.debug) / f"{f.stem}_debug.jpg", draw_debug(norm, answers, scores, key, args.threshold, title))

    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:   # utf-8-sig so Excel opens it cleanly
        csv.writer(fh).writerows([header] + rows)
    print(f"\nSaved {len(rows)} result(s) to {args.out}")


if __name__ == "__main__":
    main()
