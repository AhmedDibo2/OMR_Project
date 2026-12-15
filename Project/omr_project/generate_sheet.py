"""
Generate a printable A4 answer sheet (PNG + PDF) that omr.py can read.

    python generate_sheet.py                  -> answer_sheet.png / answer_sheet.pdf
    python generate_sheet.py --out my_sheet   -> my_sheet.png / my_sheet.pdf

Print at 100% scale ("Actual size"), NOT "fit to page".
"""
import argparse

from PIL import Image, ImageDraw, ImageFont

import layout as L


def _font(size, bold=False):
    names = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"] if bold
             else ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def render_sheet():
    """Return the blank answer sheet as a grayscale PIL image."""
    img = Image.new("L", (L.W, L.H), 255)
    d = ImageDraw.Draw(img)

    # Corner markers
    half = L.MARKER_SIZE // 2
    for cx, cy in L.MARKER_CENTERS:
        d.rectangle([cx - half, cy - half, cx + half, cy + half], fill=0)

    # Orientation bar (top centre only)
    d.rectangle(L.BAR, fill=0)

    # Title + fields
    d.text((L.W // 2, 255), "ANSWER SHEET", font=_font(90, True), fill=0, anchor="mm")
    f_lbl = _font(44)
    for label, x0, x1, y in [("Name:", 300, 1600, 440), ("Date:", 1700, 2180, 440),
                             ("ID:", 300, 1100, 560), ("Exam / Class:", 1200, 2180, 560)]:
        d.text((x0, y), label, font=f_lbl, fill=0, anchor="ls")
        tw = d.textlength(label, font=f_lbl)
        d.line([(x0 + tw + 15, y), (x1, y)], fill=0, width=3)
    d.text((L.W // 2, 670),
           "Fill each bubble completely with a dark pen or pencil. One answer per question.",
           font=_font(36), fill=60, anchor="mm")

    # Column headers (A B C D)
    f_hdr, f_num = _font(44, True), _font(40)
    for col in range(L.NUM_COLS):
        for j, ch in enumerate(L.CHOICES):
            x = L.COL_BUBBLE_X0[col] + j * L.BUBBLE_DX
            d.text((x, L.HEADER_Y), ch, font=f_hdr, fill=0, anchor="mm")

    # Bubbles, numbers, light separators every 5 rows
    last_dx = (len(L.CHOICES) - 1) * L.BUBBLE_DX
    for q in range(L.NUM_QUESTIONS):
        col, row = divmod(q, L.ROWS_PER_COL)
        x0, y = L.bubble_center(q, 0)
        d.text((x0 - 65, y), str(q + 1), font=f_num, fill=0, anchor="rm")
        for j in range(len(L.CHOICES)):
            cx, cy = L.bubble_center(q, j)
            d.ellipse([cx - L.BUBBLE_R, cy - L.BUBBLE_R, cx + L.BUBBLE_R, cy + L.BUBBLE_R],
                      outline=0, width=4)
        if row > 0 and row % 5 == 0:
            ys = y - L.ROW_PITCH // 2
            d.line([(x0 - 140, ys), (x0 + last_dx + 70, ys)], fill=215, width=2)

    d.text((L.W // 2, 3240), f"{L.NUM_QUESTIONS} questions  |  choices {L.CHOICES[0]}-{L.CHOICES[-1]}",
           font=_font(30), fill=140, anchor="mm")
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="answer_sheet", help="output file prefix")
    args = ap.parse_args()
    img = render_sheet()
    img.save(f"{args.out}.png", dpi=(L.DPI, L.DPI))
    img.save(f"{args.out}.pdf", resolution=float(L.DPI))
    print(f"Wrote {args.out}.png and {args.out}.pdf  (print at 100% / actual size)")


if __name__ == "__main__":
    main()
