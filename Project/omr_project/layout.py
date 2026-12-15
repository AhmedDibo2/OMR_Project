"""
Shared geometry for the answer sheet (A4 portrait @ 300 DPI).

Both generate_sheet.py (printing) and omr.py (reading) import this file,
so the printed sheet and the reader can never drift apart.
If you change the number of questions / choices, change them HERE only.
"""

# ---- Page ------------------------------------------------------------------
DPI = 300
W, H = 2480, 3508                      # A4 at 300 DPI, in pixels

# ---- Exam size -------------------------------------------------------------
NUM_QUESTIONS = 50
CHOICES = "ABCD"                       # 4 choices per question
NUM_COLS = 2
ROWS_PER_COL = 25                      # NUM_COLS * ROWS_PER_COL must be >= NUM_QUESTIONS

# ---- Corner markers (solid black squares used to straighten the photo) ------
MARKER_SIZE = 100
# Centres in order: top-left, top-right, bottom-right, bottom-left
MARKER_CENTERS = [(150, 150), (2330, 150), (2330, 3358), (150, 3358)]

# ---- Orientation bar (tells the reader which way is "up") -------------------
# Printed between the two top markers; nothing is printed at the bottom centre.
BAR = (1090, 130, 1390, 160)           # x0, y0, x1, y1

# ---- Bubbles ---------------------------------------------------------------
BUBBLE_R = 32                          # printed outer radius
BUBBLE_DX = 150                        # distance between choices A -> B -> C -> D
ROW_PITCH = 96                         # distance between question rows
GRID_TOP = 820                         # y of the first row's centre
COL_BUBBLE_X0 = [550, 1610]            # x of choice "A" for each column
HEADER_Y = GRID_TOP - 70               # y of the A/B/C/D letters above each column


def bubble_center(q, j):
    """Centre (x, y) in sheet pixels of choice j for question q (both 0-based)."""
    col, row = divmod(q, ROWS_PER_COL)
    return COL_BUBBLE_X0[col] + j * BUBBLE_DX, GRID_TOP + row * ROW_PITCH
