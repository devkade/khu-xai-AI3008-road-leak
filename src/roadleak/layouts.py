"""The watermark layouts of the split-watermark experiment: 144 pixels in all, as a list of (row, col, side) pieces.

`configs/prereg.yaml` carries the pieces themselves (`watermark.pieces`); this module only writes them down once so a
test can check the committed list against the rule that made it. Coordinates are rows and columns of a 32x32 photo.
"""

from __future__ import annotations

import random

Pieces = tuple[tuple[int, int, int], ...]

TOTAL_PIXELS = 144
DOT_SEED = 11  # the one draw of the 144 points, fixed for every photo (random.Random(11), the figure's script)


def corners() -> Pieces:
    """Four 6x6 pieces, one in each corner of the photo."""
    return tuple((row, col, 6) for row, col in ((0, 0), (0, 26), (26, 0), (26, 26)))


def grid() -> Pieces:
    """Sixteen 3x3 pieces on a 4x4 lattice, starts 2, 10, 18, 26: one piece inside each 8x8 Grad-CAM cell."""
    return tuple((row, col, 3) for row in (2, 10, 18, 26) for col in (2, 10, 18, 26))


def nine() -> Pieces:
    """Nine 4x4 pieces at row and column starts 0, 14, 28."""
    return tuple((row, col, 4) for row in (0, 14, 28) for col in (0, 14, 28))


def dots() -> Pieces:
    """144 distinct 1x1 points drawn with random.Random(11), in the order drawn."""
    rng = random.Random(DOT_SEED)
    points: dict[tuple[int, int], None] = {}
    while len(points) < TOTAL_PIXELS:
        points[(rng.randrange(32), rng.randrange(32))] = None
    return tuple((row, col, 1) for row, col in points)


LAYOUTS = {"corners": corners, "grid": grid, "dots": dots, "nine": nine}
