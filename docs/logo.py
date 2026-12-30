"""The logo, in a light and a dark version, and the picture shown when a link to the repository is shared.

Run:  python docs/logo.py        (needs matplotlib, which brings fontTools, and the Inter typeface)

The mark is a tick drawn as a loss curve, with a dot at its minimum: the answer a loss asks for is the thing this
package looks at.  The name is set in Inter Display, "loss" in the regular and "audit" in the bold weight.  All
lettering is stored as outlines, so the files look the same on every machine.  Inter is licensed under the SIL Open
Font License 1.1.  The colours are those of `docs/figure.py`.

Writes `docs/logo-light.svg`, `docs/logo-dark.svg` and `docs/social-preview.svg`.  `docs/social-preview.png` is the
last of these drawn at 1280 x 640 pixels, the size GitHub asks for.
"""

import os
from functools import cache

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "curve": "#257de0", "dot": "#f47230"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "curve": "#338ced", "dot": "#e76624"},
}

# The logo, in its own units.
HEIGHT = 64.0
BASELINE = 47.0  # of the name
FONT_SIZE = 46.0
TRACKING = -0.012  # between letters, in units of the font size

# The mark, on a grid of 40 units: a curve from START down to its minimum at LOWEST and up to END.
START, LOWEST, END = (3.5, 16.0), (15.0, 30.5), (36.5, 4.5)
CONTROLS = ((6.0, 25.0), (10.0, 30.5), (23.0, 30.5), (30.5, 19.0))
STROKE, DOT = 5.6, 5.4  # width of the curve and radius of the dot, in grid units
MARK_SCALE, MARK_X, MARK_Y = 1.16, 1.4, 6.6  # size and place of the grid in the logo
GAP = 12.0  # between the mark and the name

# The picture for shared links.
CARD_WIDTH, CARD_HEIGHT = 1280.0, 640.0
CARD_LOGO_HEIGHT = 156.0
QUESTION = "What does your loss function ask for?"
DESCRIPTION = "A decision check for classification losses in PyTorch"


def num(value: float) -> str:
    """A number with at most two decimals and no trailing zeros."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


@cache
def typeface(weight: str) -> TTFont:
    """Inter Display in that weight; stops with an error where the typeface is not installed."""
    properties = font_manager.FontProperties(family="Inter Display", weight=weight)
    return TTFont(font_manager.findfont(properties, fallback_to_default=False))


def outlines(text: str, weight: str, size: float, x: float, baseline: float) -> tuple[str, float]:
    """The outlines of `text` as SVG path data, starting at `x` on the baseline, and where the text ends."""
    font = typeface(weight)
    glyphs, names = font.getGlyphSet(), font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    parts = []
    for character in text:
        glyph = glyphs[names[ord(character)]]
        pen = SVGPathPen(glyphs, ntos=num)
        glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, baseline)))
        parts.append(pen.getCommands())
        x += glyph.width * scale + TRACKING * size
    return "".join(parts), x - TRACKING * size


def logo(theme: dict[str, str], scale: float = 1.0, x: float = 0.0, y: float = 0.0) -> tuple[str, float]:
    """The mark and the name as SVG elements, with the top left corner at (x, y), and the width they take."""

    def place(point: tuple[float, float]) -> str:
        across = x + scale * (MARK_X + MARK_SCALE * point[0])
        down = y + scale * (MARK_Y + MARK_SCALE * point[1])
        return f"{num(across)} {num(down)}"

    c1, c2, c3, c4 = CONTROLS
    curve = f"M{place(START)}C{place(c1)} {place(c2)} {place(LOWEST)}C{place(c3)} {place(c4)} {place(END)}"
    dot_x, dot_y = place(LOWEST).split()
    size, baseline = scale * FONT_SIZE, y + scale * BASELINE
    name_x = x + scale * (MARK_X + MARK_SCALE * (END[0] + STROKE / 2) + GAP)
    loss, end = outlines("loss", "regular", size, name_x, baseline)
    audit, end = outlines("audit", "bold", size, end + TRACKING * size, baseline)
    elements = (
        f'<path d="{curve}" fill="none" stroke="{theme["curve"]}" stroke-width="{num(scale * MARK_SCALE * STROKE)}" '
        'stroke-linecap="round" stroke-linejoin="round"/>\n'
        f'<circle cx="{dot_x}" cy="{dot_y}" r="{num(scale * MARK_SCALE * DOT)}" fill="{theme["dot"]}"/>\n'
        f'<path d="{loss}{audit}" fill="{theme["ink"]}"/>\n'
    )
    return elements, end - x + scale * 2.0


def svg(width: float, height: float, label: str, elements: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{num(width)}" height="{num(height)}" '
        f'viewBox="0 0 {num(width)} {num(height)}" role="img" aria-label="{label}">\n'
        f"<title>{label}</title>\n{elements}</svg>\n"
    )


def logo_file(theme: dict[str, str]) -> str:
    elements, width = logo(theme)
    return svg(width, HEIGHT, "lossaudit", elements)


def centred(text: str, weight: str, size: float, baseline: float, colour: str) -> str:
    """A line of text in the middle of the picture for shared links."""
    width = outlines(text, weight, size, 0.0, 0.0)[1]
    return f'<path d="{outlines(text, weight, size, (CARD_WIDTH - width) / 2, baseline)[0]}" fill="{colour}"/>\n'


def card_file(theme: dict[str, str]) -> str:
    scale = CARD_LOGO_HEIGHT / HEIGHT
    width = logo(theme, scale)[1]
    elements = f'<rect width="{num(CARD_WIDTH)}" height="{num(CARD_HEIGHT)}" fill="{theme["surface"]}"/>\n'
    elements += logo(theme, scale, (CARD_WIDTH - width) / 2, 150.0)[0]
    elements += centred(QUESTION, "medium", 50.0, 408.0, theme["ink"])
    elements += centred(DESCRIPTION, "regular", 29.0, 466.0, theme["muted"])
    return svg(CARD_WIDTH, CARD_HEIGHT, f"lossaudit: {QUESTION}", elements)


def main() -> None:
    files = {
        "logo-light.svg": logo_file(THEMES["light"]),
        "logo-dark.svg": logo_file(THEMES["dark"]),
        "social-preview.svg": card_file(THEMES["light"]),
    }
    for name, content in files.items():
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as handle:
            handle.write(content)
        print("wrote", os.path.join("docs", name))


if __name__ == "__main__":
    main()
