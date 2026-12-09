"""Render the CRT terminal profile card from profile.json.

Usage: python build.py   (writes whoami.svg next to this file)
"""

import base64
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
FONT_PATH = HERE / "fonts" / "VT323-Regular.ttf"

WIDTH = 900
# VT323 is monospaced with a 0.4em advance; every line gets textLength from this
# so the layout holds even if a renderer falls back to another monospace font.
ADVANCE_EM = 0.4

# Tube face: left/right edges and corner are fixed, top/bottom follow the content.
SCREEN_X0, SCREEN_X1, SCREEN_Y0 = 32, 868, 26
SCREEN_CORNER, SCREEN_BULGE = 22, 10
BEZEL_BOTTOM = 48  # shell below the glass, where the badge and power LED sit

CONTENT_X = 58
COMMAND_Y = 68
CONTENT_GAP = 22  # command baseline to the top of the avatar/info block
INFO_SIZE = 20
INFO_X = 424
INFO_STEP = 24
GLYPH_ASCENT = 15  # VT323 cap height at 20px, used to box text lines
SWATCH_H = 19

# Avatar cells are 4 x 9 px. Glyphs are stretched 1.3x vertically (a transform,
# not textLength, so every renderer agrees) so outline strokes join across rows.
AVATAR_CELL_W, AVATAR_CELL_H = 4.0, 9.0
AVATAR_STRETCH = 1.3
AVATAR_FONT = AVATAR_CELL_W / ADVANCE_EM
AVATAR_CROP_BOTTOM = 0.9  # drop the flat lower belly

# Sparse-to-dense ramp. Body fill stays in the dim, sparse end so the dark glass
# shows through; outlines and features take the dense, bright end; "@" marks
# teeth and eye whites and burns in the brightest phosphor colour.
GLYPH_TONE = {".": ".3", ":": ".36", "-": ".44", "=": ".52", "+": ".72",
              "*": ".85", "#": "", "%": "", "@": "hi"}

TIMING = dict(type_start=0.5, type_step=0.09, avatar_delay=0.35, avatar_step=0.045,
              info_delay=0.25, info_step=0.14, prompt_delay=0.45, blink=1.1)


def text_width(chars: int, size: float) -> float:
    return chars * size * ADVANCE_EM


def fmt(n: float) -> str:
    return f"{n:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- avatar

def blur(a: np.ndarray, radius: float) -> np.ndarray:
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8"))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=float) / 255


def erode(mask: np.ndarray, size: int) -> np.ndarray:
    """Shrink a mask; the picture border counts as outside, so shapes the frame
    cuts off (the raised hands) still get a closing edge."""
    pad = size // 2 + 1
    img = Image.new("L", (mask.shape[1] + 2 * pad, mask.shape[0] + 2 * pad), 0)
    img.paste(Image.fromarray((mask * 255).astype("uint8")), (pad, pad))
    img = img.filter(ImageFilter.MinFilter(size))
    return np.asarray(img)[pad:-pad, pad:-pad] > 127


def hippo_mask(rgb: Image.Image) -> np.ndarray:
    """The yellow character, with eyes and mouth filled in, against the pastel room."""
    hsv = np.asarray(rgb.convert("HSV"), dtype=float) / 255
    hue, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    body = (hue > 15) & (hue < 60) & (sat > 0.38) & (val > 0.55)
    img = Image.fromarray((body * 255).astype("uint8"))
    img = img.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    # Flood the background from a padded border; whatever stays unreached is a hole.
    padded = Image.new("L", (img.width + 2, img.height + 2), 0)
    padded.paste(img, (1, 1))
    ImageDraw.floodfill(padded, (0, 0), 128)
    outside = np.asarray(padded)[1:-1, 1:-1] == 128
    return ~outside


def avatar_rows(path: Path, columns: int) -> list[str]:
    """Line-art ASCII: bright strokes on the silhouette and on every feature edge,
    a sparse dim fill for the body, hollow dark mouth and pupils."""
    rgb = Image.open(path).convert("RGB")
    rgb = rgb.crop((0, 0, rgb.width, round(rgb.height * AVATAR_CROP_BOTTOM)))
    mask = hippo_mask(rgb)
    hsv = np.asarray(rgb.convert("HSV"), dtype=float) / 255
    lum = np.asarray(rgb.convert("L"), dtype=float) / 255

    smooth = blur(lum, 1.5)
    gy, gx = np.gradient(smooth)
    edge = np.hypot(gx, gy) * erode(mask, 5)
    edge = np.clip(edge / np.percentile(edge[mask], 97), 0, 1)
    sat = hsv[..., 1]
    rim = mask & ~erode(mask, 13)
    pupil = mask & (lum < 0.4) & (sat < 0.4)    # the mouth is dark too, but red
    gleam = mask & (lum > 0.8) & (sat < 0.3)    # teeth, rims of the eyes
    hollow = mask & (lum < 0.4) & ~pupil        # open mouth

    rows = round(columns * AVATAR_CELL_W / AVATAR_CELL_H * rgb.height / rgb.width)

    def to_grid(a: np.ndarray) -> np.ndarray:
        img = Image.fromarray((np.asarray(a, dtype=float) * 255).astype("uint8"))
        return np.asarray(img.resize((columns, rows), Image.BOX), dtype=float) / 255

    cover, rim_g, edge_g = to_grid(mask), to_grid(rim), to_grid(edge)
    gleam_g, hollow_g, lum_g = to_grid(gleam), to_grid(hollow), to_grid(lum)
    pupil_g = to_grid(pupil)
    # Body fill tone: the darker orange muzzle sits one step below the yellow head.
    body_lum = lum_g[cover > 0.5]
    lo, hi = np.percentile(body_lum, [30, 90])

    def glyph(r: int, c: int) -> str:
        if cover[r, c] < 0.45:
            return " "
        # Pupils light up solid: two bright dots still read as eyes at phone size,
        # where a dark pupil inside a one-cell ring vanishes.
        if pupil_g[r, c] > 0.35 or gleam_g[r, c] > 0.3:
            return "@"
        stroke = max(rim_g[r, c] * 1.6, edge_g[r, c])
        if stroke > 0.55:
            return "#"
        if stroke > 0.32:
            return "*"
        if hollow_g[r, c] > 0.5:
            return "."
        tone = (lum_g[r, c] - lo) / (hi - lo)
        return ":" if tone < 0.35 else "-" if tone < 0.75 else "="

    lines = ["".join(glyph(r, c) for c in range(columns)).rstrip() for r in range(rows)]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def avatar_line_svg(line: str, y: float, begin: float) -> str:
    stripped = line.lstrip()
    if not stripped:
        return ""
    x = (len(line) - len(stripped)) * AVATAR_CELL_W
    runs: list[tuple[str, str]] = []
    for ch in stripped:
        tone = GLYPH_TONE.get(ch, "")
        if runs and runs[-1][0] == tone:
            runs[-1] = (tone, runs[-1][1] + ch)
        else:
            runs.append((tone, ch))

    def span(tone: str, chars: str) -> str:
        if not tone:
            return escape(chars)
        attr = 'class="hi"' if tone == "hi" else f'opacity="{tone}"'
        return f"<tspan {attr}>{escape(chars)}</tspan>"

    return (f'<text class="av r" x="{fmt(x)}" y="{fmt(y)}" opacity="0" '
            f'textLength="{fmt(len(stripped) * AVATAR_CELL_W)}" lengthAdjust="spacingAndGlyphs">'
            f'{"".join(span(t, c) for t, c in runs)}{reveal(begin)}</text>')


# ---------------------------------------------------------------- geometry

def screen_path(x0: float, y0: float, x1: float, y1: float, inset: float) -> str:
    """Rounded tube face whose four edges bow outward like curved glass."""
    x0, y0, x1, y1 = x0 - inset, y0 - inset, x1 + inset, y1 + inset
    r, b = SCREEN_CORNER + inset * 0.5, SCREEN_BULGE
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pts = [
        f"M{fmt(x0 + r)},{fmt(y0)}",
        f"Q{fmt(cx)},{fmt(y0 - b)} {fmt(x1 - r)},{fmt(y0)}",
        f"Q{fmt(x1)},{fmt(y0)} {fmt(x1)},{fmt(y0 + r)}",
        f"Q{fmt(x1 + b)},{fmt(cy)} {fmt(x1)},{fmt(y1 - r)}",
        f"Q{fmt(x1)},{fmt(y1)} {fmt(x1 - r)},{fmt(y1)}",
        f"Q{fmt(cx)},{fmt(y1 + b)} {fmt(x0 + r)},{fmt(y1)}",
        f"Q{fmt(x0)},{fmt(y1)} {fmt(x0)},{fmt(y1 - r)}",
        f"Q{fmt(x0 - b)},{fmt(cy)} {fmt(x0)},{fmt(y0 + r)}",
        f"Q{fmt(x0)},{fmt(y0)} {fmt(x0 + r)},{fmt(y0)}Z",
    ]
    return " ".join(pts)


def barrel_map_png(aspect: float) -> str:
    """Displacement map: R/G hold the sample offset that pushes the picture outward
    with the square of the distance from the centre (a bulging tube)."""
    w = 180
    h = max(2, round(w / aspect))
    nx, ny = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    r2 = nx ** 2 + ny ** 2
    red = 0.5 - nx * r2 / 4
    green = 0.5 - ny * r2 / 4
    rgb = np.stack([red, green, np.full_like(red, 0.5)], axis=-1)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype("uint8"), "RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- font

def font_face(chars: set[str]) -> str:
    font = TTFont(FONT_PATH)
    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features = []
    options.hinting = False
    options.desubroutinize = True
    sub = subset.Subsetter(options)
    sub.populate(text="".join(sorted(chars)))
    sub.subset(font)
    buf = io.BytesIO()
    font.flavor = "woff2"
    font.save(buf)
    data = base64.b64encode(buf.getvalue()).decode()
    return f'@font-face{{font-family:"VT323";src:url(data:font/woff2;base64,{data}) format("woff2");}}'


# ---------------------------------------------------------------- animation

def reveal(begin: float) -> str:
    return f'<set attributeName="opacity" to="1" begin="{begin:.2f}s" fill="freeze"/>'


def info_line_svg(item: dict, key_width: int, y: float, begin: float) -> tuple[str, str]:
    if "key" in item:
        key = f"{item['key']}:".ljust(key_width)
        plain = key + item["value"]
        body = f'<tspan class="k">{escape(key)}</tspan>{escape(item["value"])}'
    else:
        plain = item["text"]
        role = {"accent": "k", "dim": "dim"}.get(item.get("role"))
        body = f'<tspan class="{role}">{escape(plain)}</tspan>' if role else escape(plain)
    if not plain:
        return "", plain
    return (f'<text class="i r" x="{INFO_X}" y="{fmt(y)}" opacity="0" '
            f'textLength="{fmt(text_width(len(plain), INFO_SIZE))}" lengthAdjust="spacingAndGlyphs">'
            f'{body}{reveal(begin)}</text>'), plain


def build(profile: dict) -> str:
    T = TIMING
    p = profile["theme"]
    cell = text_width(1, INFO_SIZE)
    used_chars: set[str] = set()

    # Vertical layout: avatar and info column share one block, centred on each
    # other; the prompt follows one blank line below it; the tube ends just after.
    lines = avatar_rows(HERE / profile["avatar"]["source"], profile["avatar"]["columns"])
    info = profile["info"]
    swatch_row0 = len(info) + 1
    info_rows = swatch_row0 + len(profile["ansi"])
    info_h = (info_rows - 1) * INFO_STEP + (SWATCH_H - GLYPH_ASCENT) + GLYPH_ASCENT
    avatar_h = len(lines) * AVATAR_CELL_H
    avatar_w = max(len(line) for line in lines) * AVATAR_CELL_W
    block_top = COMMAND_Y + CONTENT_GAP
    block_h = max(info_h, avatar_h)
    info_top = block_top + (block_h - info_h) / 2 + GLYPH_ASCENT  # first baseline
    avatar_top = block_top + (block_h - avatar_h) / 2
    avatar_left = CONTENT_X + (INFO_X - 30 - CONTENT_X - avatar_w) / 2
    prompt_y = block_top + block_h + INFO_STEP + GLYPH_ASCENT
    screen_y1 = prompt_y + (COMMAND_Y - GLYPH_ASCENT - SCREEN_Y0)
    height = round(screen_y1 + BEZEL_BOTTOM)
    x0, y0, x1, y1 = SCREEN_X0, SCREEN_Y0, SCREEN_X1, screen_y1

    # 1. command typed one character at a time, a block cursor riding ahead of it
    command = profile["command"]
    used_chars |= set(command)
    typed = []
    cursor_steps = []
    for i, ch in enumerate(command):
        t = T["type_start"] + i * T["type_step"]
        cls = "cmd r" if i >= 2 else "r"
        typed.append(f'<tspan class="{cls}" opacity="0">{escape(ch)}{reveal(t)}</tspan>')
        cursor_steps.append(f'<set attributeName="x" to="{fmt(CONTENT_X + (i + 1) * cell)}" '
                            f'begin="{t:.2f}s" fill="freeze"/>')
    type_end = T["type_start"] + len(command) * T["type_step"]
    command_svg = (f'<text class="i" x="{CONTENT_X}" y="{COMMAND_Y}" '
                   f'textLength="{fmt(text_width(len(command), INFO_SIZE))}" lengthAdjust="spacingAndGlyphs">'
                   f'{"".join(typed)}</text>')
    typing_cursor = (f'<rect class="tc" x="{CONTENT_X}" y="{COMMAND_Y - GLYPH_ASCENT}" width="{fmt(cell)}" height="17">'
                     f'{"".join(cursor_steps)}'
                     f'<set attributeName="opacity" to="0" begin="{type_end + T["avatar_delay"]:.2f}s" fill="freeze"/>'
                     f'</rect>')

    # 2. avatar lights up row by row
    avatar_start = type_end + T["avatar_delay"]
    avatar_svg = [f'<g transform="translate({fmt(avatar_left)} {fmt(avatar_top)}) scale(1 {AVATAR_STRETCH})">']
    for i, line in enumerate(lines):
        used_chars |= set(line)
        y = (i + 0.8) * AVATAR_CELL_H / AVATAR_STRETCH
        avatar_svg.append(avatar_line_svg(line, y, avatar_start + i * T["avatar_step"]))
    avatar_svg.append("</g>")
    avatar_end = avatar_start + len(lines) * T["avatar_step"]

    # 3. info column, then the two rows of ANSI swatches
    key_width = max(len(item["key"]) for item in info if "key" in item) + 2
    info_start = avatar_start + T["info_delay"]
    info_svg = []
    for i, item in enumerate(info):
        svg, plain = info_line_svg(item, key_width, info_top + i * INFO_STEP, info_start + i * T["info_step"])
        used_chars |= set(plain)
        info_svg.append(svg)
    swatch_w = cell * 3
    for r, row in enumerate(profile["ansi"]):
        idx = swatch_row0 + r
        y = info_top + idx * INFO_STEP - GLYPH_ASCENT
        begin = info_start + idx * T["info_step"]
        rects = "".join(f'<rect x="{fmt(INFO_X + c * swatch_w)}" y="{fmt(y)}" width="{fmt(swatch_w)}" '
                        f'height="{SWATCH_H}" fill="{color}"/>' for c, color in enumerate(row))
        info_svg.append(f'<g class="r" opacity="0">{rects}{reveal(begin)}</g>')
    info_end = info_start + info_rows * T["info_step"]

    # 4. prompt with a blinking block cursor, forever
    prompt = profile["prompt"]
    used_chars |= set(prompt)
    prompt_at = max(avatar_end, info_end) + T["prompt_delay"]
    user, _, rest = prompt.partition(":")
    prompt_svg = (f'<g class="r" opacity="0">'
                  f'<text class="i" x="{CONTENT_X}" y="{fmt(prompt_y)}" '
                  f'textLength="{fmt(text_width(len(prompt), INFO_SIZE))}" lengthAdjust="spacingAndGlyphs">'
                  f'<tspan class="k">{escape(user)}</tspan>{escape(":" + rest)}</text>'
                  f'<rect class="cur" x="{fmt(CONTENT_X + text_width(len(prompt), INFO_SIZE))}" '
                  f'y="{fmt(prompt_y - GLYPH_ASCENT)}" width="{fmt(cell)}" height="17">'
                  f'<animate attributeName="opacity" values="1;1;0;0" keyTimes="0;.5;.5;1" '
                  f'dur="{T["blink"]}s" repeatCount="indefinite"/></rect>'
                  f'{reveal(prompt_at)}</g>')

    bezel = profile["bezel"]
    used_chars |= set(bezel["badge"] + bezel["power"])
    face = screen_path(x0, y0, x1, y1, 0)
    led_x, led_y = x1 - 2, y1 + 28

    style = f"""{font_face(used_chars)}
text{{font-family:"VT323",ui-monospace,Menlo,Consolas,monospace;white-space:pre;fill:{p['phosphor']}}}
rect.tc,rect.cur{{fill:{p['phosphor']}}}
.i{{font-size:{INFO_SIZE}px}} .av{{font-size:{fmt(AVATAR_FONT)}px}} .k{{fill:{p['accent']}}} .cmd,.hi{{fill:{p['command']}}} .dim{{opacity:.5}}
.silk{{font-size:14px;fill:#7a7262;letter-spacing:2px}}
@media (prefers-reduced-motion:reduce){{.r{{opacity:1!important}} .tc{{opacity:0!important}} .cur{{opacity:1!important}}}}"""

    glass_x, glass_y = x0 - 6, y0 - 6
    glass_w, glass_h = x1 - x0 + 12, y1 - y0 + 12
    map_png = barrel_map_png(glass_w / glass_h)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(profile['title'])}">
<title>{escape(profile['title'])}</title>
<defs>
<style>
{style}
</style>
<linearGradient id="shell" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ddd5c3"/><stop offset=".55" stop-color="#cdc4b0"/><stop offset="1" stop-color="#b3a995"/></linearGradient>
<radialGradient id="tube" cx="50%" cy="46%" r="74%"><stop offset="0" stop-color="{p['screen_center']}"/><stop offset="1" stop-color="{p['screen_edge']}"/></radialGradient>
<radialGradient id="vignette" cx="50%" cy="50%" r="71%"><stop offset=".5" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".58"/></radialGradient>
<radialGradient id="sheen" cx="20%" cy="10%" r="58%"><stop offset="0" stop-color="#fff" stop-opacity=".12"/><stop offset=".65" stop-color="#fff" stop-opacity="0"/></radialGradient>
<linearGradient id="lip" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#000" stop-opacity=".55"/><stop offset="1" stop-color="#000" stop-opacity="0"/></linearGradient>
<radialGradient id="ledglow"><stop offset="0" stop-color="{p['led']}" stop-opacity=".55"/><stop offset="1" stop-color="{p['led']}" stop-opacity="0"/></radialGradient>
<pattern id="scanlines" width="4" height="3" patternUnits="userSpaceOnUse"><rect width="4" height="1.1" fill="#000" opacity=".34"/></pattern>
<clipPath id="glass"><path d="{face}"/></clipPath>
<filter id="phosphor" x="-4%" y="-4%" width="108%" height="108%">
<feGaussianBlur in="SourceGraphic" stdDeviation="3.2" result="wide"/>
<feComponentTransfer in="wide" result="haze"><feFuncA type="linear" slope=".55"/></feComponentTransfer>
<feGaussianBlur in="SourceGraphic" stdDeviation=".9" result="near"/>
<feMerge><feMergeNode in="haze"/><feMergeNode in="near"/><feMergeNode in="SourceGraphic"/></feMerge>
</filter>
<filter id="barrel" x="0" y="0" width="{WIDTH}" height="{height}" filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
<feImage href="data:image/png;base64,{map_png}" xlink:href="data:image/png;base64,{map_png}" x="{glass_x}" y="{fmt(glass_y)}" width="{glass_w}" height="{fmt(glass_h)}" preserveAspectRatio="none" result="map"/>
<feDisplacementMap in="SourceGraphic" in2="map" scale="26" xChannelSelector="R" yChannelSelector="G"/>
</filter>
</defs>
<rect width="{WIDTH}" height="{height}" rx="24" fill="url(#shell)"/>
<rect x=".5" y=".5" width="{WIDTH - 1}" height="{height - 1}" rx="23.5" fill="none" stroke="#8b8372"/>
<rect x="2" y="2" width="{WIDTH - 4}" height="{height - 4}" rx="22" fill="none" stroke="#f4efe4" stroke-opacity=".75"/>
<path d="{screen_path(x0, y0, x1, y1, 7)}" fill="#a89f8c"/>
<path d="{screen_path(x0, y0, x1, y1, 4)}" fill="#71695a"/>
<path d="{screen_path(x0, y0, x1, y1, 2)}" fill="#3a352d"/>
<text class="silk" x="{x0 + 20}" y="{fmt(y1 + 33)}">{escape(bezel['badge'])}</text>
<text class="silk" x="{x1 - 22}" y="{fmt(y1 + 32)}" text-anchor="end" font-size="11">{escape(bezel['power'])}</text>
<circle cx="{led_x}" cy="{fmt(led_y)}" r="7" fill="#5c5649"/>
<circle cx="{led_x}" cy="{fmt(led_y)}" r="13" fill="url(#ledglow)"/>
<circle cx="{led_x}" cy="{fmt(led_y)}" r="4" fill="{p['led']}"/>
<circle cx="{fmt(led_x - 1.4)}" cy="{fmt(led_y - 1.4)}" r="1.3" fill="#fff" opacity=".7"/>
<path d="{face}" fill="url(#tube)"/>
<g clip-path="url(#glass)">
<g filter="url(#phosphor)">
{command_svg}
{typing_cursor}
{chr(10).join(s for s in avatar_svg if s)}
{chr(10).join(s for s in info_svg if s)}
{prompt_svg}
</g>
<rect x="{glass_x}" y="{fmt(glass_y)}" width="{glass_w}" height="{fmt(glass_h)}" fill="url(#scanlines)" filter="url(#barrel)"/>
<path d="{face}" fill="url(#vignette)"/>
<path d="{face}" fill="url(#sheen)"/>
<rect x="{x0}" y="{y0 - 10}" width="{x1 - x0}" height="34" fill="url(#lip)"/>
</g>
</svg>
"""


def main() -> None:
    profile = json.loads((HERE / "profile.json").read_text())
    out = HERE / "whoami.svg"
    out.write_text(build(profile))
    print(f"{out.name}: {out.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
