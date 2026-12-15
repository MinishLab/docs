# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow"]
# ///
import argparse
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
FONT = HERE / "fonts" / "BricolageGrotesque.ttf"
ICONS = HERE / "icons"
SITE_ICONS = HERE.parents[1] / "public" / "images" / "logos"

SIZE = 1024
SITE_SIZE = 320
CANVAS_WIDTH = 1300  # the same for every repo, so all logos scale alike
REFERENCE_NAME = "Model2Vec"
REFERENCE_WIDTH = 1035  # every name uses the font size at which Model2Vec is this wide
MAX_TEXT_WIDTH = 1240
TRACKING = -0.02  # em
OUTLINE = 0.07  # em
CREAM = "#f2efe6"
FOREST = "#1f3d2b"
SHADOW_START = 0.82  # the ground shadow sits below this fraction of the icon's height
DARK_SHADOW = "#7f8b82"  # muted grey-green, visible on GitHub's dark background

REPOS = {
    "model2vec": "Model2Vec",
    "model2vec_rs": "Model2Vec-rs",
    "semble": "Semble",
    "semhash": "SemHash",
    "tokenlearn": "Tokenlearn",
    "vicinity": "Vicinity",
}
# Text position in 320px icon coordinates, where the illustration's visual centre is not the right spot.
ANCHORS = {
    "vicinity": {"x": 131, "y": 127},  # lens centre; the handle skews the centroid
    "semble": {"y": 205},  # below the code symbol
    "semhash": {"y": 190},  # below the green band
}


def load_font(size: int) -> ImageFont.FreeTypeFont:
    """Load Bricolage Grotesque ExtraBold at the given pixel size."""
    font = ImageFont.truetype(str(FONT), size)
    font.set_variation_by_axes([96, 800, 100])  # optical size, weight, width
    return font


def render_text(text: str, size: int) -> Image.Image:
    """Render cream text with a forest outline, cropped to its ink."""
    font = load_font(size)
    layer = Image.new("RGBA", (int(font.getlength(text) * 1.2) + size * 2, size * 3))
    draw = ImageDraw.Draw(layer)
    xs = [font.getlength(text[:i]) + i * TRACKING * size + size for i in range(len(text))]
    # All outlines first, so no letter's outline covers its neighbour's fill.
    for x, char in zip(xs, text):
        draw.text((x, size), char, font=font, fill=FOREST, stroke_width=int(size * OUTLINE), stroke_fill=FOREST)
    for x, char in zip(xs, text):
        draw.text((x, size), char, font=font, fill=CREAM)
    return layer.crop(layer.getbbox())


def render_name(text: str) -> Image.Image:
    """Render a name at the shared font size, shrunk only if it would get too wide."""
    probe = 200
    size = int(probe * REFERENCE_WIDTH / render_text(REFERENCE_NAME, probe).width)
    label = render_text(text, size)
    if label.width > MAX_TEXT_WIDTH:
        label = render_text(text, int(size * MAX_TEXT_WIDTH / label.width))
    return label


def visual_centre(alpha: Image.Image) -> tuple[float, float]:
    """Return the centroid of the opaque pixels, in the image's own coordinates."""
    small = alpha.resize((256, 256))
    pixels = small.load()
    points = [(x, y) for y in range(256) for x in range(256) if pixels[x, y] > 128]
    scale = alpha.width / 256
    return sum(p[0] for p in points) / len(points) * scale, sum(p[1] for p in points) / len(points) * scale


def shadow_pixels(icon: Image.Image) -> list[tuple[int, int]]:
    """Return the pixels of the ground shadow: thin strokes outside the solid drawing, near the bottom."""
    solid = icon.getchannel("A").point(lambda a: 255 if a > 40 else 0)
    # Opening removes strokes thinner than the filter; growing it back covers the drawing's soft edges.
    kernel = 2 * round(icon.width / 160) + 1  # 5px at 320px
    grow = ImageFilter.MaxFilter(kernel)
    body = solid.filter(ImageFilter.MinFilter(kernel)).filter(grow).filter(grow)
    width, height = icon.size
    solid_px, body_px = solid.load(), body.load()
    return [
        (x, y)
        for y in range(int(SHADOW_START * height), height)
        for x in range(width)
        if solid_px[x, y] and not body_px[x, y]
    ]


def lighten_shadow(icon: Image.Image) -> Image.Image:
    """Redraw the dark ground shadow in a muted tone, so it shows on a dark background."""
    icon = icon.copy()
    pixels = icon.load()
    tone = ImageColor.getrgb(DARK_SHADOW)
    for xy in shadow_pixels(icon):
        pixels[xy] = (*tone, pixels[xy][3])
    return icon


def load_icon(key: str, dark: bool = False) -> Image.Image:
    """Load a package illustration, with a lighter ground shadow for dark backgrounds."""
    icon = Image.open(ICONS / f"{key}.webp").convert("RGBA")
    return lighten_shadow(icon) if dark else icon


def generate_logo(key: str, text: str, dark: bool = False) -> Image.Image:
    """Centre the illustration on a fixed canvas and put the name over it."""
    icon = load_icon(key, dark)
    alpha = icon.getchannel("A")
    cx, cy = visual_centre(alpha)
    anchor = ANCHORS.get(key, {})
    cx = anchor["x"] * SIZE / 320 if "x" in anchor else cx
    cy = anchor["y"] * SIZE / 320 if "y" in anchor else cy

    half = CANVAS_WIDTH // 2
    left, _, right, _ = alpha.getbbox()
    assert cx - left < half and right - cx < half, f"{key} does not fit the canvas"
    logo = Image.new("RGBA", (CANVAS_WIDTH, SIZE))
    logo.paste(icon, (int(half - cx), 0), icon)

    name = render_name(text)
    logo.alpha_composite(name, (half - name.width // 2, int(cy) - name.height // 2))
    return logo


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the repo logos, and the site's icons, from the package illustrations.")
    parser.add_argument("--out", type=Path, default=HERE / "output")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for key in REPOS:
        for suffix, site_suffix, dark in (("light", "", False), ("dark", "_dark", True)):
            path = args.out / f"{key}_logo_{suffix}.png"
            generate_logo(key, REPOS[key], dark).save(path)
            print(f"wrote {path}")
            icon_path = SITE_ICONS / f"{key}_icon{site_suffix}.webp"
            load_icon(key, dark).resize((SITE_SIZE, SITE_SIZE), Image.LANCZOS).save(icon_path, quality=90)
            print(f"wrote {icon_path}")


if __name__ == "__main__":
    main()
