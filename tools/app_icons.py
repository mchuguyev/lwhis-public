#!/usr/bin/env python3
"""Generate local macOS app icons for LWhis split app bundles."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import struct
from pathlib import Path


ICON_SPECS = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)

APP_ICON_NAME = "AppIcon"
APP_ICONSET_NAME = f"{APP_ICON_NAME}.iconset"
APP_ICNS_NAME = f"{APP_ICON_NAME}.icns"
FLAVOR_BASE = "base"
FLAVOR_LIVE = "live"


def _scale_point(point, scale):
    return tuple(float(value) * scale for value in point)


def _rounded_rect(draw, xy, radius, *, fill, outline=None, width=1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _line(draw, xy, *, fill, width):
    draw.line(xy, fill=fill, width=width, joint="curve")


def _live_tile_background(size):
    from PIL import Image, ImageDraw

    icon = Image.new("RGBA", (size, size), (16, 31, 37, 255))
    draw = ImageDraw.Draw(icon)
    for y in range(size):
        t = y / max(1, size - 1)
        color = (
            int(18 + 16 * t),
            int(39 + 34 * t),
            int(46 + 42 * t),
            255,
        )
        draw.line((0, y, size, y), fill=color, width=1)

    inset = max(1, int(size * 0.035))
    radius = max(2, int(size * 0.18))
    draw.rounded_rectangle(
        (inset, inset, size - inset - 1, size - inset - 1),
        radius=radius,
        outline=(74, 162, 178, 255),
        width=max(1, int(size * 0.012)),
    )
    return icon


def _live_icon_small_canvas(size):
    from PIL import Image, ImageDraw

    work_size = max(64, int(size) * 4)
    scale = work_size / 32
    icon = _live_tile_background(work_size)
    draw = ImageDraw.Draw(icon)

    _rounded_rect(
        draw,
        _scale_point((7, 4, 21, 26), scale),
        3 * scale,
        fill=(18, 31, 36, 255),
    )
    _rounded_rect(
        draw,
        _scale_point((8, 5, 20, 25), scale),
        2.5 * scale,
        fill=(220, 246, 249, 255),
        outline=(245, 255, 255, 255),
        width=max(1, int(1.2 * scale)),
    )

    for y, right in ((10, 18), (14, 17), (18, 18)):
        _line(
            draw,
            _scale_point((10, y, right, y), scale),
            fill=(31, 54, 60, 235),
            width=max(1, int(1.4 * scale)),
        )

    _line(
        draw,
        _scale_point((18, 25, 27, 16), scale),
        fill=(15, 27, 31, 255),
        width=max(2, int(5 * scale)),
    )
    _line(
        draw,
        _scale_point((18, 25, 27, 16), scale),
        fill=(183, 230, 239, 255),
        width=max(1, int(3 * scale)),
    )
    draw.polygon(
        [_scale_point((28, 15), scale), _scale_point((26, 18), scale), _scale_point((24, 16), scale)],
        fill=(238, 255, 255, 255),
    )

    if work_size != size:
        icon = icon.resize((size, size), Image.Resampling.LANCZOS)
    icon.putalpha(255)
    return icon


def _live_icon_canvas(size):
    from PIL import Image, ImageDraw, ImageFilter

    if int(size) <= 32:
        return _live_icon_small_canvas(int(size))

    # Draw at a fixed logical size, then downsample for crisp small icons.
    logical = 512
    oversample = max(1, min(4, 1024 // max(1, int(size))))
    canvas_size = logical * oversample
    scale = canvas_size / logical
    icon = _live_tile_background(canvas_size)

    sheet = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sheet)

    shadow = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    _rounded_rect(
        shadow_draw,
        _scale_point((145, 72, 375, 430), scale),
        34 * scale,
        fill=(0, 0, 0, 70),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(10 * scale))
    sheet.alpha_composite(shadow, (int(8 * scale), int(12 * scale)))

    _rounded_rect(
        draw,
        _scale_point((132, 56, 365, 420), scale),
        38 * scale,
        fill=(21, 34, 38, 245),
    )
    _rounded_rect(
        draw,
        _scale_point((154, 76, 343, 394), scale),
        28 * scale,
        fill=(217, 244, 248, 255),
        outline=(236, 252, 255, 255),
        width=max(1, int(4 * scale)),
    )

    # Soft paper gradient and shine, matching the cool glassy microphone palette.
    for y in range(int(82 * scale), int(388 * scale)):
        t = (y / scale - 82) / max(1.0, 306)
        color = (
            int(214 - 30 * t),
            int(243 - 42 * t),
            int(248 - 48 * t),
            255,
        )
        draw.line(
            (int(160 * scale), y, int(337 * scale), y),
            fill=color,
            width=1,
        )
    shine = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    shine_draw = ImageDraw.Draw(shine)
    shine_draw.ellipse(
        _scale_point((154, 55, 292, 220), scale),
        fill=(255, 255, 255, 55),
    )
    shine = shine.filter(ImageFilter.GaussianBlur(7 * scale))
    sheet.alpha_composite(shine)

    line_color = (34, 56, 62, 232)
    line_highlight = (225, 250, 255, 190)
    for index, y in enumerate((142, 184, 226, 268, 310)):
        left = 184
        right = 316 - (index % 2) * 18
        width = int(13 * scale)
        _line(
            draw,
            _scale_point((left, y, right, y), scale),
            fill=line_color,
            width=width,
        )
        _line(
            draw,
            _scale_point((left + 5, y - 5, right - 5, y - 5), scale),
            fill=line_highlight,
            width=max(1, int(3 * scale)),
        )

    # A small live waveform tab keeps the icon distinct from a generic document.
    wave_fill = (39, 122, 168, 235)
    for x, h in ((198, 34), (226, 58), (254, 82), (282, 58), (310, 34)):
        _rounded_rect(
            draw,
            _scale_point((x, 340 - h, x + 14, 340 + h), scale),
            7 * scale,
            fill=wave_fill,
        )

    # Pencil, in the same pale-blue highlight language as the old mic stand.
    pen = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    pen_draw = ImageDraw.Draw(pen)
    _line(
        pen_draw,
        _scale_point((302, 358, 405, 255), scale),
        fill=(19, 32, 36, 245),
        width=int(40 * scale),
    )
    _line(
        pen_draw,
        _scale_point((302, 358, 405, 255), scale),
        fill=(185, 229, 238, 255),
        width=int(22 * scale),
    )
    _line(
        pen_draw,
        _scale_point((309, 351, 397, 263), scale),
        fill=(236, 255, 255, 190),
        width=max(1, int(5 * scale)),
    )
    pen_draw.polygon(
        [_scale_point((415, 246), scale), _scale_point((392, 258), scale), _scale_point((403, 269), scale)],
        fill=(34, 56, 62, 245),
    )
    sheet.alpha_composite(pen)

    sheet = sheet.rotate(-8, resample=Image.Resampling.BICUBIC, center=(canvas_size / 2, canvas_size / 2))
    icon.alpha_composite(sheet)

    if canvas_size != size:
        icon = icon.resize((size, size), Image.Resampling.LANCZOS)
    icon.putalpha(255)
    return icon


def generate_live_icon(output_path: Path, *, size=1024):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    icon = _live_icon_canvas(int(size))
    icon.save(output_path, "PNG")
    return output_path


def generate_live_iconset(iconset_path: Path):
    iconset_path = Path(iconset_path)
    if iconset_path.exists():
        shutil.rmtree(iconset_path)
    iconset_path.mkdir(parents=True)
    for filename, size in ICON_SPECS:
        generate_live_icon(iconset_path / filename, size=size)
    return iconset_path


def build_icns(iconset_path: Path, icns_path: Path):
    iconset_path = Path(iconset_path)
    icns_path = Path(icns_path)
    iconutil = shutil.which("iconutil")
    if iconutil is None and Path("/usr/bin/iconutil").exists():
        iconutil = "/usr/bin/iconutil"
    if iconutil is not None:
        icns_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                [iconutil, "-c", "icns", str(iconset_path), "-o", str(icns_path)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            return icns_path
        except (OSError, subprocess.CalledProcessError):
            pass

    icon_members = (
        ("ic07", "icon_128x128.png"),
        ("ic08", "icon_256x256.png"),
        ("ic09", "icon_512x512.png"),
        ("ic10", "icon_512x512@2x.png"),
    )
    payload = b""
    for member_type, filename in icon_members:
        data = (iconset_path / filename).read_bytes()
        payload += member_type.encode("ascii") + struct.pack(">I", len(data) + 8) + data
    icns_path.parent.mkdir(parents=True, exist_ok=True)
    icns_path.write_bytes(b"icns" + struct.pack(">I", len(payload) + 8) + payload)
    return icns_path


def install_icon_for_app(app_path: Path, *, flavor: str):
    app_path = Path(app_path)
    resources = app_path / "Contents" / "Resources"
    resources.mkdir(parents=True, exist_ok=True)
    if flavor == FLAVOR_BASE:
        return {
            "flavor": flavor,
            "iconset": str(resources / APP_ICONSET_NAME),
            "icns": str(resources / APP_ICNS_NAME),
            "changed": False,
        }
    if flavor != FLAVOR_LIVE:
        raise ValueError(f"Unknown app icon flavor: {flavor}")
    iconset_path = generate_live_iconset(resources / APP_ICONSET_NAME)
    icns_path = build_icns(iconset_path, resources / APP_ICNS_NAME)
    return {
        "flavor": flavor,
        "iconset": str(iconset_path),
        "icns": str(icns_path),
        "changed": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate LWhis app bundle icons.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    install_parser = subparsers.add_parser("install", help="Install an icon into an app bundle.")
    install_parser.add_argument("--app", required=True, help="Path to .app bundle.")
    install_parser.add_argument("--flavor", default=FLAVOR_BASE, choices=(FLAVOR_BASE, FLAVOR_LIVE))

    preview_parser = subparsers.add_parser("preview-live", help="Write a live icon preview PNG.")
    preview_parser.add_argument("--out", required=True)
    preview_parser.add_argument("--size", type=int, default=512)

    args = parser.parse_args(argv)
    if args.command == "install":
        result = install_icon_for_app(Path(args.app), flavor=args.flavor)
        for key, value in result.items():
            print(f"{key}: {value}")
        return 0
    if args.command == "preview-live":
        print(generate_live_icon(Path(args.out), size=args.size))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
