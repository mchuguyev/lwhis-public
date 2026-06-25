#!/usr/bin/env python3
"""Apply LWhis/Elvis Finder branding to the project folder."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_BACKGROUND_SIZE = (1600, 1000)
SYSTEM_FOLDER_ICON = Path(
    "/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericFolderIcon.icns"
)


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[1]


def default_icon_path(root: Path) -> Path:
    return root / "assets" / "appicon" / "AppIcon.icns"


def default_source_logo_path(root: Path) -> Path:
    return root / "assets" / "appicon" / "AppIcon.iconset" / "icon_512x512.png"


def default_folder_icon_path(root: Path) -> Path:
    return root / "build" / "finder" / "FinderFolderIcon.icns"


def default_folder_icon_preview_path(root: Path) -> Path:
    return root / "build" / "finder" / "FinderFolderIcon.png"


def default_system_folder_icon_path() -> Path:
    return SYSTEM_FOLDER_ICON


def default_background_path(root: Path) -> Path:
    return root / "build" / "finder" / "FinderBackground.png"


def _applescript_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "\\\\").replace('"', '\\"')


def build_finder_background_script(folder_path: Path, background_path: Path) -> str:
    folder = _applescript_path(folder_path)
    background = _applescript_path(background_path)
    return f'''
tell application "Finder"
    set targetFolder to POSIX file "{folder}" as alias
    set parentFolder to container of targetFolder
    open targetFolder
    set targetWindow to container window of targetFolder
    set current view of container window of targetFolder to icon view
    set background picture of icon view options of container window of targetFolder to POSIX file "{background}" as alias
    update targetFolder
    update parentFolder
end tell
'''.strip()


def generate_background(source_logo: Path, output_path: Path, *, size=DEFAULT_BACKGROUND_SIZE):
    from PIL import Image, ImageDraw, ImageFilter

    width, height = size
    background = Image.new("RGBA", size, (36, 37, 34, 255))
    draw = ImageDraw.Draw(background)
    for y in range(height):
        shade = int(18 * (y / max(1, height - 1)))
        draw.line((0, y, width, y), fill=(36 + shade, 37 + shade, 34 + shade, 255))

    logo = Image.open(source_logo).convert("RGBA")
    logo_size = min(width, height) // 3
    logo.thumbnail((logo_size, logo_size), Image.Resampling.LANCZOS)
    logo_layer = Image.new("RGBA", size, (0, 0, 0, 0))
    x = (width - logo.width) // 2
    y = (height - logo.height) // 2
    logo_alpha = logo.getchannel("A").point(lambda value: int(value * 0.18))
    logo.putalpha(logo_alpha)
    logo_layer.alpha_composite(logo, (x, y))
    logo_layer = logo_layer.filter(ImageFilter.GaussianBlur(0.3))

    background.alpha_composite(logo_layer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    background.convert("RGB").save(output_path, "PNG")


def generate_folder_icon(
    source_logo: Path,
    output_path: Path,
    *,
    size=(1024, 1024),
    folder_base_path=SYSTEM_FOLDER_ICON,
):
    from PIL import Image, ImageFilter

    if output_path.suffix.lower() == ".icns":
        iconset_path = output_path.with_suffix(".iconset")
        if iconset_path.exists():
            shutil.rmtree(iconset_path)
        result = subprocess.run(
            ["iconutil", "--convert", "iconset", "--output", str(iconset_path), str(folder_base_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        for variant in iconset_path.glob("*.png"):
            base = Image.open(variant).convert("RGBA")
            composed = compose_folder_icon(base, source_logo)
            composed.save(variant, "PNG")
        result = subprocess.run(
            ["iconutil", "--convert", "icns", "--output", str(output_path), str(iconset_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        preview = output_path.with_suffix(".png")
        preview_source = iconset_path / "icon_512x512@2x.png"
        if not preview_source.exists():
            preview_source = iconset_path / "icon_512x512.png"
        Image.open(preview_source).save(preview, "PNG")
        return

    icon = Image.open(folder_base_path).convert("RGBA")
    if icon.size != size:
        icon = icon.resize(size, Image.Resampling.LANCZOS)
    compose_folder_icon(icon, source_logo).save(output_path, "PNG")


def compose_folder_icon(icon, source_logo: Path):
    from PIL import Image, ImageFilter

    icon = icon.convert("RGBA")
    width, height = icon.size
    logo = Image.open(source_logo).convert("RGBA")
    bbox = logo.getchannel("A").getbbox()
    if bbox is not None:
        logo = logo.crop(bbox)
    logo_size = int(width * 0.42)
    logo.thumbnail((logo_size, logo_size), Image.Resampling.LANCZOS)
    alpha = logo.getchannel("A")
    glyph = Image.new("RGBA", logo.size, (29, 110, 158, 0))
    glyph.putalpha(alpha.point(lambda value: int(value * 0.62)))

    glyph_shadow = Image.new("RGBA", icon.size, (0, 0, 0, 0))
    gx = (width - glyph.width) // 2
    gy = int(height * 0.37)
    shadow_glyph = Image.new("RGBA", glyph.size, (0, 0, 0, 0))
    shadow_glyph.putalpha(alpha.point(lambda value: int(value * 0.13)))
    glyph_shadow.alpha_composite(shadow_glyph, (gx + max(1, width // 170), gy + max(1, height // 150)))
    glyph_shadow = glyph_shadow.filter(ImageFilter.GaussianBlur(max(1, width // 220)))
    icon.alpha_composite(glyph_shadow)
    icon.alpha_composite(glyph, (gx, gy))
    return icon


def apply_folder_icon(folder_path: Path, icon_path: Path) -> bool:
    from AppKit import NSImage, NSWorkspace

    image = NSImage.alloc().initWithContentsOfFile_(str(icon_path.resolve()))
    if image is None:
        raise RuntimeError(f"Could not read icon: {icon_path}")
    return bool(NSWorkspace.sharedWorkspace().setIcon_forFile_options_(image, str(folder_path.resolve()), 0))


def folder_has_custom_icon_metadata(folder_path: Path) -> bool:
    icon_file = folder_path / "Icon\r"
    if icon_file.exists():
        return True
    getxattr = getattr(os, "getxattr", None)
    if getxattr is not None:
        try:
            return len(getxattr(folder_path, "com.apple.FinderInfo")) == 32
        except OSError:
            return False
    result = subprocess.run(
        ["xattr", "-p", "com.apple.FinderInfo", str(folder_path)],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def apply_finder_background(folder_path: Path, background_path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["osascript", "-e", build_finder_background_script(folder_path, background_path)],
        check=False,
        text=True,
        capture_output=True,
    )


def apply_branding(root: Path, *, dry_run=False):
    root = root.resolve()
    icon_path = default_icon_path(root)
    source_logo = default_source_logo_path(root)
    folder_icon_path = default_folder_icon_path(root)
    folder_icon_preview_path = default_folder_icon_preview_path(root)
    background_path = default_background_path(root)
    if not icon_path.exists():
        raise FileNotFoundError(icon_path)
    if not source_logo.exists():
        raise FileNotFoundError(source_logo)

    generate_background(source_logo, background_path)
    generate_folder_icon(source_logo, folder_icon_path)
    script = build_finder_background_script(root, background_path)
    if dry_run:
        return {
            "folder": str(root),
            "icon": str(folder_icon_path),
            "icon_preview": str(folder_icon_preview_path),
            "source_logo": str(source_logo),
            "app_icon": str(icon_path),
            "background": str(background_path),
            "applescript": script,
        }

    background_result = apply_finder_background(root, background_path)
    if background_result.returncode != 0:
        raise RuntimeError(background_result.stderr.strip() or background_result.stdout.strip())
    icon_applied = apply_folder_icon(root, folder_icon_path)
    if not folder_has_custom_icon_metadata(root):
        raise RuntimeError("Finder custom icon metadata was not written")
    return {
        "folder": str(root),
        "icon": str(folder_icon_path),
        "icon_preview": str(folder_icon_preview_path),
        "source_logo": str(source_logo),
        "app_icon": str(icon_path),
        "background": str(background_path),
        "icon_applied": icon_applied,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Apply LWhis Finder icon/background branding.")
    parser.add_argument("--folder", default=str(repo_root_from_script()), help="Folder to brand.")
    parser.add_argument("--dry-run", action="store_true", help="Generate assets and print AppleScript only.")
    args = parser.parse_args(argv)

    result = apply_branding(Path(args.folder), dry_run=args.dry_run)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
