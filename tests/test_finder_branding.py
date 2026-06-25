import unittest
from pathlib import Path

from tools.finder_branding import (
    build_finder_background_script,
    default_background_path,
    default_folder_icon_path,
    default_folder_icon_preview_path,
    default_icon_path,
    default_source_logo_path,
    default_system_folder_icon_path,
    generate_folder_icon,
)


class FinderBrandingTests(unittest.TestCase):
    def test_default_paths_use_existing_app_resources(self):
        root = Path("/repo")

        self.assertEqual(
            default_icon_path(root),
            root / "assets" / "appicon" / "AppIcon.icns",
        )
        self.assertEqual(
            default_background_path(root),
            root / "build" / "finder" / "FinderBackground.png",
        )
        self.assertEqual(
            default_source_logo_path(root),
            root / "assets" / "appicon" / "AppIcon.iconset" / "icon_512x512.png",
        )
        self.assertEqual(
            default_folder_icon_path(root),
            root / "build" / "finder" / "FinderFolderIcon.icns",
        )
        self.assertEqual(
            default_folder_icon_preview_path(root),
            root / "build" / "finder" / "FinderFolderIcon.png",
        )
        self.assertEqual(
            default_system_folder_icon_path(),
            Path("/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericFolderIcon.icns"),
        )

    def test_generate_folder_icon_uses_system_like_folder_base(self):
        from PIL import Image
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "mic.png"
            folder_base = tmp_path / "base.png"
            output = tmp_path / "folder.png"
            base = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
            for x in range(24, 232):
                for y in range(72, 216):
                    base.putpixel((x, y), (40, 180, 240, 255))
            base.save(folder_base)
            mic = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            for x in range(24, 40):
                for y in range(8, 56):
                    mic.putpixel((x, y), (255, 255, 255, 255))
            mic.save(source)

            generate_folder_icon(source, output, size=(256, 256), folder_base_path=folder_base)
            result = Image.open(output).convert("RGBA")

            self.assertEqual(result.size, (256, 256))
            self.assertEqual(result.getpixel((0, 0))[3], 0)
            self.assertEqual(result.getpixel((32, 96)), (40, 180, 240, 255))
            self.assertNotEqual(result.getpixel((128, 128)), (40, 180, 240, 255))
            changed_pixels = []
            for y in range(256):
                for x in range(256):
                    if result.getpixel((x, y)) != base.getpixel((x, y)):
                        changed_pixels.append((x, y))
            y0 = min(y for _, y in changed_pixels)
            y1 = max(y for _, y in changed_pixels) + 1
            self.assertLess((y0 + y1) / 2, 256 * 0.62)

    def test_build_script_sets_icon_view_background_picture(self):
        script = build_finder_background_script(
            Path("/Users/me/lwhis"),
            Path("/Users/me/lwhis/build/finder/FinderBackground.png"),
        )

        self.assertIn('tell application "Finder"', script)
        self.assertIn('set current view of container window of targetFolder to icon view', script)
        self.assertIn('set background picture of icon view options of container window of targetFolder', script)
        self.assertIn('/Users/me/lwhis/build/finder/FinderBackground.png', script)

    def test_build_script_refreshes_parent_folder_icon(self):
        script = build_finder_background_script(
            Path("/Users/me/lwhis"),
            Path("/Users/me/lwhis/build/finder/FinderBackground.png"),
        )

        self.assertIn("set parentFolder to container of targetFolder", script)
        self.assertIn("update parentFolder", script)


if __name__ == "__main__":
    unittest.main()
