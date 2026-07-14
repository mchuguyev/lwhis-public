import tempfile
import unittest
import shutil
import subprocess
from pathlib import Path

from tools.app_icons import (
    APP_ICNS_NAME,
    APP_ICONSET_NAME,
    FLAVOR_BASE,
    FLAVOR_LIVE,
    generate_live_icon,
    generate_live_iconset,
    install_icon_for_app,
)


class AppIconTests(unittest.TestCase):
    def test_generate_live_icon_creates_opaque_document_like_png(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "live.png"

            generate_live_icon(output, size=128)
            image = Image.open(output).convert("RGBA")

            self.assertEqual(image.size, (128, 128))
            self.assertEqual(image.getchannel("A").getextrema(), (255, 255))
            self.assertEqual(image.getpixel((0, 0))[3], 255)
            self.assertGreater(len(image.getcolors(maxcolors=1000000)), 20)

    def test_generate_live_icon_uses_readable_small_size_art(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "live-small.png"

            generate_live_icon(output, size=16)
            image = Image.open(output).convert("RGBA")

            self.assertEqual(image.size, (16, 16))
            self.assertEqual(image.getchannel("A").getextrema(), (255, 255))
            self.assertGreater(len(image.getcolors(maxcolors=1000000)), 6)
            self.assertLess(len(image.getcolors(maxcolors=1000000)), 240)

    def test_generate_live_iconset_writes_all_required_icon_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            iconset = generate_live_iconset(Path(tmp) / APP_ICONSET_NAME)

            self.assertTrue((iconset / "icon_16x16.png").exists())
            self.assertTrue((iconset / "icon_512x512@2x.png").exists())

    @unittest.skipUnless(shutil.which("iconutil") or Path("/usr/bin/iconutil").exists(), "requires iconutil")
    def test_live_icns_round_trips_small_icon_without_corruption(self):
        from PIL import Image

        iconutil = shutil.which("iconutil") or "/usr/bin/iconutil"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            iconset = generate_live_iconset(tmp_path / APP_ICONSET_NAME)
            icns = tmp_path / APP_ICNS_NAME
            extracted = tmp_path / "Extracted.iconset"

            build_result = subprocess.run(
                [iconutil, "-c", "icns", str(iconset), "-o", str(icns)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if build_result.returncode != 0:
                self.skipTest("iconutil cannot convert iconsets in this environment")
            extract_result = subprocess.run(
                [iconutil, "-c", "iconset", str(icns), "-o", str(extracted)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if extract_result.returncode != 0:
                self.skipTest("iconutil cannot extract iconsets in this environment")
            image = Image.open(extracted / "icon_16x16.png").convert("RGBA")

            self.assertEqual(image.size, (16, 16))
            self.assertEqual(image.getchannel("A").getextrema(), (255, 255))
            self.assertLess(len(image.getcolors(maxcolors=1000000)), 240)

    def test_base_flavor_does_not_replace_existing_bundle_icon(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "LWhis Dictation.app"
            resources = app / "Contents" / "Resources"
            resources.mkdir(parents=True)
            icon = resources / APP_ICNS_NAME
            icon.write_bytes(b"base")

            result = install_icon_for_app(app, flavor=FLAVOR_BASE)

            self.assertFalse(result["changed"])
            self.assertEqual(icon.read_bytes(), b"base")

    def test_live_flavor_replaces_bundle_iconset_and_icns(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "LWhis Live.app"

            result = install_icon_for_app(app, flavor=FLAVOR_LIVE)

            self.assertTrue(result["changed"])
            self.assertTrue((app / "Contents" / "Resources" / APP_ICONSET_NAME).exists())
            self.assertTrue((app / "Contents" / "Resources" / APP_ICNS_NAME).exists())


if __name__ == "__main__":
    unittest.main()
