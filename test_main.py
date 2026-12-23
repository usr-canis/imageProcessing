import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import main


def scene(size=128):
    """Smooth gradient with a disc and stripes. Never pure black or white."""
    y, x = np.mgrid[:size, :size]
    image = 40 + 120 * x / size + 40 * y / size
    image[(x - size / 2) ** 2 + (y - size / 2) ** 2 < (size / 5) ** 2] = 220
    image[(y > size * 0.8) & (x // 6 % 2 == 0)] = 30
    return image.astype(np.uint8)


def slow_filter(image, window):
    """The same rule written pixel by pixel, to check the fast version against."""
    border, out = window // 2, image.copy()
    for i, j in np.argwhere((image == 0) | (image == 255)):
        near = image[max(i - border, 0):i + border + 1, max(j - border, 0):j + border + 1]
        clean = np.sort(near[(near != 0) & (near != 255)]).astype(float)
        if clean.size > 2:
            clean = clean[1:-1]
        if clean.size:
            out[i, j] = np.rint(clean.mean())
        elif (near == 255).sum() != (near == 0).sum():
            out[i, j] = 255 if (near == 255).sum() > (near == 0).sum() else 0
    return out


class FilterTests(unittest.TestCase):
    def test_matches_the_rule_pixel_by_pixel(self):
        # Up to 95% noise, so windows with 0, 1 and 2 clean neighbours all occur.
        for window in (3, 5, 7):
            for amount in (0.05, 0.5, 0.95):
                with self.subTest(window=window, amount=amount):
                    noisy = main.add_noise(scene(60), amount, seed=1)
                    fast, _ = main.modified_mean_filter(noisy, window)
                    np.testing.assert_array_equal(fast, slow_filter(noisy, window))

    def test_one_or_two_clean_neighbours(self):
        image = np.zeros((3, 3), np.uint8)
        image[0, 0] = 100
        self.assertEqual(main.modified_mean_filter(image, 3)[0][1, 1], 100)
        image[2, 2] = 200
        self.assertEqual(main.modified_mean_filter(image, 3)[0][1, 1], 150)

    def test_no_clean_neighbours_uses_the_majority(self):
        image = np.full((5, 5), 255, np.uint8)
        image[2, 2] = 0
        self.assertTrue((main.modified_mean_filter(image, 3)[0] == 255).all())

    def test_corners_are_repaired_and_clean_pixels_kept(self):
        image = np.full((9, 9), 90, np.uint8)
        image[0, 0], image[8, 8], image[0, 4] = 0, 255, 255
        filtered, mask = main.modified_mean_filter(image)
        self.assertTrue((filtered == 90).all())
        self.assertEqual(mask.sum(), 3)
        noisy = main.add_noise(scene(), 0.3, seed=2)
        filtered, mask = main.modified_mean_filter(noisy)
        np.testing.assert_array_equal(filtered[~mask], noisy[~mask])

    def test_psnr_improves(self):
        colour = cv2.merge([scene(), scene().T, 255 - scene()])
        for image in (scene(), colour):
            for amount in (0.05, 0.2, 0.5):
                with self.subTest(shape=image.shape, amount=amount):
                    noisy = main.add_noise(image, amount, seed=3)
                    filtered, _ = main.modified_mean_filter(noisy)
                    self.assertGreater(main.psnr(image, filtered), main.psnr(image, noisy) + 10)

    def test_alpha_is_kept(self):
        image = np.dstack([scene()] * 3 + [np.zeros((128, 128), np.uint8)])
        filtered, _ = main.modified_mean_filter(main.add_noise(image, 0.2, seed=4))
        self.assertTrue((filtered[:, :, 3] == 0).all())

    def test_tolerance_catches_near_black_and_white(self):
        image = np.full((9, 9), 90, np.uint8)
        image[4, 4], image[2, 2] = 6, 250
        self.assertFalse(main.modified_mean_filter(image)[1].any())
        self.assertTrue((main.modified_mean_filter(image, tolerance=10)[0] == 90).all())

    def test_bad_window(self):
        for size in (-1, 0, 1, 4):
            with self.assertRaises(ValueError):
                main.modified_mean_filter(scene(), size)


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.photo = self.folder / "phöto.png"
        self.photo.write_bytes(main.encode_image(self.photo, scene()))

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main.main([str(arg) for arg in args])
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_demo_saves_result_and_comparison(self):
        compare = self.folder / "compare.png"
        code, out, _ = self.run_main(self.photo, "--add-noise", 0.2, "--seed", 1, "-c", compare)
        self.assertEqual(code, 0)
        self.assertIn("dB filtered", out)
        result = main.load_image(self.folder / "phöto_filtered.png")
        self.assertGreater(main.psnr(scene(), result), 25)
        self.assertGreater(main.load_image(compare).shape[1], 3 * 128)

    def test_existing_files_are_safe(self):
        output = self.folder / "phöto_filtered.png"
        output.write_text("keep me")
        code, _, err = self.run_main(self.photo)
        self.assertEqual(code, 1)
        self.assertIn("--force", err)
        self.assertEqual(output.read_text(), "keep me")
        self.assertEqual(self.run_main(self.photo, "--force")[0], 0)
        before = self.photo.read_bytes()
        self.assertEqual(self.run_main(self.photo, "-o", self.photo, "--force")[0], 1)
        self.assertEqual(self.photo.read_bytes(), before)

    def test_mistakes_are_explained(self):
        text = self.folder / "notes.txt"
        text.write_text("hello")
        for args, code, message in (
                ([self.folder / "missing.png"], 1, "was not found"),
                ([text], 1, "not an image"),
                ([self.photo, "-o", self.folder / "out.xyz"], 1, ".png"),
                ([self.photo, "-o", self.folder / "nowhere" / "a.png"], 1, "does not exist"),
                ([self.photo, "-w", 4], 2, "odd number"),
                ([self.photo, "--add-noise", 5], 2, "from 0 to 1")):
            with self.subTest(message=message):
                got, _, err = self.run_main(*args)
                self.assertEqual(got, code)
                self.assertIn(message, err)


if __name__ == "__main__":
    unittest.main()
