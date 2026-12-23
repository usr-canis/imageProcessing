"""Remove salt-and-pepper noise from an image, leaving clean pixels untouched."""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def modified_mean_filter(image, window_size=5, tolerance=0):
    """Repair pure black and pure white pixels using their clean neighbours.

    Each suspect pixel becomes the trimmed mean of the clean pixels in the window
    around it: drop the lowest and highest, average the rest. With one or two clean
    neighbours there is nothing to trim, so the plain mean is used. With none, the
    pixel takes whichever of black or white is more common in the window.

    Works on 8-bit greyscale, colour, or colour + alpha arrays. Colour channels are
    filtered separately and alpha is copied. `tolerance` widens what counts as
    suspect: values <= tolerance or >= 255 - tolerance.

    Returns (filtered_image, noise_mask); the mask has the shape of the image.
    """
    check_window(window_size)
    if not 0 <= tolerance <= 100:
        raise ValueError("tolerance must be between 0 and 100")
    if image.dtype != np.uint8:
        raise ValueError("only 8-bit images are supported")

    filtered = image.copy()
    mask = np.zeros(image.shape, dtype=bool)
    if image.ndim == 2:
        filtered, mask = _filter_channel(image, window_size, tolerance)
    else:
        for c in range(min(image.shape[2], 3)):
            filtered[:, :, c], mask[:, :, c] = _filter_channel(
                image[:, :, c], window_size, tolerance)
    return filtered, mask


def _filter_channel(channel, window_size, tolerance):
    pepper = channel <= tolerance
    salt = channel >= 255 - tolerance
    noise = pepper | salt
    if not noise.any():
        return channel.copy(), noise

    def window_sum(values):
        # Outside the image counts as zero, so borders just have fewer neighbours.
        return cv2.boxFilter(values.astype(np.float64), -1, (window_size, window_size),
                             normalize=False, borderType=cv2.BORDER_CONSTANT)[noise]

    kernel = np.ones((window_size, window_size), np.uint8)
    # Noisy pixels are set to a value that can never win the min or the max.
    lowest = cv2.erode(np.where(noise, 255, channel).astype(np.uint8), kernel)[noise]
    highest = cv2.dilate(np.where(noise, 0, channel).astype(np.uint8), kernel)[noise]
    total = window_sum(np.where(noise, 0, channel))
    count = window_sum(~noise)

    # Sorting and slicing [1:-1] is the same as subtracting one min and one max.
    trim = count > 2
    total = np.where(trim, total - lowest - highest, total)
    count = np.where(trim, count - 2, count)

    balance = window_sum(salt.astype(np.int8) - pepper.astype(np.int8))
    old = channel[noise]
    majority = np.where(balance > 0, 255, np.where(balance < 0, 0, old))

    filtered = channel.copy()
    filtered[noise] = np.where(count > 0, np.rint(total / np.maximum(count, 1)), majority)
    return filtered, noise


def check_window(size):
    if size < 3 or size % 2 == 0:
        raise ValueError("window size must be an odd number, 3 or more")


def add_noise(image, amount, seed=None):
    """Turn a fraction `amount` of the pixels pure black or pure white, half each."""
    chance = np.random.default_rng(seed).random(image.shape[:2])
    noisy = image.copy()
    colours = noisy if noisy.ndim == 2 else noisy[:, :, :3]
    colours[chance < amount / 2] = 0
    colours[(chance >= amount / 2) & (chance < amount)] = 255
    return noisy


def psnr(reference, image):
    """Peak signal-to-noise ratio in dB. Higher is closer to the reference."""
    error = np.mean((reference.astype(np.float64) - image) ** 2)
    return float("inf") if error == 0 else 10 * np.log10(255 ** 2 / error)


def comparison(panels):
    """Put (label, image) panels side by side under their labels."""
    # Enlarge small images by a whole factor so single pixels and labels stay readable.
    scale = max(1, -(-240 // panels[0][1].shape[1]))
    gap = 12
    strips = []
    for label, image in panels:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image = image[:, :, :3].repeat(scale, axis=0).repeat(scale, axis=1)
        size = image.shape[1] / 400
        header = np.full((int(44 * size), image.shape[1], 3), 255, np.uint8)
        cv2.putText(header, label, (0, int(30 * size)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * size, (30, 30, 30), max(1, round(1.6 * size)), cv2.LINE_AA)
        strips.append(np.vstack([header, image]))
        strips.append(np.full((strips[-1].shape[0], gap, 3), 255, np.uint8))
    return cv2.copyMakeBorder(np.hstack(strips[:-1]), gap, gap, gap, gap,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def load_image(path):
    # Reading the bytes ourselves gives real OS errors and works with non-English paths.
    data = np.frombuffer(path.read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise ValueError(f"{path} is not an image OpenCV can read. Try a PNG, JPEG, BMP or TIFF.")
    if image.dtype != np.uint8:
        raise ValueError(f"{path} is not an 8-bit image. Convert it to 8-bit first.")
    if image.ndim == 3 and image.shape[2] == 4:
        return image
    # This mode keeps greyscale or colour, and applies the camera's rotation tag.
    return cv2.imdecode(data, cv2.IMREAD_ANYCOLOR)


def encode_image(path, image):
    try:
        ok, data = cv2.imencode(path.suffix, image)
    except cv2.error:
        ok = False
    if not ok:
        raise ValueError(f"Cannot save as '{path.name}'. Use a name ending in .png, .jpg, .bmp or .tif.")
    return data.tobytes()


def show(image):
    if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No display here, so --show was skipped. Use --compare to save the picture.",
              file=sys.stderr)
        return
    try:
        title = "Before and after (press any key to close)"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(title, image)
        # Poll, so closing the window with the mouse also ends the program.
        while cv2.waitKey(100) < 0 and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            pass
        cv2.destroyAllWindows()
    except cv2.error:
        print("Could not open a window, so --show was skipped. Use --compare to save the picture.",
              file=sys.stderr)


def parse_args(argv):
    def window(text):
        try:
            check_window(int(text))
        except ValueError:
            raise argparse.ArgumentTypeError("use an odd number, 3 or more (3, 5, 7...)") from None
        return int(text)

    def between(low, high, kind):
        def parse(text):
            try:
                value = kind(text)
            except ValueError:
                value = None
            if value is None or not low <= value <= high:
                raise argparse.ArgumentTypeError(f"use a number from {low} to {high}")
            return value
        return parse

    parser = argparse.ArgumentParser(
        description="Remove salt-and-pepper noise (stray black and white dots) from an image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python main.py noisy.png                       saves noisy_filtered.png
  python main.py noisy.png -o clean.png -w 7     bigger window, for heavy noise
  python main.py photo.jpg --tolerance 10        JPEG noise is rarely pure black or white
  python main.py photo.png --add-noise 0.2 --compare demo.png
                                                 demo: add 20% noise, remove it, compare""")
    parser.add_argument("input", type=Path, nargs="?", help="image to filter")
    parser.add_argument("-o", "--output", type=Path, metavar="FILE",
                        help="where to save the result (default: INPUT_filtered.png)")
    parser.add_argument("-w", "--window", type=window, default=5, metavar="N",
                        help="window size in pixels, odd (default: 5)")
    parser.add_argument("-t", "--tolerance", type=between(0, 100, int), default=0, metavar="N",
                        help="treat values within N of black or white as noise (default: 0)")
    parser.add_argument("-c", "--compare", type=Path, metavar="FILE",
                        help="also save a labelled before-and-after picture")
    parser.add_argument("--show", action="store_true", help="show before and after in a window")
    parser.add_argument("--add-noise", type=between(0, 1, float), metavar="AMOUNT",
                        help="demo: first add noise to this share of pixels, 0 to 1")
    parser.add_argument("--seed", type=between(0, 2 ** 32, int), metavar="N",
                        help="make --add-noise repeatable")
    parser.add_argument("-f", "--force", action="store_true", help="replace existing output files")
    args = parser.parse_args(argv)

    if args.input is None:
        if not sys.stdin.isatty():
            parser.error("give the path of an image to filter")
        answer = input("Enter the image path to filter: ").strip().strip("\"'")
        if not answer:
            parser.error("no image path given")
        args.input = Path(answer)
    if args.output is None:
        args.output = args.input.with_name(args.input.stem + "_filtered.png")
    return args


def check_outputs(args):
    """Catch anything that would lose a file or fail to save, before doing the work."""
    outputs = [path for path in (args.output, args.compare) if path]
    if len({path.resolve() for path in outputs}) < len(outputs):
        raise ValueError("--output and --compare are the same file. Give them different names.")
    for path in outputs:
        if path.resolve() == args.input.resolve():
            raise ValueError(f"{path} is the input image. Choose another name so the original is kept.")
        if path.exists() and not args.force:
            raise ValueError(f"{path} already exists. Add --force to replace it, or choose another name.")
        if not path.parent.is_dir():
            raise ValueError(f"The folder {path.parent} does not exist. Create it first.")


def run(args):
    image = load_image(args.input)
    check_outputs(args)

    original = image
    if args.add_noise is not None:
        image = add_noise(image, args.add_noise, args.seed)

    start = time.perf_counter()
    filtered, mask = modified_mean_filter(image, args.window, args.tolerance)
    seconds = time.perf_counter() - start

    panels = [("Before", image), ("After", filtered)]
    if args.add_noise is not None:
        panels = [("Original", original), ("Noise added", image), ("Filtered", filtered)]

    # Encode everything first, so a bad file name cannot leave half the results behind.
    files = [(args.output, encode_image(args.output, filtered))]
    if args.compare:
        files.append((args.compare, encode_image(args.compare, comparison(panels))))
    for path, data in files:
        path.write_bytes(data)

    height, width = image.shape[:2]
    noisy = int(np.count_nonzero(mask if mask.ndim == 2 else mask.any(axis=2)))
    print(f"Image    {width} x {height}, {'greyscale' if image.ndim == 2 else 'colour'}")
    print(f"Noise    {noisy:,} pixels ({noisy / (width * height):.1%})"
          if noisy else "Noise    none found, image is unchanged")
    print(f"Time     {seconds * 1000:.1f} ms")
    if args.add_noise is not None:
        print(f"Quality  {psnr(original, image):.1f} dB with noise, "
              f"{psnr(original, filtered):.1f} dB filtered (PSNR, higher is better)")
    for label, (path, _) in zip(("Saved", "Compare"), files):
        print(f"{label:<8} {path}")
    if args.input.suffix.lower() in (".jpg", ".jpeg") and args.add_noise is None and not args.tolerance:
        print("Tip      JPEG blurs noise. If dots remain, try --tolerance 10.")

    if args.add_noise is None and noisy > 0.7 * width * height:
        print("Warning: most of this image is pure black or white, so real detail was treated as\n"
              "noise. This filter suits photos, not text or line art. Check the result.",
              file=sys.stderr)

    if args.show:
        show(comparison(panels))


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except FileNotFoundError:
        print(f"Error: {args.input} was not found. Check the path and try again.", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Error: {error.filename or args.input}: {error.strerror}.", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.", file=sys.stderr)
        sys.exit(130)
