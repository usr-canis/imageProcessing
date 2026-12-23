# imageProcessing

For anyone with a photo full of stray black and white dots (salt-and-pepper noise): it replaces the dots and leaves every other pixel alone.

## Install

Needs Python 3. Tested with Python 3.13.

```
pip install -r requirements.txt
```

On a server with no display, install `opencv-python-headless` instead of `opencv-python`. Everything works except `--show`.

## Use

```
python main.py noisy.png
```

This saves `noisy_filtered.png` next to the original and prints how much noise was found and how long it took. Run `python main.py` alone and it asks for the path.

| Option | What it does |
| --- | --- |
| `-o FILE` | Where to save the result. The file ending sets the format. |
| `-w N` | Window size, odd, default 5. Try 7 or 9 for heavy noise. |
| `-t N` | Tolerance. Also treat values within N of black or white as noise. Use about 10 for JPEGs, which blur noise. |
| `-c FILE` | Also save a labelled before-and-after picture. |
| `--show` | Show before and after in a window. |
| `--add-noise 0.2` | Demo: add noise to 20% of the pixels first, then remove it and report the quality (PSNR). `--seed N` makes it repeatable. |
| `-f` | Replace existing output files. Without it, nothing is overwritten. |

To see it work on any clean photo:

```
python main.py photo.png --add-noise 0.2 --compare demo.png
```

## How it works

Noise of this kind is pure black (0) or pure white (255), so only those pixels are touched. Each one becomes a **trimmed mean** of the clean pixels in the window around it: drop the lowest and highest, average the rest.

- One or two clean neighbours: plain mean, as there is nothing to trim.
- No clean neighbours: black or white, whichever is more common in the window.
- At the edges, the window uses only the part inside the image.
- Colour channels are filtered separately. Transparency is kept.

You can also import it:

```python
from main import modified_mean_filter
filtered, noise_mask = modified_mean_filter(image, window_size=5)
```

## Measured results

One synthetic 512 x 512 greyscale image with 20% noise and a 5 x 5 window, on one Linux machine:

| | Time | PSNR (higher is better) |
| --- | --- | --- |
| Noisy image | | 12.3 dB |
| First version (a loop over every pixel) | 1.25 s, or 1.46 s with its printing | 30.4 dB |
| This version | 0.012 s | 42.7 dB |

The first version scored lower mainly because it skipped the edges. That image is smooth, so expect smaller gains on detailed photos.

## Limits

- It cannot tell noise from real black or white. Text, logos and line art get damaged along their edges, and blown-out highlights can change slightly. It warns when most of an image is pure black or white.
- 8-bit images only.
- Camera details (EXIF) are not copied to the result.

## Test

```
python -m unittest
```
