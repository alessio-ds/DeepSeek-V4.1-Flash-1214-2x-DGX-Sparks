"""CPU regression test for camera orientation. No model weights required."""
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageFile

from inference.image_processor import load_image, num_image_tokens
import jpeg_recovery


ARGS = SimpleNamespace(vision_patch_size=16, vision_downsample_ratio=3,
                       vision_max_wh_ratio=None, vision_min_pixels=0,
                       vision_max_n_token=1024)


def jpeg(image, orientation):
    stream = io.BytesIO()
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    image.save(stream, format="JPEG", exif=exif)
    return stream.getvalue()


class CameraOrientation(unittest.TestCase):
    def test_phone_grid_with_recipe_settings(self):
        config = Path(__file__).parent / "inference" / "config.json"
        args = SimpleNamespace(**json.loads(config.read_text()))
        source = Image.new("RGB", (4032, 3024))
        for tag, expected in [(None, (27, 36, 1001)), (6, (36, 27, 1010))]:
            with self.subTest(orientation=tag):
                _, _, _, h, w = load_image({"data": jpeg(source, tag)}, args)
                self.assertEqual((h, w, num_image_tokens(h, w)), expected)

    def test_grid_and_patch_order(self):
        # Unequal axes and asymmetric pixels expose both rotations and mirrors.
        y, x = np.indices((48, 96), dtype=np.uint8)
        source = Image.fromarray(np.stack([x, y, x + y], axis=-1))
        transforms = {
            None: lambda a: a,
            1: lambda a: a,
            2: np.fliplr,
            3: lambda a: np.rot90(a, 2),
            4: np.flipud,
            5: lambda a: a.swapaxes(0, 1),
            6: lambda a: np.rot90(a, -1),
            7: lambda a: np.rot90(a.swapaxes(0, 1), 2),
            8: np.rot90,
        }
        for mode in ("RGB", "L"):
            # Decode the untagged JPEG once so the oracle includes JPEG loss.
            image = source.convert(mode)
            with Image.open(io.BytesIO(jpeg(image, None))) as plain:
                decoded = np.asarray(plain.convert("RGB"))
            for tag, transform in transforms.items():
                with self.subTest(mode=mode, orientation=tag):
                    pixels = transform(decoded)
                    h, w = pixels.shape[:2]
                    patches, vh, vw, lh, lw = load_image({"data": jpeg(image, tag)}, ARGS)
                    self.assertEqual((vh, vw, lh, lw), (h // 16, w // 16, h // 48, w // 48))
                    actual = patches.reshape(vh, vw, 3, 16, 16).permute(0, 3, 1, 4, 2).reshape(h, w, 3)
                    expected = torch.from_numpy(pixels.astype(np.float32)) / 255
                    self.assertTrue(torch.equal(actual, ((expected - 0.5) / 0.5).bfloat16()))

    def test_truncated_jpeg_recovers_in_isolated_subprocess(self):
        y, x = np.indices((48, 96), dtype=np.uint8)
        source = Image.fromarray(np.stack([x, y, x + y], axis=-1))
        full_bytes = jpeg(source, 6)
        # Strip the EOI marker and trailing scan bytes so Pillow raises OSError unless truncated loading is enabled.
        truncated = full_bytes[:-64]
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)
        with self.assertRaises(OSError):
            with Image.open(io.BytesIO(truncated)) as im:
                im.load()
        patches, vh, vw, lh, lw = load_image({"data": truncated}, ARGS)
        # Orientation tag 6 swaps 96x48 -> 48x96 (h=96, w=48 -> vh=6, vw=3, lh=2, lw=1).
        self.assertEqual((vh, vw, lh, lw), (6, 3, 2, 1))
        self.assertEqual(patches.shape[0], vh * vw)
        # Parent interpreter's global Pillow flag must remain untouched.
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)

    def test_non_jpeg_and_oversized_inputs_fail_closed(self):
        self.assertIsNone(jpeg_recovery.recover_truncated_jpeg(b"not a jpeg"))
        self.assertIsNone(jpeg_recovery.recover_truncated_jpeg(b"\xff\xd8" + b"\x00" * 32))
        with self.assertRaises(OSError):
            load_image({"data": b"not an image at all"}, ARGS)


if __name__ == "__main__":
    unittest.main()
