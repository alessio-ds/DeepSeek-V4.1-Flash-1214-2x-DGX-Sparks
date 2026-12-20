"""Retry a truncated JPEG in a CPU-only Pillow subprocess, with bounded input, pixels, memory, and output."""
import io
from pathlib import Path
import subprocess
import sys

MAX_INPUT = 16 << 20
MAX_PIXELS = 16_000_000
MAX_OUTPUT = 24 << 20
PNG = b"\x89PNG\r\n\x1a\n"


def recover_truncated_jpeg(raw: bytes) -> bytes | None:
    if len(raw) > MAX_INPUT or not raw.startswith(b"\xff\xd8"):
        return None
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve())],
            input=raw,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode or len(result.stdout) > MAX_OUTPUT or not result.stdout.startswith(PNG):
        return None
    return result.stdout


def _decode(raw: bytes) -> bytes:
    from PIL import Image, ImageFile, ImageOps

    if len(raw) > MAX_INPUT:
        raise ValueError("JPEG too large")
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("JPEG pixel limit exceeded")
        # This flag affects every decoder in the interpreter; only the isolated child toggles it.
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            image.load()
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous
        with ImageOps.exif_transpose(image) as oriented, oriented.convert("RGB") as rgb:
            out = io.BytesIO()
            rgb.save(out, format="PNG", compress_level=1)
            if out.tell() > MAX_OUTPUT:
                raise ValueError("recovered PNG too large")
            return out.getvalue()


if __name__ == "__main__":
    if sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (12, 12))
    try:
        sys.stdout.buffer.write(_decode(sys.stdin.buffer.read(MAX_INPUT + 1)))
    except Exception:
        sys.exit(1)
