from __future__ import annotations

import base64
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass
try:
    import pillow_avif  # noqa: F401 -- registers AVIF on older Pillow builds
except ImportError:
    pass

MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 60_000_000
FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF", "HEIF", "HEIC", "AVIF"}


@dataclass
class Photo:
    view: str
    image: Image.Image
    jpeg: bytes
    source_format: str

    @property
    def data_url(self) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode("ascii")


def load_photo(path: str | Path, view: str = "front") -> Photo:
    file = Path(path)
    if not file.is_file() or file.stat().st_size > MAX_BYTES:
        raise ValueError("图片不存在或超过 64 MB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(file) as opened:
                fmt = opened.format or ""
                if fmt not in FORMATS:
                    raise ValueError("不支持此图片编码: " + fmt)
                if opened.width * opened.height > MAX_PIXELS:
                    raise ValueError("图片超过 6000 万像素")
                opened.seek(0)
                frame = ImageOps.exif_transpose(opened)
                frame.load()
                icc = frame.info.get("icc_profile")
                if icc:
                    try:
                        frame = ImageCms.profileToProfile(
                            frame, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                            ImageCms.createProfile("sRGB"), outputMode="RGBA" if "A" in frame.getbands() else "RGB",
                        )
                    except (ValueError, OSError, ImageCms.PyCMSError):
                        pass
                if frame.mode in ("RGBA", "LA") or "transparency" in frame.info:
                    rgba = frame.convert("RGBA")
                    image = Image.new("RGB", rgba.size, "white")
                    image.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    image = frame.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("图片损坏、编码不受支持或尺寸异常") from error
    small = image.copy()
    small.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=90, optimize=True)
    return Photo(view, image, buffer.getvalue(), fmt)


def codecs() -> dict[str, bool]:
    Image.init()
    supported = set(Image.OPEN)
    return {name: ("HEIF" if name == "HEIC" else name) in supported for name in sorted(FORMATS)}
