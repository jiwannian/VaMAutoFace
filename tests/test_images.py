import importlib.util

import pytest
from PIL import Image

from autoface.images import codecs, load_photo


@pytest.mark.parametrize("format,suffix", [("JPEG","jpg"),("JPEG","jfif"),("PNG","png"),("WEBP","webp"),
    ("BMP","bmp"),("TIFF","tif"),("GIF","gif"),("AVIF","avif"),("HEIF","heic")])
def test_mainstream_formats(format, suffix, tmp_path):
    if format not in Image.SAVE:
        Image.init()
    if format not in Image.SAVE:
        pytest.skip(format + " encoder not installed")
    path = tmp_path / ("测试照片." + suffix)
    Image.new("RGB", (56, 72), "red").save(path, format)
    result = load_photo(path)
    assert result.image.size == (56, 72)
    assert result.data_url.startswith("data:image/jpeg;base64,")


def test_content_not_extension(tmp_path):
    path = tmp_path / "actual_heif.jpg"
    Image.new("RGB", (30, 40), "blue").save(path, "PNG")
    assert load_photo(path).source_format == "PNG"


def test_exif_rotation(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif(); exif[274] = 6
    Image.new("RGB", (20, 40), "red").save(path, exif=exif)
    assert load_photo(path).image.size == (40, 20)


def test_animation_first_frame(tmp_path):
    path = tmp_path / "animated.gif"
    first = Image.new("RGB", (20,20), "red")
    first.save(path, save_all=True, append_images=[Image.new("RGB", (20,20), "blue")])
    assert load_photo(path).image.getpixel((0,0)) == (255,0,0)


def test_tiff_first_page(tmp_path):
    path = tmp_path / "multi.tif"
    Image.new("RGB", (20,30), "red").save(path, save_all=True, append_images=[Image.new("RGB", (30,20), "blue")])
    assert load_photo(path).image.size == (20,30)


def test_alpha_white_background(tmp_path):
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (20,20), (0,0,0,0)).save(path)
    assert load_photo(path).image.getpixel((0,0)) == (255,255,255)


def test_corrupt_and_missing(tmp_path):
    path = tmp_path / "broken.png"; path.write_bytes(b"not an image")
    with pytest.raises(ValueError): load_photo(path)
    with pytest.raises(ValueError): load_photo(tmp_path / "missing.jpg")


def test_large_api_copy_preserves_original(tmp_path):
    path = tmp_path / "large.jpg"
    Image.new("RGB", (2100,1600), "red").save(path)
    photo = load_photo(path)
    assert photo.image.size == (2100,1600)
    import io
    assert max(Image.open(io.BytesIO(photo.jpeg)).size) == 1536


def test_required_decoders_present():
    assert all(codecs()[name] for name in ("JPEG","PNG","WEBP","BMP","TIFF","GIF","HEIC","HEIF","AVIF"))
