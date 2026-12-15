
from PIL import Image, ImageChops, ImageEnhance
import io

def analyze_image(uploaded_file):
    uploaded_file.seek(0)
    image = Image.open(uploaded_file)

    result = {
        "width": image.width,
        "height": image.height,
        "format": image.format,
        "file_size": uploaded_file.size
    }

    rgb_image = image.convert("RGB")

    buffer = io.BytesIO()
    rgb_image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    compressed = Image.open(buffer)

    difference = ImageChops.difference(
        rgb_image, compressed
    )

    ela_image = ImageEnhance.Contrast(
        difference
    ).enhance(10)

    result["ela_image"] = ela_image

    return result
    
