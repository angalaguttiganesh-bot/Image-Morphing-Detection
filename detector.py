from PIL import Image, ImageChops, ImageStat
import io

def analyze_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")

    width, height = image.size
    file_size = uploaded_file.size

    result = {
        "width": width,
        "height": height,
        "file_size": file_size,
        "format": Image.open(uploaded_file).format
    }

    return result
