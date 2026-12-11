from PIL import Image

def analyze_image(uploaded_file):

    uploaded_file.seek(0)

    image = Image.open(uploaded_file)

    result = {
        "width": image.width,
        "height": image.height,
        "format": image.format,
        "file_size": uploaded_file.size
    }

    return result
