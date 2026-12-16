import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import io

# Page configuration
st.set_page_config(
    page_title="Image Morphing Detection",
    page_icon="🔍",
    layout="wide"
)

# Title
st.title("🔍 Image Morphing Detection System")
st.write("Upload an image to analyze whether it may have been manipulated.")

st.divider()

# Image upload
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Error Level Analysis
    st.subheader("Error Level Analysis (ELA)")

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    compressed = Image.open(buffer).convert("RGB")

    ela_image = ImageChops.difference(image, compressed)

    extrema = ela_image.getextrema()
    max_diff = max(channel[1] for channel in extrema)

    if max_diff > 0:
        scale = 255.0 / max_diff
        ela_image = ImageEnhance.Brightness(
            ela_image
        ).enhance(scale)

    st.image(
        ela_image,
        caption="ELA Analysis Result",
        use_container_width=True
    )

    st.divider()

    # Image information
    st.subheader("Image Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Width", image.width)
    col2.metric("Height", image.height)
    col3.metric("Format", "RGB")

    st.success("Image analysis completed successfully.")

    st.info(
        "ELA highlights differences in JPEG compression. "
        "It does not independently prove that an image is morphed."
    )

else:
    st.info("Please upload an image to start analysis.")



              
