import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Image Morphing Detection",
    page_icon="🔍"
)

st.title("🔍 Image Morphing Detection")

st.write(
    "Upload an image to analyze possible signs "
    "of image manipulation."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    st.success("Image uploaded successfully!")

    st.info(
        "Image analysis will be added in the next stage."
    )
