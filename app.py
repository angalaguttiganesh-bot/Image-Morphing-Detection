import streamlit as st
from detector import analyze_image

st.set_page_config(
    page_title="Image Morphing Detection",
    page_icon="🔍"
)

st.title("🔍 Image Morphing Detection")

st.write("Upload an image to examine its properties.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Analyze Image"):

        result = analyze_image(uploaded_file)

        st.subheader("Image Information")

        st.write("Width:", result["width"])
        st.write("Height:", result["height"])
        st.write("Format:", result["format"])
        st.write("File Size:", result["file_size"], "bytes")

        st.info(
            "Image information extracted successfully. "
            "Morphing detection is not yet implemented."
        )
