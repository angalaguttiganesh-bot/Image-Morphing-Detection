
import streamlit as st
import io
from PIL import Image, ImageChops, ImageEnhance
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="Image Authenticity Detection",
    page_icon="🔍",
    layout="wide"
)

# Load AI detection model
model="aaronkantrowitz/ai-human-generated-image-detection",
@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model=MODEL_NAME,
        device=-1
    )

# Website title
st.title("🔍 Image Morphing & AI Detection System")

st.write(
    "Upload an image to analyze whether it is likely "
    "human-created or AI-generated."
)

st.divider()

# Image upload
uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    # Image information
    st.subheader("Image Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Width", image.width)
    col2.metric("Height", image.height)
    col3.metric("Format", "RGB")

    st.divider()

    # ELA analysis
    st.subheader("Error Level Analysis (ELA)")

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    compressed = Image.open(buffer).convert("RGB")

    difference = ImageChops.difference(
        image,
        compressed
    )

    ela_image = ImageEnhance.Brightness(
        difference
    ).enhance(10)

    st.image(
        ela_image,
        caption="ELA Analysis",
        use_container_width=True
    )

    st.info(
        "ELA highlights differences in compression. "
        "It cannot independently prove an image is fake."
    )

    st.divider()

    # AI image detection
    st.subheader("AI Image Detection")

    if st.button("Analyze Image", type="primary"):

        try:
            with st.spinner("Analyzing image..."):

                detector = load_model()
                predictions = detector(image)

                best = max(
                    predictions,
                    key=lambda item: item["score"]
                )

                label = best["label"].lower()
                score = best["score"]

                st.subheader("Detection Result")

                if "ai" in label or "generated" in label:
                    st.error("🤖 LIKELY AI-GENERATED IMAGE")

                elif "human" in label or "real" in label:
                    st.success("📷 LIKELY HUMAN-CREATED IMAGE")

                else:
                    st.warning(
                        "The model returned an unknown category."
                    )

                st.write("Model prediction:", best["label"])

                st.metric(
                    "Model confidence score",
                    f"{score * 100:.2f}%"
                )

                st.progress(float(score))

                st.caption(
                    "This score is the model's confidence, "
                    "not a guarantee of correctness."
                )

        except Exception as error:
            st.error(
                "Model could not analyze the image. "
                "Please try again later."
            )
            st.caption(str(error))

st.divider()

st.subheader("About This Project")

st.write("""
This project uses image analysis and a pretrained
Vision Transformer (ViT) classification model.

It provides an experimental prediction of whether
an image is human-created or AI-generated.
""")

st.warning(
    "This is an experimental detector. It can produce "
    "false predictions, especially for edited, compressed "
    "or unfamiliar images. It does not currently provide "
    "a trained face-morphing classification result."
)

st.caption("Developed by Ganesh | 2nd Year CSE")




              
