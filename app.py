
import streamlit as st
import io
from PIL import Image, ImageChops, ImageEnhance
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="AI Image Detection System",
    page_icon="🔍",
    layout="wide"
)

# Model name
MODEL_NAME = "Smogy/SMOGY-Ai-images-detector"

# Load model only once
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
    "Upload an image to check whether it is "
    "AI-generated or human-created."
)

st.divider()

# Upload image
uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    try:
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

        # ELA Analysis
        st.subheader("Error Level Analysis")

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
            "ELA shows compression differences. "
            "It cannot independently prove an image is fake."
        )

        st.divider()

        # AI detection
        st.subheader("AI Image Detection")

        if st.button("Analyze Image", type="primary"):

            with st.spinner("Analyzing image..."):

                detector = load_model()
                predictions = detector(image)

                ai_score = 0.0
                human_score = 0.0

                for item in predictions:

                    label = item["label"].lower()
                    score = float(item["score"])

                    if "artificial" in label or "ai" in label:
                        ai_score = score

                    elif "human" in label:
                        human_score = score

                st.subheader("Detection Result")

                if ai_score == 0 and human_score == 0:

                    st.warning(
                        "The model returned an unknown label."
                    )

                elif ai_score >= human_score:

                    st.error("🤖 LIKELY AI-GENERATED IMAGE")

                    st.metric(
                        "AI-generated score",
                        f"{ai_score * 100:.2f}%"
                    )

                    st.metric(
                        "Human-created score",
                        f"{human_score * 100:.2f}%"
                    )

                else:

                    st.success("📷 LIKELY HUMAN-CREATED IMAGE")

                    st.metric(
                        "AI-generated score",
                        f"{ai_score * 100:.2f}%"
                    )

                    st.metric(
                        "Human-created score",
                        f"{human_score * 100:.2f}%"
                    )

                st.caption(
                    "Predictions are experimental and "
                    "are not guaranteed to be correct."
                )

    except Exception as error:

        st.error("Unable to analyze this image.")
        st.write(str(error))

st.divider()

# About project
st.subheader("About This Project")

st.write("""
This project uses a pretrained Swin Transformer
model to classify images as AI-generated or
human-created.

It also provides Error Level Analysis (ELA)
for additional image inspection.
""")

st.warning(
    "This detector may produce incorrect results. "
    "It should not be treated as proof of authenticity."
)

st.caption("Developed by Ganesh | 2nd Year CSE")

