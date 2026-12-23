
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

# AI detection model
MODEL_NAME = "dima806/ai_vs_human_generated_image_detection"

# Load model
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
    "Upload an image to check whether it is likely "
    "a real photograph or an AI-generated image."
)

st.divider()

# Upload image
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

    # Error Level Analysis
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
        "ELA highlights compression differences. "
        "It cannot independently prove an image is fake."
    )

    st.divider()

    # AI Image Detection
    st.subheader("AI Image Detection")

    if st.button("Analyze Image", type="primary"):

        try:
            with st.spinner("Analyzing image..."):

                detector = load_model()
                predictions = detector(image)

                # Find AI and human scores
                ai_score = 0.0
                human_score = 0.0

                for prediction in predictions:
                    label = prediction["label"].lower()
                    score = float(prediction["score"])

                    if "ai" in label or "generated" in label:
                        ai_score = score

                    elif "human" in label:
                        human_score = score

                st.subheader("Detection Result")

                if ai_score >= human_score:
                    st.error("🤖 LIKELY AI-GENERATED IMAGE")
                    result = "AI-generated"

                else:
                    st.success("📷 LIKELY HUMAN-CREATED IMAGE")
                    result = "Human-created"

                st.write("Prediction:", result)

                st.metric(
                    "AI-generated score",
                    f"{ai_score * 100:.2f}%"
                )

                st.metric(
                    "Human-created score",
                    f"{human_score * 100:.2f}%"
                )

                st.caption(
                    "These are model scores, not guaranteed accuracy. "
                    "Edited or unfamiliar images may be misclassified."
                )

        except Exception as error:
            st.error("Unable to analyze this image.")
            st.write(str(error))

st.divider()

# About project
st.subheader("About This Project")

st.write("""
This project uses a pretrained Vision Transformer (ViT)
model to classify images as human-created or AI-generated.

It also provides Error Level Analysis (ELA) for
additional image inspection.
""")

st.warning(
    "This is an experimental detection system. "
    "It can make incorrect predictions and should not "
    "be treated as proof of image authenticity."
)

st.caption("Developed by Ganesh | 2nd Year CSE")


    
