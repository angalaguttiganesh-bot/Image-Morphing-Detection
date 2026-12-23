
import streamlit as st
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

st.set_page_config(
    page_title="AI Image Detection System",
    page_icon="🔍",
    layout="wide"
)

MODEL_ID = "bendavidsteel/openfake-swinv2-base"

@st.cache_resource
def load_detector():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model

st.title("🔍 AI Image Detection System")

st.write(
    "Upload an image to identify whether it is "
    "likely real or AI-generated."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        col1, col2 = st.columns(2)
        col1.metric("Width", image.width)
        col2.metric("Height", image.height)

        if st.button("Analyze Image", type="primary"):

            with st.spinner("Analyzing image..."):

                processor, model = load_detector()

                inputs = processor(
                    images=image,
                    return_tensors="pt"
                )

                with torch.inference_mode():
                    outputs = model(**inputs)

                    # Model's documented temperature scaling
                    probabilities = torch.softmax(
                        outputs.logits / 2.0,
                        dim=-1
                    )[0]

                # Model labels: 0 = real, 1 = fake
                real_score = float(probabilities[0])
                ai_score = float(probabilities[1])

                st.divider()
                st.subheader("Detection Result")

                if ai_score >= 0.5:
                    st.error("🤖 LIKELY AI-GENERATED IMAGE")
                else:
                    st.success("📷 LIKELY REAL IMAGE")

                col1, col2 = st.columns(2)

                col1.metric(
                    "AI-generated score",
                    f"{ai_score * 100:.2f}%"
                )

                col2.metric(
                    "Real image score",
                    f"{real_score * 100:.2f}%"
                )

                st.caption(
                    "Scores are model predictions, not proof "
                    "of authenticity. Incorrect predictions are possible."
                )

    except Exception as error:
        st.error("Image analysis failed.")
        st.code(str(error))

st.divider()

st.subheader("About This Project")

st.write("""
The AI Image Detection System uses a Swin Transformer
model to classify images as real or AI-generated.

Users can upload images and view the model's prediction
and confidence scores.
""")

st.warning(
    "This is an experimental educational project. "
    "It may misclassify images, especially images from "
    "unfamiliar AI generators or heavily edited images."
)

st.caption("Developed by Ganesh | 2nd Year CSE")


        
