
import streamlit as st
import torch
from PIL import Image, ImageChops, ImageEnhance
from transformers import AutoImageProcessor, AutoModelForImageClassification
import io

st.set_page_config(
    page_title="AI Image Detection",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 AI Image Authenticity Detector")
st.write("Upload an image to check whether it may be AI-generated or human-created.")

MODEL_ID = "bendavidsteel/openfake-swinv2-base"

@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model

def perform_ela(original_image):
    buffer = io.BytesIO()
    original_image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    compressed = Image.open(buffer).convert("RGB")
    difference = ImageChops.difference(
        original_image.convert("RGB"), compressed
    )
    return ImageEnhance.Brightness(difference).enhance(10)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    st.subheader("Image Information")
    st.write("Width:", image.width)
    st.write("Height:", image.height)
    st.write("Format:", uploaded_file.type)

    st.divider()

    # ELA is separate from the classifier
    st.subheader("🧪 Error Level Analysis (ELA)")
    ela_image = perform_ela(image.copy())
    st.image(ela_image, caption="ELA result", use_container_width=True)
    st.caption(
        "ELA highlights differences after JPEG recompression. "
        "It cannot prove whether an image is AI-generated."
    )

    st.divider()

    st.subheader("🤖 AI Image Classification")

    if st.button("Analyze Image"):
        with st.spinner("Analyzing image..."):
            try:
                processor, model = load_model()

                inputs = processor(images=image, return_tensors="pt")

                with torch.no_grad():
                    outputs = model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits, dim=-1
                )[0]

                labels = model.config.id2label

                st.write("Model scores:")
                for index, score in enumerate(probabilities):
                    label = labels.get(index, str(index))
                    st.write(f"{label}: {score.item() * 100:.2f}%")

                best_index = int(torch.argmax(probabilities))
                best_label = labels.get(
                    best_index, str(best_index)
                ).lower()

                if "real" in best_label or "human" in best_label:
                    st.success("Prediction: HUMAN-CREATED / REAL")
                elif any(word in best_label for word in
                         ["fake", "ai", "artificial", "synthetic"]):
                    st.warning("Prediction: AI-GENERATED / FAKE")
                else:
                    st.error(
                        "The model returned an unknown label: "
                        + best_label
                    )

                st.caption(
                    "This is a model prediction, not a guaranteed result."
                )

            except Exception as error:
                st.error(f"Error: {error}")

