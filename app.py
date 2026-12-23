
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

st.set_page_config(
    page_title="AI Image Detection System",
    page_icon="🔍",
    layout="wide"
)

MODEL_ID = "hamzenium/ViT-Deepfake-Classifier"


@st.cache_resource
def load_detector():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


st.title("🔍 AI Image Detection System")

st.write(
    "Upload an image to check whether it is likely "
    "real or AI-generated."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload an image",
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
                    probabilities = torch.softmax(
                        outputs.logits, dim=-1
                    )[0]

                class_id = int(torch.argmax(probabilities))
                confidence = float(probabilities[class_id])

                raw_label = model.config.id2label.get(
                    class_id,
                    model.config.id2label.get(
                        str(class_id), "unknown"
                    )
                )

                label = str(raw_label).lower()

                st.subheader("Detection Result")

                if any(word in label for word in [
                    "fake", "artificial", "deepfake", "generated"
                ]):
                    st.error("🤖 LIKELY AI-GENERATED IMAGE")

                elif "real" in label or "human" in label:
                    st.success("📷 LIKELY REAL IMAGE")

                else:
                    st.warning("Unknown model category")

                st.write("Model label:", raw_label)

                st.metric(
                    "Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

                st.caption(
                    "Experimental prediction. Results are not guaranteed."
                )

    except Exception as error:
        st.error("Unable to analyze the image.")
        st.code(str(error))


st.divider()

st.subheader("About This Project")

st.write("""
This project uses a Vision Transformer (ViT) model
to classify images as real or manipulated.

It is designed as an educational AI image detection system.
""")

st.warning("""
This detector can make incorrect predictions.
Its results should not be treated as proof of authenticity.
""")

st.caption("Developed by Ganesh | 2nd Year CSE")

        
