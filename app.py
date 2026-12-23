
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
st.write("Check whether an image is likely real or AI-generated.")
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

            with st.spinner("Loading detector and analyzing image..."):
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

                class_id = int(torch.argmax(probabilities).item())
                confidence = float(probabilities[class_id].item())

                # Read the actual label from the model
                raw_label = model.config.id2label.get(
                    class_id,
                    model.config.id2label.get(str(class_id), "unknown")
                )

                label = str(raw_label).lower()

                st.subheader("Detection Result")

                if "real" in label:
                    st.success("📷 LIKELY REAL IMAGE")

                elif any(word in label for word in [
                    "fake", "artificial", "deepfake", "generated"
                ]):
                    st.error("🤖 LIKELY AI-GENERATED / MANIPULATED IMAGE")

                else:
                    st.warning("Unknown model category")

                st.write("Model label:", raw_label)

                st.metric(
                    "Model confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

                st.caption(
                    "Experimental result. A high confidence score "
                    "does not prove that an image is authentic or fake."
                )

    except Exception as error:
        st.error("Could not analyze the image.")
        st.code(str(error))

st.divider()

st.subheader("About This Project")

st.write("""
This project uses a Vision Transformer (ViT) model
to analyze images and identify real or manipulated content.
""")

st.warning(
    "The model was trained on a particular dataset.
    It may not recognize every modern AI image generator.
    Results are not guaranteed."
)

st.caption("Developed by Ganesh | 2nd Year CSE")

