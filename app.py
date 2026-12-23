
import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(
    page_title="AI Image Detection",
    page_icon="🔍"
)

st.title("🔍 AI Image Detection System")
st.write("Upload an image to check whether it is AI-generated or human-created.")

MODEL_NAME = "dima806/ai_vs_human_generated_image_detection"

@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model=MODEL_NAME,
        device=-1
    )

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze Image"):
        try:
            with st.spinner("Analyzing image..."):
                detector = load_model()
                predictions = detector(image)

                ai_score = 0
                human_score = 0

                for result in predictions:
                    label = result["label"].lower()
                    score = result["score"]

                    if "ai" in label or "generated" in label:
                        ai_score += score

                    elif "human" in label:
                        human_score += score

                st.subheader("Detection Result")

                st.write(f"AI score: {ai_score * 100:.2f}%")
                st.write(f"Human score: {human_score * 100:.2f}%")

                if ai_score >= human_score:
                    st.error("AI-GENERATED IMAGE")
                else:
                    st.success("HUMAN-CREATED IMAGE")

        except Exception as e:
            st.error(f"Error: {e}")


    
