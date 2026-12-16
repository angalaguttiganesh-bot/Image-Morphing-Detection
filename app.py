import streamlit as st
from PIL import Image
from transformers import pipeline

# Page configuration
st.set_page_config(
    page_title="AI Image Detection System",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI Image Detection System")
st.write(
    "Upload an image to check whether it is "
    "AI-generated or an original human-created image."
)

# Load AI detection model
@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="aaronkantrowitz/ai-human-generated-image-detection",
        device=-1
    )

# Image upload
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    st.write("### Image Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Width", image.width)
    col2.metric("Height", image.height)
    col3.metric("Format", "RGB")

    if st.button("🔍 Detect Image", type="primary"):

        try:
            with st.spinner("Analysing image... Please wait."):

                detector = load_model()

                results = detector(image)

                # Get highest scoring prediction
                prediction = max(
                    results,
                    key=lambda x: x["score"]
                )

                label = prediction["label"]
                score = prediction["score"]

                # Handle generic model labels if necessary
                if label.startswith("LABEL_"):
                    index = int(label.split("_")[1])
                    label = detector.model.config.id2label.get(
                        index, label
                    )

                label_lower = label.lower()

                st.divider()
                st.subheader("AI Detection Result")

                if (
                    "ai" in label_lower
                    or "generated" in label_lower
                    or "fake" in label_lower
                ):

                    st.error("🤖 LIKELY AI-GENERATED IMAGE")

                    st.metric(
                        "Model Score",
                        f"{score * 100:.2f}%"
                    )

                    st.write(
                        "The model predicts that this image "
                        "is AI-generated."
                    )

                elif (
                    "human" in label_lower
                    or "real" in label_lower
                ):

                    st.success("✅ LIKELY ORIGINAL / HUMAN-CREATED IMAGE")

                    st.metric(
                        "Model Score",
                        f"{score * 100:.2f}%"
                    )

                    st.write(
                        "The model predicts that this image "
                        "is human-created."
                    )

                else:

                    st.warning("Unable to interpret the model result.")

                    st.write("Predicted label:", label)

                st.caption(
                    "Note: This is a machine-learning prediction, "
                    "not proof of image authenticity. Model scores "
                    "are not guaranteed probabilities."
                )

                with st.expander("View all classification scores"):
                    for item in results:
                        st.write(
                            f"{item['label']}: "
                            f"{item['score'] * 100:.2f}%"
                        )

        except Exception as e:
            st.error(f"Error during image detection: {e}")

else:
    st.info("Please upload an image to start detection.")



    
