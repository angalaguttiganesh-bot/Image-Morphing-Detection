
st.subheader("Image Analysis")

st.write("Error Level Analysis (ELA) Result:")

st.image(
    result["ela_image"],
    caption="ELA Visualization",
    use_container_width=True
)

st.info(
    "ELA highlights possible image editing "
    "inconsistencies. It cannot confirm morphing."
)

        
