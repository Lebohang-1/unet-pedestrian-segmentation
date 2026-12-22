import io
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import numpy as np
import requests
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="U-Net Pedestrian Segmentation",
    page_icon="🚶",
    layout="wide",
)

MODEL_URL = (
    "https://huggingface.co/spaces/L3bohang/"
    "unet-pedestrian-segmentation/resolve/main/unet_pedestrian_model.keras"
)
MODEL_PATH = Path.home() / ".cache" / "unet_pedestrian_model.keras"


@st.cache_resource(show_spinner="Downloading and loading the trained U-Net model...")
def load_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        temporary_path = MODEL_PATH.with_suffix(".download")
        try:
            with requests.get(MODEL_URL, stream=True, timeout=(30, 600)) as response:
                response.raise_for_status()
                with open(temporary_path, "wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)

            if temporary_path.stat().st_size < 1_000_000:
                raise RuntimeError("The downloaded model file is unexpectedly small.")

            temporary_path.replace(MODEL_PATH)
        except Exception as exc:
            if temporary_path.exists():
                temporary_path.unlink()
            raise RuntimeError(
                "Could not download the trained model from Hugging Face. "
                "Confirm that the Space is public and that "
                "'unet_pedestrian_model.keras' exists in its root folder. "
                f"Details: {exc}"
            ) from exc

    try:
        return tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    except Exception as exc:
        raise RuntimeError(
            "The model downloaded, but TensorFlow could not load it. "
            "Check the TensorFlow/Keras version used to save the model. "
            f"Details: {exc}"
        ) from exc


def segment_image(image: Image.Image, model, threshold: float = 0.5):
    original = image.convert("RGB")
    resized = original.resize((128, 128), Image.Resampling.BILINEAR)

    input_array = np.asarray(resized, dtype=np.float32) / 255.0
    input_array = np.expand_dims(input_array, axis=0)

    probability_map = model.predict(input_array, verbose=0)[0, :, :, 0]
    binary_small = (probability_map >= threshold).astype(np.uint8) * 255

    mask = Image.fromarray(binary_small).resize(
        original.size, Image.Resampling.NEAREST
    )

    original_array = np.asarray(original).copy()
    mask_array = np.asarray(mask) > 0
    overlay_array = original_array.copy()
    overlay_array[mask_array] = (
        0.5 * overlay_array[mask_array] + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    return original, mask, Image.fromarray(overlay_array)


st.title("🚶 U-Net Pedestrian Segmentation")
st.markdown(
    """
    Upload a street image to identify pedestrian regions using a trained
    **U-Net convolutional neural network**. The app displays the original
    image, a binary pedestrian mask, and a red segmentation overlay.
    """
)

with st.sidebar:
    st.header("Model information")
    st.write("**Architecture:** U-Net")
    st.write("**Framework:** TensorFlow / Keras")
    st.write("**Dataset:** Penn-Fudan Pedestrian")
    st.write("**Input resolution:** 128 × 128 RGB")
    st.write("**Task:** Binary semantic segmentation")
    st.write("**Prediction threshold:** 0.50")

    st.divider()
    st.header("Held-out test results")
    st.metric("Mean Dice score", "72.46%")
    st.metric("Mean IoU", "58.54%")
    st.metric("Pixel accuracy", "91.69%")
    st.caption(
        "Recorded evaluation results from the 26-image test set. "
        "These are not recalculated for each uploaded image."
    )

uploaded_file = st.file_uploader(
    "Choose a street image",
    type=["png", "jpg", "jpeg"],
    help="Upload a street photograph in PNG or JPEG format.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        model = load_model()

        with st.spinner("Segmenting pedestrian regions..."):
            original, mask, overlay = segment_image(image, model)

        st.success("Segmentation completed.")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(original, caption="Original image", use_container_width=True)
        with col2:
            st.image(mask, caption="Predicted binary mask", use_container_width=True)
        with col3:
            st.image(overlay, caption="Pedestrian overlay", use_container_width=True)

        mask_buffer = io.BytesIO()
        mask.save(mask_buffer, format="PNG")
        st.download_button(
            "Download predicted mask",
            data=mask_buffer.getvalue(),
            file_name="pedestrian_mask.png",
            mime="image/png",
        )

    except Exception as exc:
        st.error(f"Segmentation could not be completed: {exc}")
else:
    st.info("Upload a street image to start pedestrian segmentation.")
    st.markdown(
        """
        **How it works**
        1. The input image is resized to 128 × 128 pixels.
        2. U-Net predicts a foreground probability for every pixel.
        3. A threshold of 0.5 converts probabilities into a binary mask.
        4. Predicted pedestrian pixels are highlighted in red in the overlay.
        """
    )

st.divider()
st.caption(
    "Computer Vision Lab — U-Net architecture and binary semantic segmentation."
)
