# U-Net Pedestrian Segmentation

An interactive Streamlit application for binary semantic segmentation of pedestrians in street images.

## Model details

- **Architecture:** U-Net encoder-decoder with skip connections
- **Framework:** TensorFlow / Keras
- **Dataset:** Penn-Fudan Pedestrian
- **Input:** RGB image resized to 128 × 128
- **Output:** Binary pedestrian/background mask
- **Threshold:** 0.5

The application downloads the trained model from the public Hugging Face Space:

https://huggingface.co/spaces/L3bohang/unet-pedestrian-segmentation

The model is downloaded on first app use and cached for subsequent requests. It is not duplicated in this GitHub repository.

## Held-out test results

Actual results recorded from the notebook's 26-image test set:

| Metric | Result |
|---|---:|
| Mean Dice score | 0.7246 |
| Mean IoU | 0.5854 |
| Pixel accuracy | 0.9169 |
| Test images | 26 |

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app**.
3. Choose this repository, the `main` branch, and `app.py` as the entry point.
4. In Advanced settings, choose Python 3.12 if available.
5. Deploy the application.

The app runs TensorFlow inference on CPU. The first request downloads the trained model from Hugging Face.
