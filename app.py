from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch

from data import LABELS, TITLE
from features import BACKBONES, embeddings, prepare

RUN = Path(__file__).parent / "results"
DISPLAY = ("Non-demented", "Very mild dementia", "Mild dementia", "Moderate dementia")


@st.cache_resource
def load_model(bundle_path, weights_path):
    bundle = joblib.load(bundle_path)
    constructor, _ = BACKBONES[bundle["backbone"]]
    network = constructor(weights=None)
    network.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return bundle, network.requires_grad_(False).eval()


def classify(image, bundle, network):
    tensor = prepare(image, clahe=bundle["clahe"]).unsqueeze(0)
    middle, final = embeddings(network, tensor)
    features = np.concatenate([middle.numpy(), final.numpy()], axis=1) if bundle["fusion"] else final.numpy()
    return DISPLAY[int(bundle["model"].predict(features)[0])]


st.set_page_config(page_title="Alzheimer’s MRI Classification", page_icon="🧠")
st.title(TITLE)
st.caption("B.Tech research demonstration · 2D MRI image classification")
st.info("For research and classroom demonstration only. Use a de-identified JPEG or PNG slice "
        "from the benchmark. Clinical diagnosis and patient-level performance were not validated.")
bundle_path, weights_path = RUN / "demo.joblib", RUN / "demo-backbone.pt"
if not bundle_path.is_file() or not weights_path.is_file():
    st.error("The trained model files are missing from the results folder.")
    st.stop()

image = st.file_uploader("Upload an MRI slice", type=("jpg", "jpeg", "png"))
if image is not None:
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError

    payload = image.getvalue()
    if len(payload) > 10_000_000:
        st.error("Select an image smaller than 10 MB.")
        st.stop()
    try:
        with Image.open(BytesIO(payload), formats=("JPEG", "PNG")) as preview:
            if preview.width * preview.height > 4_000_000:
                st.error("Select an image with at most 4 million pixels.")
                st.stop()
            preview.load()
            st.image(preview, caption="Uploaded slice", width=270)
        bundle, network = load_model(bundle_path, weights_path)
        prediction = classify(BytesIO(payload), bundle, network)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("The image file could not be read.")
        st.stop()
    st.subheader("Predicted dataset label")
    st.write(prediction)
    st.caption(f'{bundle["backbone"]} + SVM · {len(LABELS)} benchmark classes')
