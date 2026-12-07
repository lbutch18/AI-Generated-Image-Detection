"""Streamlit demo for the NTIRE CLIP image detector."""

from hashlib import file_digest
import logging
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from transformers import CLIPImageProcessor


CHECKPOINT = Path(__file__).resolve().parents[1] / "training/ntire/models/CLIPClassifier.pth"
CHECKPOINT_SHA256 = "add9af4a93781a1076eed42e1c3b4d3c7821b2a982c3ef1c1a9b0bb224f5b989"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
logger = logging.getLogger(__name__)


class CLIPBinaryClassifier(nn.Module):
    """The class used to save the project-owned notebook checkpoint."""

    def forward(self, images):
        return self.classifier(self.encoder(images).pooler_output)


@st.cache_resource
def load_detector():
    # This fixed, project-owned checkpoint predates weights-only serialization.
    # The upload widget only accepts images and never supplies a checkpoint.
    torch.set_num_threads(2)
    with CHECKPOINT.open("rb") as checkpoint_file:
        if file_digest(checkpoint_file, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("The verified full-shard CLIP checkpoint is required.")
        checkpoint_file.seek(0)
        model = torch.load(checkpoint_file, map_location="cpu", weights_only=False).eval()
    processor = CLIPImageProcessor(
        size={"shortest_edge": 224},
        crop_size={"height": 224, "width": 224},
    )
    return model, processor


def score_image(image, model, processor):
    pixels = processor(images=image, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        return model(pixels).softmax(dim=1)[0, 1].item()


def main():
    st.set_page_config(page_title="AI-Generated Image Detection", layout="centered")
    st.title("AI-Generated Image Detection")
    st.write("Upload an image to see how a fine-tuned CLIP vision transformer scores it.")
    upload = st.file_uploader("Choose a JPEG or PNG (up to 10 MB)", type=["jpg", "jpeg", "png"], max_upload_size=10)
    if upload is not None:
        if upload.size > MAX_UPLOAD_BYTES:
            st.error("Choose an image smaller than 10 MB.")
            return
        try:
            with Image.open(upload, formats=["JPEG", "PNG"]) as source:
                if source.width * source.height > MAX_PIXELS:
                    st.error("Choose an image under 20 megapixels.")
                    return
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            st.error("This file could not be opened as a JPEG or PNG.")
            return
        st.image(image, width="stretch")
        try:
            with st.spinner("Scoring the image…"):
                score = score_image(image, *load_detector())
        except Exception:
            logger.exception("Could not score upload")
            st.error("The detector is temporarily unavailable.")
            return
        st.metric("AI score", f"{score:.3f}")
        st.caption("Higher scores mean the model found more evidence of AI generation. The score is uncalibrated and cannot establish an image's origin.")

    with st.expander("About the detector"):
        st.write("The model uses the CLIP ViT-B/32 image encoder and a binary classifier trained on all six NTIRE training shards.")
        st.write("On the NTIRE public test, ROC AUC was 0.886 on clean images and 0.760 on distorted images.")


if __name__ == "__main__":
    main()
