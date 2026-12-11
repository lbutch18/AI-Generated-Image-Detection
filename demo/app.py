"""Streamlit demo for the NTIRE CLIP image detector."""

from hashlib import file_digest
from io import BytesIO
import logging
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from transformers import CLIPImageProcessor

from provenance import AI_EDITED, AI_GENERATED, Credentials, inspect_credentials, unsigned_hints


CHECKPOINT = Path(__file__).resolve().parents[1] / "training/ntire/models/CLIPClassifier.pth"
CHECKPOINT_SHA256 = "add9af4a93781a1076eed42e1c3b4d3c7821b2a982c3ef1c1a9b0bb224f5b989"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
LIKELY_REAL_MAX = 0.20
LIKELY_AI_MIN = 0.80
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


def verdict(score):
    if score >= LIKELY_AI_MIN:
        return "Likely AI-generated"
    if score <= LIKELY_REAL_MAX:
        return "Likely real"
    return "Uncertain"


def show_provenance(credentials, hints):
    st.subheader("File information")
    st.markdown("**Content Credentials**")
    if credentials.state == "trusted":
        st.write("Verified. The signer is trusted by this app.")
    elif credentials.state == "valid":
        st.write("Signature verified. The signer is outside this app’s trust list.")
    elif credentials.state == "invalid":
        st.write("Found, but verification failed.")
    elif credentials.state == "absent":
        st.write("No embedded Content Credentials found.")
    else:
        st.write("Couldn’t check this file for embedded credentials.")

    if credentials.issuer:
        st.text(f"Issuer: {credentials.issuer}")
    for claim in credentials.claims:
        st.text("Declares AI generation" if claim.label == AI_GENERATED else "Declares AI editing")
        if claim.tool:
            st.text(f"Tool: {claim.tool}")
    if credentials.state in {"trusted", "valid"} and not credentials.claims:
        st.write("No AI generation or editing declared in this credential.")

    if hints is None:
        st.markdown("**AI-related file tags**")
        st.write("Couldn’t read the file’s tags.")
    elif hints:
        st.markdown("**AI-related file tags (unverified)**")
        tag_labels = {
            AI_GENERATED: "File tag indicates AI generation",
            AI_EDITED: "File tag indicates AI editing",
        }
        for hint in hints:
            st.text(tag_labels.get(hint, hint))
    else:
        st.markdown("**AI-related file tags**")
        st.write("None found.")
    st.caption("AI-generated images can have neither credentials nor tags. This check doesn’t scan for invisible watermarks.")


def main():
    st.set_page_config(page_title="AI-Generated Image Detection", layout="centered")
    st.title("AI-Generated Image Detection")
    st.write("Upload an image to see how a fine-tuned CLIP vision transformer scores it.")
    upload = st.file_uploader("Choose a JPEG or PNG (up to 10 MB)", type=["jpg", "jpeg", "png"], max_upload_size=10)
    if upload is not None:
        if upload.size > MAX_UPLOAD_BYTES:
            st.error("Image too big, choose an image smaller than 10 MB.")
            return
        payload = upload.getvalue()
        try:
            with Image.open(BytesIO(payload), formats=["JPEG", "PNG"]) as source:
                if source.width * source.height > MAX_PIXELS:
                    st.error("Image too large, choose an image with under 20 megapixels.")
                    return
                mime_type = Image.MIME[source.format]
                image = ImageOps.exif_transpose(source).convert("RGB")
                try:
                    hints = unsigned_hints(source)
                except Exception:
                    logger.exception("Could not inspect unsigned image metadata")
                    hints = None
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            st.error("This file could not be opened as a JPEG or PNG.")
            return
        st.image(image, width="stretch")
        try:
            credentials = inspect_credentials(payload, mime_type)
        except Exception:
            logger.exception("Could not inspect Content Credentials")
            credentials = Credentials("unavailable")

        st.subheader("Model results")
        try:
            with st.spinner("Scoring the image…"):
                score = score_image(image, *load_detector())
        except Exception:
            logger.exception("Could not score upload")
            st.error("The detector is temporarily unavailable.")
        else:
            st.markdown(f"**{verdict(score)}**")
            st.metric("AI score", f"{score:.3f}")
            st.caption("Higher scores (0–1) indicate stronger model evidence of AI generation.")
        show_provenance(credentials, hints)

    with st.expander("About the detector"):
        st.write("Detection uses a neural network trained to distinguish between human-generated and AI-generated images. Accuracy is not guaranteed, and the model may be biased or misled by certain content. The model was trained on a dataset of images generated by various AI models and may not generalize to all AI-generated images.")


if __name__ == "__main__":
    main()
