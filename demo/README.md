# AI-Generated Image Detection demo

DEMO LINK: https://aiimagedetect.streamlit.app/

The demo accepts a JPEG or PNG, previews it, and displays a score from the full-shard NTIRE CLIP checkpoint (runs inference on CPU currently).

From the repository root, in the existing project environment:

```powershell
python -m pip install "streamlit>=1.56,<2"
python -m streamlit run demo/app.py
```

For a separate CPU environment, install `demo/requirements.txt`. On Streamlit Community Cloud, select `demo/app.py` as the entrypoint and Python 3.12. The app expects the project-owned `training/ntire/models/CLIPClassifier.pth` checkpoint to be available as a Git LFS object. Confirm that the deployed branch contains the selected full-shard checkpoint. The local weights can differ from the version in Git.
