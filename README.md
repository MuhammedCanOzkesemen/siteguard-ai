# SiteGuard AI — Construction Safety Detection
Academic object-detection prototype using a fine-tuned Ultralytics YOLO11 Nano model. Upload an image, inspect bounding boxes and confidence scores, and download the annotated image. Not a certified safety system.

## Run locally
Python 3.11 recommended. Install `pip install -r requirements.txt`, place your trained `best.pt` next to `app.py`, then run `streamlit run app.py`.
Alternatively set `MODEL_REPO` to the public Hugging Face repository containing the checkpoint (and `MODEL_REPO_TYPE=model` if stored in a model repo).

## Training and evaluation
Run the included Jupyter notebook on a Colab GPU. It downloads the dataset, inspects the actual classes/splits, reserves held-out test images if needed, fine-tunes YOLO11n, evaluates the checkpoint, and exports deployment and evaluation files. See the generated evaluation report for measured results. No metrics are prefilled.

## Sources and license
- Ultralytics Construction-PPE dataset: https://docs.ultralytics.com/datasets/detect/construction-ppe/ — dataset CC BY 4.0 as documented; split adapted if no test split exists. Check archive metadata for individual attribution.
- YOLO11: https://docs.ultralytics.com/models/yolo11/ — Ultralytics AGPL-3.0 / Enterprise licensing. This educational project is distributed under AGPL-3.0.
- Ultralytics: https://github.com/ultralytics/ultralytics
- Streamlit: https://streamlit.io/

## Streamlit Community Cloud
Upload app.py, requirements.txt, packages.txt and your fine-tuned best.pt (if small enough for GitHub browser upload) to the repository root. Select Python 3.11 and app.py as the entry point. For larger weights, use a public model repository and configure MODEL_REPO and MODEL_REPO_TYPE=model in the deployment environment.


## Reused checkpoint and attribution
This deployment reuses the original SiteGuard AI project and trained checkpoint published by Hüseyin Mert Günebakan: https://github.com/HuseyinGunebakan/siteguard-ai . No new training is performed by this deployment. Original training results belong to the source project. Obtain permission for reuse if required by the course, and report only your own deployment tests as your own work.
