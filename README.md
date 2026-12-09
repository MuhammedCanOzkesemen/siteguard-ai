SiteGuard AI — Construction PPE Detection
SiteGuard AI is an educational object detection web application that uses a fine-tuned YOLO11 Nano model to identify construction-site safety equipment and related objects in uploaded images.
Features
- Upload JPG, PNG, or WebP images.
- View detected objects with bounding boxes and confidence scores.
- Adjust confidence and IoU thresholds.
- See object counts and processing time.
- Download the annotated image.
Technologies
Python · Ultralytics YOLO11 · PyTorch · Streamlit · Pillow
Run locally
Use Python 3.11 and run:
pip install -r requirements.txt
streamlit run app.py
Keep best.pt in the same folder as app.py.
Deployment
The app is configured for Streamlit Community Cloud. Deploy the main branch with app.py as the entry point, using Python 3.11. The repository must include requirements.txt, packages.txt, and access to best.pt.
Project credits
- Web application deployment: Muhammed Can Ozkesemen
- Original trained model and training work: Huseyin Mert Gunebakan — source project
This deployment reuses an existing trained checkpoint; it does not represent a new model-training experiment by the deployer.
References
- Construction-PPE dataset — CC BY 4.0 dataset license
- Ultralytics YOLO11 — see Ultralytics licensing terms
- Streamlit
Disclaimer: Academic demonstration only. This application is not a certified workplace safety inspection system.
