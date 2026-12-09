import io
import os
import time
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title='SiteGuard AI', page_icon='🦺', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1150px; padding-top: 2rem;}
.hero {background: linear-gradient(110deg,#142c40,#244c58);color:white;padding:28px;border-radius:16px;margin-bottom:20px;}
.hero h1 {margin:0;color:white;font-size:2.4rem;} .hero p {color:#e2eef0;margin:6px 0 0;}
[data-testid="stMetric"] {border:1px solid #80929b55;border-radius:12px;padding:12px;}
</style><div class="hero"><h1>SiteGuard AI</h1><p>Construction safety · PPE object detection · Fine-tuned YOLO11 Nano</p></div>''', unsafe_allow_html=True)
st.caption('Academic prototype — detections are not a substitute for a workplace safety inspection.')
@st.cache_resource
def get_model():
    p = Path(__file__).with_name('best.pt')
    if not p.exists():
        repo = os.getenv('MODEL_REPO')
        if repo:
            from huggingface_hub import hf_hub_download
            p = Path(hf_hub_download(repo_id=repo, filename='best.pt', repo_type=os.getenv('MODEL_REPO_TYPE','space')))
        else:
            return None
    return YOLO(str(p))
with st.sidebar:
    st.header('Detection settings')
    confidence = st.slider('Confidence threshold', 0.05, 0.95, 0.25, 0.05)
    iou = st.slider('NMS IoU threshold', 0.1, 0.9, 0.45, 0.05)
    st.markdown('**Model:** YOLO11n · custom PPE weights')
    st.markdown('[Dataset documentation](https://docs.ultralytics.com/datasets/detect/construction-ppe/)')
file = st.file_uploader('Upload a construction or industrial image', type=['jpg','jpeg','png','webp'])
if file is None:
    st.info('Choose an image to detect visible safety equipment, people and missing-PPE classes supported by the trained model.')
    st.stop()
try:
    image = ImageOps.exif_transpose(Image.open(file)).convert('RGB')
except Exception:
    st.error('Unable to decode this image. Please upload a valid image.'); st.stop()
left,right = st.columns(2)
with left:
    st.subheader('Original image'); st.image(image, use_container_width=True)
model = get_model()
if model is None:
    st.error('Fine-tuned best.pt is not available. Add the trained checkpoint to the application directory.'); st.stop()
with st.spinner('Detecting objects…'):
    start=time.perf_counter()
    r=model.predict(image, conf=confidence, iou=iou, imgsz=416, device='cpu', verbose=False)[0]
    elapsed=(time.perf_counter()-start)*1000
    output=Image.fromarray(r.plot()[:,:,::-1])
rows=[{'Object':r.names[int(b.cls.item())], 'Confidence':round(float(b.conf.item())*100,2)} for b in r.boxes]
with right:
    st.subheader('Detection result'); st.image(output, use_container_width=True)
metrics=st.columns(3)
metrics[0].metric('Detected objects',len(rows))
metrics[1].metric('Distinct classes',len(set(x['Object'] for x in rows)))
metrics[2].metric('Processing time',f'{elapsed:.0f} ms')
if rows:
    st.subheader('Detection details')
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.write(' · '.join(f'{k}: {v}' for k,v in Counter(x['Object'] for x in rows).items()))
else: st.info('No objects passed the confidence threshold.')
buf=io.BytesIO(); output.save(buf,format='PNG')
st.download_button('Download detection image',buf.getvalue(),file_name='siteguard_detection.png',mime='image/png',type='primary')
