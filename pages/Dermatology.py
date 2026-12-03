"""CareSphere skin-image screening, designed for mobile uploads."""
import hashlib
import html
import io
import logging
import streamlit as st
from PIL import Image, UnidentifiedImageError
from dermatology.inference import MAX_BYTES, SkinClassifier, prepare_image

st.set_page_config(page_title="CareSphere Dermatology", page_icon="✚", layout="centered", initial_sidebar_state="collapsed")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html,body,[class*="css"] {font-family:'DM Sans',sans-serif; color-scheme:light;}
.stApp {background:#f4fdfb;color:#1a2e2a;}
.main .block-container,[data-testid="stMainBlockContainer"] {max-width:680px;padding:1rem 1rem 2rem!important;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"],[data-testid="stDecoration"],[data-testid="stSidebarNav"],
[data-testid="stAppCreatorAvatar"],[class*="viewerBadge"] {display:none!important;}
[data-testid="stHeader"] {background:transparent;}
.skin-hero {padding:22px;border-radius:24px;background:linear-gradient(125deg,#008f77,#00b798);color:white;margin:10px 0 22px;}
.skin-kicker {font-size:11px;font-weight:700;letter-spacing:.08em;opacity:.82;text-transform:uppercase;}
.skin-hero h1 {font-size:26px;line-height:1.2;letter-spacing:-.035em;color:white;margin:9px 0; padding:0;font-weight:700;}
.skin-hero p {font-size:14px;line-height:1.5;margin:0;max-width:420px;color:#e8fff8;}
.skin-step {font-size:11px;color:#008f77;font-weight:700;margin:0 0 6px;letter-spacing:.05em;}
.skin-heading {font-size:18px;font-weight:700;margin-bottom:6px;}
.skin-hint {font-size:12px;color:#4a7a6d;line-height:1.5;margin-bottom:14px;}
[data-testid="stFileUploader"] {background:white;border:1px solid #b2e8df;border-radius:18px;padding:5px;}
[data-testid="stFileUploaderDropzone"] {background:#f5fcf9;border-radius:14px;}
[data-testid="stFileUploaderDropzoneInstructions"] span {font-size:13px;}
.stButton>button {border-radius:14px;min-height:46px;font-weight:600;}
.stButton>button[kind="primary"] {background:#008f77;color:white;border:0;}
.stButton>button[kind="primary"]:hover {background:#007a65;color:white;}
[data-testid="stImage"] img {border-radius:16px;max-height:240px;object-fit:contain;}
.skin-note {font-size:11px;text-align:center;line-height:1.5;color:#6a867c;margin-top:16px;}
.skin-result {background:white;border:1px solid #b2e8df;border-left:4px solid #00c9a7;border-radius:18px;padding:18px;margin:12px 0;}
.skin-result h2 {font-size:24px;color:#1a2e2a;margin:6px 0;padding:0;}
.skin-result p {font-size:13px;color:#4a7a6d;margin:4px 0;}
@media(max-height:650px) {.skin-hero{padding:16px;margin-bottom:16px}.skin-hero h1{font-size:23px}}
</style>
<section class="skin-hero">
  <div class="skin-kicker">CareSphere · Dermatology</div>
  <h1>A little clarity for your skin</h1>
  <p>Upload a skin photo to see which condition your image most resembles.</p>
</section>
<div class="skin-step">01 / ADD A PHOTO</div>
<div class="skin-heading">Let’s take a closer look</div>
<div class="skin-hint">Use a clear, well-lit close-up without filters.</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def classifier():
    return SkinClassifier()


upload = st.file_uploader("Choose a skin photo", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
if upload is not None:
    try:
        if upload.size > MAX_BYTES:
            raise ValueError("Please choose a photo smaller than 15 MB.")
        data = upload.getvalue()
        fingerprint = hashlib.sha256(data).hexdigest()
        if st.session_state.get("skin_photo") != fingerprint:
            st.session_state.skin_photo = fingerprint
            st.session_state.pop("skin_result", None)
        with Image.open(io.BytesIO(data)) as image:
            preview, batch = prepare_image(image)
        preview.thumbnail((640, 480))
        st.image(preview, caption=upload.name, use_container_width=True)
        if st.button("Analyze skin photo", type="primary", use_container_width=True):
            try:
                with st.spinner("Looking at your photo..."):
                    st.session_state.skin_result = classifier().predict(batch)
            except Exception:
                logging.getLogger(__name__).exception("Skin inference failed")
                st.error("We couldn’t analyze this photo. Please try again.")
        if "skin_result" in st.session_state:
            result = st.session_state.skin_result
            st.markdown(f"""<div class="skin-result">
            <div class="skin-step">02 / MODEL RESULT</div>
            <h2>{html.escape(result['label'])}</h2>
            <p>Model confidence: {result['score']:.1%}</p>
            <p>This is an image match, not a confirmed diagnosis.</p></div>""", unsafe_allow_html=True)
            if result["score"] < .70:
                st.warning("This match is uncertain. A clearer photo may help, but a dermatologist should assess it.")
            st.caption("Ask a dermatologist to examine the area and confirm the cause. Model confidence is not the probability that you have this condition.")
    except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        st.session_state.pop("skin_result", None)
        st.error(str(error) if isinstance(error, ValueError) else "That photo could not be opened. Please choose a JPG, PNG or WebP image.")
else:
    st.session_state.pop("skin_result", None)

st.markdown('<div class="skin-note">Screens for Acne, Carcinoma, Eczema, Keratosis, Milia and Rosacea.<br>Screening support only. Photos are processed for this session and are not saved to disk.</div>', unsafe_allow_html=True)
