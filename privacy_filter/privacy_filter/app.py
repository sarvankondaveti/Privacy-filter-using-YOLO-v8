import streamlit as st
import os
import shutil
from privacy_filter import PrivacyFilter

os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

st.set_page_config(page_title="PrivacyFilter", layout="centered")
st.title("🔒 PrivacyFilter: Blur Faces in Images & Videos")

input_type = st.radio("Choose input type:", ["Image", "Video"])
uploaded_file = st.file_uploader(f"Upload {input_type.lower()} file", type=["jpg", "jpeg", "png", "mp4"])
known_faces = st.file_uploader("Upload known face images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

model_choice = st.selectbox("Select model quality", ["fast", "optimal", "best"])
model_map = {
    "fast": "models/yolov8n-face.pt",
    "optimal": "models/yolov8m-face.pt",
    "best": "models/yolov8x-face.pt"
}
model_path = model_map[model_choice]

tolerance = st.slider("Face match tolerance", 0.3, 0.9, 0.65)

# Form state
if "processing" not in st.session_state:
    st.session_state.processing = False
if "output_ready" not in st.session_state:
    st.session_state.output_ready = False
if "output_path" not in st.session_state:
    st.session_state.output_path = ""

submit_clicked = st.button(
    "🔧 Submit & Process" if not st.session_state.processing else "🔄 Processing...",
    disabled=st.session_state.processing
)

if submit_clicked and not st.session_state.processing:
    if uploaded_file and known_faces:
        st.session_state.processing = True

        with st.spinner("Processing..."):
            temp_dir = "temp"
            os.makedirs(temp_dir, exist_ok=True)

            input_path = os.path.join(temp_dir, uploaded_file.name)
            with open(input_path, "wb") as f:
                f.write(uploaded_file.read())

            known_folder = os.path.join(temp_dir, "known_faces")
            os.makedirs(known_folder, exist_ok=True)
            for file in known_faces:
                with open(os.path.join(known_folder, file.name), "wb") as f:
                    f.write(file.read())

            output_name = "output.jpg" if input_type == "Image" else "output.mp4"
            output_path = os.path.join(temp_dir, output_name)

            pf = PrivacyFilter(model_path=model_path)
            if input_type == "Image":
                pf.process_photo(input_path, output_path, known_faces_folder=known_folder)
                st.image(output_path, caption="Blurred Image", use_column_width=True)
            else:
                pf.process_video(input_path, output_path, known_faces_folder=known_folder)

            st.session_state.output_path = output_path
            st.session_state.output_ready = True
            st.session_state.processing = False
    else:
        st.warning("Please upload both the input file and known face images.")

# Download only (for both image & video)
if st.session_state.output_ready:
    with open(st.session_state.output_path, "rb") as f:
        file_bytes = f.read()

    mime = "image/jpeg" if st.session_state.output_path.endswith(".jpg") else "video/mp4"
    filename = os.path.basename(st.session_state.output_path)

    st.download_button(
        label=f"⬇️ Download {filename}",
        data=file_bytes,
        file_name=filename,
        mime=mime
    )

# Reset
if st.button("🧹 Clear Temp Files and Reset"):
    shutil.rmtree("temp", ignore_errors=True)
    st.session_state.processing = False
    st.session_state.output_ready = False
    st.session_state.output_path = ""
    st.success("Temporary files cleared. You can submit again.")
