# ========== GLOBAL WARNING CLEANUP ==========
import os
import warnings

# Hide Python warnings
warnings.filterwarnings("ignore")

# Hide TensorFlow logs (0 = show all, 1 = hide INFO, 2 = hide INFO+WARNING, 3 = hide all)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Disable oneDNN warning spam (optional; keeps performance same)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Prevent TensorFlow from showing deprecated warnings
os.environ['TF_USE_DEPRECATED'] = '0'

# Avoid noisy absl logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import os
import time

# Set page configuration
st.set_page_config(
    page_title="UltraFast Fish Classifier",
    page_icon="🐟",
    layout="wide"
)

# Session state initialization (ensure keys exist before use)
if 'prediction_results' not in st.session_state:
    st.session_state.prediction_results = None
if 'processed_image' not in st.session_state:
    st.session_state.processed_image = None

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #546E7A;
        margin-bottom: 1rem;
    }
    .prediction-box {
        background-color: #E3F2FD;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1E88E5;
        margin: 1rem 0;
    }
    .confidence-bar {
        height: 20px;
        background-color: #E0E0E0;
        border-radius: 10px;
        margin: 5px 0;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #64B5F6, #1E88E5);
        text-align: right;
        padding-right: 10px;
        color: white;
        font-weight: bold;
        line-height: 20px;
    }
    .upload-box {
        border: 2px dashed #90CAF9;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# App title
st.markdown('<h1 class="main-header">🐟 UltraFast Fish Classification System</h1>', unsafe_allow_html=True)
st.markdown("""
    Upload an image of a fish, and our optimized deep learning model will predict its species 
    with confidence scores in seconds. This system uses an ultra-fast training approach for 
    quick and accurate predictions.
    """)

# Sidebar for configuration
with st.sidebar:
    st.markdown('<h2 class="sub-header">⚙️ Configuration</h2>', unsafe_allow_html=True)

    # Model selection
    model_options = {
        "MobileNetV2 (Fast & Accurate)": "mobilenetv2.h5",
        "Simple CNN (Fastest)": "simple_cnn.h5",
        "Best Overall Model": "best_model_fast.h5"
    }

    selected_model_name = st.selectbox(
        "Select Model:",
        options=list(model_options.keys()),
        help="Choose the model for prediction"
    )

    # Confidence threshold
    confidence_threshold = st.slider(
        "Confidence Threshold:",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Minimum confidence score to display prediction"
    )

    # Show top N predictions
    top_n = st.slider(
        "Show Top Predictions:",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of top predictions to display"
    )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("""
    This application uses models trained with the `train_ultrafast.py` approach:
    - Optimized for speed and efficiency
    - Mixed precision training
    - Reduced image size for faster inference
    - Transfer learning with MobileNetV2
    """)


# Load class names (adjust based on your dataset)
@st.cache_data
def load_class_names():
    """Load class names from dataset directory"""
    try:
        class_path = "data/train"
        if os.path.exists(class_path):
            CLASS_NAMES = sorted([d for d in os.listdir(class_path) if os.path.isdir(os.path.join(class_path, d))])
            return CLASS_NAMES
        else:
            # Fallback to common fish species if dataset not found
            return ["Bass", "Catfish", "Cod", "Flounder", "Grouper",
                    "Mackerel", "Salmon", "Snapper", "Swordfish", "Trout"]
    except:
        return [f"Class_{i}" for i in range(10)]


CLASS_NAMES = load_class_names()


# Cache model loading for performance
@st.cache_resource
def load_model(model_name):
    """Load the selected model with caching"""
    import traceback
    import h5py

    @st.cache_resource
    def load_model(model_name):
        """
        Robust model loader with multiple fallbacks:
          - tries the configured filename
          - tries several alternative paths
          - tries loading with compile=False
          - if .h5 is present, attempts to inspect HDF5 attributes for quick diagnostics
        """
        # map user-friendly name -> file on disk (keep in sync with model_options)
        model_file = {
            "MobileNetV2 (Fast & Accurate)": "mobilenetv2.h5",
            "Simple CNN (Fastest)": "simple_cnn.h5",
            "Best Overall Model": "best_model_fast.h5"
        }[model_name]

        possible_paths = [
            model_file,
            os.path.join("models", model_file),
            os.path.join("..", model_file),
            model_file.lower().replace(" ", "_"),
            model_file.replace(".h5", ""),  # maybe a SavedModel dir
        ]

        # remove duplicates and nones
        possible_paths = [p for i, p in enumerate(possible_paths) if p and p not in possible_paths[:i]]

        last_exc = None
        start_time = time.time()
        with st.spinner(f"Loading {model_name}..."):
            for path in possible_paths:
                try:
                    if not os.path.exists(path):
                        continue

                    # Quick HDF5 inspection (helpful for 'Invalid dtype' style errors)
                    if path.endswith(".h5"):
                        try:
                            with h5py.File(path, "r") as f:
                                # show top-level keys for debugging
                                keys = list(f.keys())
                                st.sidebar.info(f"Found HDF5 keys: {keys}")
                        except Exception as inspect_e:
                            # non-fatal - keep going to actual load attempt
                            st.sidebar.warning(f"HDF5 inspect failed: {inspect_e}")

                    # Primary attempt: load with compile=False (safer for different optimizer metadata)
                    model = None
                    try:
                        model = keras.models.load_model(path, compile=False)
                    except Exception as e_compile_false:
                        # second attempt: try without compile flag (older TF/Keras)
                        try:
                            model = keras.models.load_model(path)
                        except Exception as e_plain:
                            # store last exc and continue trying other paths
                            last_exc = e_plain
                            raise e_plain

                    load_time = time.time() - start_time
                    st.sidebar.success(f"Model loaded from '{path}' in {load_time:.2f}s")
                    return model

                except Exception as e:
                    # show compact trace for faster triage
                    tb = traceback.format_exc()
                    st.sidebar.error(f"Failed loading '{path}': {str(e)}")
                    # for debugging, write the full traceback to the sidebar (helpful when developing)
                    st.sidebar.text_area(f"Traceback for {path}", tb, height=200)

            # if we reached here no path worked
            if last_exc is not None:
                st.sidebar.error(f"All load attempts failed. Last error: {str(last_exc)}")
            else:
                st.sidebar.error(f"Model file '{model_file}' not found in any expected path.")
            return None


# Load the selected model
model = load_model(selected_model_name)


# Image preprocessing function
def preprocess_image(image, target_size=(128, 128)):
    """
    Preprocess image for the ultra-fast model
    Compatible with train_ultrafast.py preprocessing
    """
    # Resize image
    image = image.resize(target_size)

    # Convert to array
    img_array = np.array(image)

    # Handle grayscale images
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)

    # Normalize to [0, 1]
    img_array = img_array.astype(np.float32) / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# Helper to extract inference time (ms) from result dict-like object
def extract_inference_ms(results_obj):
    """
    Accepts the results object (expected dict returned by predict_fish_species)
    and tries to return inference time in milliseconds (float). Returns None if not found.
    """
    if results_obj is None:
        return None
    # If it's a dict with key 'inference_time' or 'time' or similar
    if isinstance(results_obj, dict):
        for key in ("inference_time", "time", "latency", "elapsed", "duration"):
            if key in results_obj and isinstance(results_obj[key], (int, float)):
                # predict_fish_species stores seconds; return ms
                return float(results_obj[key]) * 1000.0
        # Last resort: any numeric value
        for v in results_obj.values():
            if isinstance(v, (int, float)):
                return float(v) * 1000.0
    # If someone accidentally stored a tuple/list (old code), try the numeric entries
    if isinstance(results_obj, (list, tuple)):
        for item in results_obj:
            if isinstance(item, (int, float)):
                return float(item) * 1000.0
    if isinstance(results_obj, (int, float)):
        return float(results_obj) * 1000.0
    return None


# Prediction function
def predict_fish_species(model, image_array, class_names, top_n=3):
    """Make prediction and return top N results as a dictionary"""
    if model is None:
        return None

    try:
        # Make prediction
        start_time = time.time()
        predictions = model.predict(image_array, verbose=0)
        inference_time = time.time() - start_time

        # Ensure predictions shape is correct
        if predictions is None or len(predictions.shape) == 0:
            return None

        # Get top N predictions
        top_indices = np.argsort(predictions[0])[-top_n:][::-1]
        top_classes = [class_names[i] for i in top_indices]
        top_confidences = [float(predictions[0][i]) for i in top_indices]

        # Get all predictions for detailed view
        all_predictions = []
        for idx, (cls, conf) in enumerate(zip(class_names, predictions[0])):
            all_predictions.append({
                "class": cls,
                "confidence": float(conf),
                "rank": idx
            })

        # Sort all predictions by confidence
        all_predictions.sort(key=lambda x: x["confidence"], reverse=True)

        return {
            "top_predictions": list(zip(top_classes, top_confidences)),
            "all_predictions": all_predictions,
            "inference_time": inference_time,
            "predicted_class": top_classes[0] if len(top_classes) > 0 else None,
            "confidence": top_confidences[0] if len(top_confidences) > 0 else 0.0
        }

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None


# Main application layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<h2 class="sub-header">📤 Upload Fish Image</h2>', unsafe_allow_html=True)

    # File uploader with custom styling
    st.markdown('<div class="upload-box">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        " ",
        type=['jpg', 'jpeg', 'png', 'bmp', 'gif'],
        help="Upload an image of a fish (JPEG, PNG, BMP, GIF)",
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Display uploaded image
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width="stretch")



            # Display image info
            st.info(f"**Image Details:** {image.size[0]}×{image.size[1]} pixels, {uploaded_file.type}")

            # Preprocess button
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("Processing image..."):
                    # Preprocess image
                    processed_image = preprocess_image(image)

                    # Make prediction
                    results = predict_fish_species(model, processed_image, CLASS_NAMES, top_n)

                    if results:
                        # Store results in session state
                        st.session_state.prediction_results = results
                        st.session_state.processed_image = processed_image
                        st.rerun()

        except Exception as e:
            st.error(f"Error loading image: {str(e)}")

with col2:
    st.markdown('<h2 class="sub-header">📊 Prediction Results</h2>', unsafe_allow_html=True)

    # Display prediction results if available
    if st.session_state.prediction_results:
        results = st.session_state.prediction_results

        # Display inference time (robust against different result shapes)
        inference_ms = extract_inference_ms(results)
        if inference_ms is not None:
            st.caption(f"⚡ Inference time: {inference_ms:.1f} ms")
        else:
            st.caption("⚡ Inference time: N/A")

        # Main prediction card
        st.markdown('<div class="prediction-box">', unsafe_allow_html=True)

        # Check if confidence meets threshold
        conf = results.get('confidence', 0.0) if isinstance(results, dict) else 0.0
        pred_class = results.get('predicted_class', "Unknown") if isinstance(results, dict) else "Unknown"

        if conf >= confidence_threshold:
            st.markdown(f"### 🎯 **{pred_class}**")
            st.metric("Confidence", f"{conf:.2%}")
        else:
            st.warning(f"⚠️ Low confidence: {conf:.2%} (below {confidence_threshold:.0%} threshold)")
            st.markdown(f"### 🎯 **{pred_class}**")

        st.markdown('</div>', unsafe_allow_html=True)

        # Top predictions with confidence bars
        st.markdown(f"**Top {top_n} Predictions:**")
        for class_name, confidence in results.get('top_predictions', [])[:top_n]:
            # Create confidence bar
            percentage = confidence * 100
            st.markdown(f"**{class_name}**")
            st.markdown(f"""
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: {percentage}%; min-width: 40px;">
                        {percentage:.1f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)

        # Detailed predictions expander
        with st.expander("📈 View Detailed Predictions", expanded=False):
            # Create dataframe for all predictions
            import pandas as pd

            pred_df = pd.DataFrame(results.get('all_predictions', []))
            if not pred_df.empty:
                pred_df['confidence'] = pred_df['confidence'].apply(lambda x: f"{x:.2%}")
                pred_df = pred_df[['class', 'confidence']].head(10)
            else:
                pred_df = pd.DataFrame(columns=['class', 'confidence'])

            st.dataframe(
                pred_df,
                column_config={
                    "class": "Fish Species",
                    "confidence": "Confidence"
                },
                hide_index=True,
                use_container_width=True
            )

            # Download predictions as CSV
            csv = pred_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions (CSV)",
                data=csv,
                file_name="fish_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

        # Model information
        with st.expander("🤖 Model Information", expanded=False):
            if model:
                st.write(f"**Model:** {selected_model_name}")
                # Guard access to input_shape (some models may not have the attribute)
                try:
                    st.write(f"**Input Shape:** {model.input_shape}")
                except Exception:
                    st.write("**Input Shape:** Not available")
                st.write(f"**Number of Classes:** {len(CLASS_NAMES)}")
                st.write(f"**Classes Available:** {', '.join(CLASS_NAMES[:5])}..." if len(
                    CLASS_NAMES) > 5 else f"**Classes:** {', '.join(CLASS_NAMES)}")
    else:
        # Placeholder before prediction
        st.info("👈 Upload a fish image and click 'Analyze Image' to see predictions here.")
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #999;">
            <h3>📤 Upload an Image</h3>
            <p>Predictions will appear here after analysis</p>
        </div>
        """, unsafe_allow_html=True)

# Batch prediction section
st.markdown("---")
st.markdown('<h2 class="sub-header">📦 Batch Prediction</h2>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Upload multiple fish images for batch prediction:",
    type=['jpg', 'jpeg', 'png'],
    accept_multiple_files=True,
    help="Select multiple images for batch processing"
)

if uploaded_files and len(uploaded_files) > 0:
    if st.button(f"🔍 Analyze {len(uploaded_files)} Images", type="secondary"):
        results = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing image {i + 1} of {len(uploaded_files)}...")

            try:
                image = Image.open(uploaded_file)
                processed_image = preprocess_image(image)

                if model:
                    prediction = predict_fish_species(model, processed_image, CLASS_NAMES, 1)
                    if prediction:
                        results.append({
                            "filename": uploaded_file.name,
                            "prediction": prediction.get('predicted_class', 'Unknown'),
                            "confidence": prediction.get('confidence', 0.0)
                        })
                    else:
                        results.append({
                            "filename": uploaded_file.name,
                            "prediction": "Error",
                            "confidence": 0.0,
                            "error": "Prediction returned None"
                        })

            except Exception as e:
                results.append({
                    "filename": uploaded_file.name,
                    "prediction": "Error",
                    "confidence": 0.0,
                    "error": str(e)
                })

            progress_bar.progress((i + 1) / len(uploaded_files))

        status_text.text("✓ Processing complete!")

        # Display batch results
        if results:
            import pandas as pd

            batch_df = pd.DataFrame(results)
            st.dataframe(
                batch_df,
                column_config={
                    "filename": "Filename",
                    "prediction": "Prediction",
                },
                hide_index=True,
                use_container_width=True
            )

            # Summary statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Images", len(results))
            with col2:
                avg_confidence = batch_df['confidence'].mean() * 100 if not batch_df['confidence'].isnull().all() else 0.0
                st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
            with col3:
                successful = len([r for r in results if r['prediction'] != 'Error'])
                st.metric("Successful", successful)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>UltraFast Fish Classification System | Built with Streamlit & TensorFlow</p>
        <p>Model trained using <code>train_ultrafast.py</code> optimized approach</p>
    </div>
    """,
    unsafe_allow_html=True
)
