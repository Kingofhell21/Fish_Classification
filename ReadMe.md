🐠 Fish Image Classification with Deep Learning

📋 Project Overview
This project implements a multi-class fish image classification system using various deep learning models. It includes model training, evaluation, and deployment via a Streamlit web application.

🚀 Quick Start
1. Setup Environment
bash
# Clone repository
git clone <repository-url>
cd fish-classification

# Install dependencies
pip install -r requirements.txt

# Setup project structure
python setup_project.py
2. Dataset Structure
text
Dataset/
├── train/           # Training images
├── val/             # Validation images  
└── test/            # Test images
3. Train Models (Fast Mode: 15 epochs, batch size 120)
bash
python main.py
4. Launch Web App
bash
streamlit run app.py
📊 Models Implemented
✅ CNN from Scratch (Custom architecture)

✅ ResNet50 (Transfer Learning)

🎯 Key Features
Training & Evaluation
Data Augmentation: Rotation, zoom, flip transformations

Multiple Architectures: 6 different CNN models

Transfer Learning: Fine-tuned pre-trained models

Comprehensive Metrics: Accuracy, Precision, Recall, F1-score

Visualization: Training history, confusion matrices

Best Model Selection: Automatic selection based on accuracy

Deployment
Streamlit Web App: User-friendly interface

Real-time Prediction: Upload images and get instant results

Confidence Scores: Display top-3 predictions with confidence

Model Comparison: Side-by-side performance visualization

📁 Project Structure
text
fish-classification/
├── main.py              # Main training script
├── app.py              # Streamlit application
├── requirements.txt    # Dependencies
├── models/            # Saved models (.h5 format)
├── results/           # Evaluation results & plots
├── Dataset/          # Image dataset
└── README.md         # Documentation
🔧 Configuration
Image Size: 224×224 pixels

Batch Size: 120 (optimized for speed)

Epochs: 15 (reduced for faster training)

Optimizer: Adam with learning rate scheduling

Augmentation: Rotation, shift, shear, zoom, flip

📈 Results Output
Saved Models: All trained models in .h5 format

Best Model: Automatically selected and saved

Visualizations: Training curves & confusion matrices

Metrics CSV: Detailed performance comparison

Best Model Info: Text file with configuration details

🌐 Deployment Features
Image Upload: Supports JPG, JPEG, PNG formats

Top Predictions: Shows top-3 predicted classes

Confidence Bars: Visual representation of model certainty

Sample Images: Example images for each class

Performance Metrics: Model accuracy and statistics

🛠️ Requirements
Python 3.8+

TensorFlow 2.10+

Streamlit 1.24+

See requirements.txt for complete list

📝 Usage Examples
Training
bash
# Full training (6 models)
python main.py

# Fast training (subset of models)
python train_fast.py
Prediction via Web
bash
# Launch web interface
streamlit run app.py
# Then upload fish images via browser
🎉 Results
The system automatically:

Trains all specified models

Evaluates performance on test set

Selects the best performing model

Generates comprehensive visualizations

Creates deployable web application

📚 Documentation
Complete code with detailed comments

Modular architecture for easy customization

Error handling and validation throughout

Configurable parameters for experimentation

⚡ Performance Optimizations
Batch Size 120: Faster training iterations

15 Epochs: Reduced training time

Early Stopping: Prevents overfitting

Learning Rate Scheduling: Adaptive optimization

Memory Efficient: Plot management and cleanup
