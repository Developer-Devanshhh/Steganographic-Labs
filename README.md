# Steganographic-Labs 🕵️‍♂️🖼️

**Steganographic-Labs** is a modern, deep learning-powered web application that allows you to seamlessly hide images inside other images (steganography) and reveal them later. It utilizes an advanced Autoencoder Neural Network architecture to encode the "Secret" image inextricably into the "Cover" image, resulting in a single "Stego" image.

## Features ✨
- **Deep Steganography Architecture**: Built with TensorFlow/Keras, utilizing a Preparation, Hiding, and Reveal network structure.
- **Flawless Encoding**: Merges two images so securely that the hidden image relies entirely on the model's weights to be reconstructed.
- **Premium User Interface**: A dynamic, glassmorphism-inspired web interface built from scratch using Vanilla HTML, CSS, and JS. 
- **Lightweight Backend**: A streamlined Flask API (`app.py`) bridging the web UI and the computational heavy-lifting of the deep learning model.

## Technology Stack 🛠️
- **Machine Learning**: TensorFlow, Keras, NumPy, SciPy
- **Backend API**: Python, Flask, Werkzeug
- **Frontend UI**: Vanilla JavaScript, CSS (Custom Glassmorphism Design System), HTML5

## How It Works 🧠
1. **The Encoder (Hide)**: Taking a Cover Image and a Secret Image, a Preparation network pre-processes the Secret image. A Hiding network then merges the prepared Secret image with the Cover image to create a Stego image.
2. **The Decoder (Reveal)**: Given a Stego Image, the Reveal network reconstructs the original Secret image layer by layer.

## How to Run 🚀

### 1. Installation
Clone the repository and install the required dependencies using pip.
```bash
git clone https://github.com/Developer-Devanshhh/Steganographic-Labs.git
cd Steganographic-Labs

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Training Data (Optional)
If you wish to train the model from scratch, you can use the provided dataset setup script to download the Tiny ImageNet dataset.
```bash
python setup_dataset.py
```

### 3. Training the Model (Optional)
Run the training script to re-train the autoencoder architecture.
```bash
python train.py
```

### 4. Running the Web App
Start the Flask backend server to interact with the model via a beautiful web UI.
```bash
python app.py
```
Open your web browser and navigate to: `http://127.0.0.1:5000`

## Author
**Devansh Verma**
