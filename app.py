import os
from PIL import ImageFilter
import io
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file
from PIL import Image
from model import make_model
import tensorflow as tf

app = Flask(__name__)

IMG_SHAPE = (None, None, 3)
print("Loading model architecture...")
encoder, decoder, autoenc = make_model(IMG_SHAPE)

ENCODER_WEIGHTS = 'encoder_weights.weights.h5'
DECODER_WEIGHTS = 'decoder_weights.weights.h5'
LEGACY_WEIGHTS = 'model_weights.weights.h5'

if os.path.exists(ENCODER_WEIGHTS) and os.path.exists(DECODER_WEIGHTS):
    print("Loading encoder and decoder weights separately...")
    encoder.load_weights(ENCODER_WEIGHTS)
    decoder.load_weights(DECODER_WEIGHTS)
    print("Loaded encoder + decoder weights successfully.")
elif os.path.exists(LEGACY_WEIGHTS):
    print(f"Warning: Using legacy autoencoder weights ({LEGACY_WEIGHTS}).")
    print("  Decoder weights may be stale. Retrain with updated train.py.")
    autoenc.load_weights(LEGACY_WEIGHTS)
else:
    print("Warning: No weight files found. Model will output random noise.")


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/hide', methods=['POST'])
def hide():
    if 'cover' not in request.files or 'secret' not in request.files:
        return jsonify({'error': 'Cover or secret image missing'}), 400
        
    try:
        cover_file = request.files['cover']
        secret_file = request.files['secret']
        
        cover_img = Image.open(cover_file).convert('RGB')
        secret_img = Image.open(secret_file).convert('RGB')
        
        # Use cover image dimensions as the canonical size.
        # Resize secret to cover's size so every chunk has real data from both images.
        orig_w, orig_h = cover_img.size
        secret_img_resized = secret_img.resize((orig_w, orig_h), Image.LANCZOS)
        
        # Convert to numpy arrays, add batch dimension, and normalize to [0, 1]
        cover_array = np.expand_dims(np.array(cover_img).astype(np.float32) / 255.0, axis=0)
        secret_array = np.expand_dims(np.array(secret_img_resized).astype(np.float32) / 255.0, axis=0)
        
        print(f"Cover size: {orig_w}x{orig_h}")
        
        # encoder([secret, cover]) -> stego cover image (C')
        hidden_array = encoder.predict([secret_array, cover_array])

        # Remove batch dimension and map back to [0, 255]
        hidden_array = np.clip(hidden_array[0], 0, 1)
        hidden_array = (hidden_array * 255).astype(np.uint8)
        
        hidden_img = Image.fromarray(hidden_array)
        
        img_io = io.BytesIO()
        hidden_img.save(img_io, 'PNG')
        img_io.seek(0)
        
        hidden_b64 = base64.b64encode(img_io.getvalue()).decode('utf-8')
        return jsonify({'result': f'data:image/png;base64,{hidden_b64}'})
    except Exception as e:
        print(f"Error during hide: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/reveal', methods=['POST'])
def reveal():
    if 'stego' not in request.files:
        return jsonify({'error': 'Stego image missing'}), 400
        
    try:
        stego_file = request.files['stego']
        stego_img = Image.open(stego_file).convert('RGB')
        orig_w, orig_h = stego_img.size
        
        # Convert to numpy array, add batch dimension, and normalize to [0, 1]
        stego_array = np.expand_dims(np.array(stego_img).astype(np.float32) / 255.0, axis=0)
        
        # decoder(stego) -> revealed secret image (S')
        revealed_array = decoder.predict(stego_array)

        # Output is already [0, 1] from sigmoid activation
        # Remove batch dimension and map back to [0, 255]
        revealed_array = np.clip(revealed_array[0], 0, 1)
        revealed_array = (revealed_array * 255).astype(np.uint8)
        
        revealed_img = Image.fromarray(revealed_array)
        
        img_io = io.BytesIO()
        revealed_img.save(img_io, 'PNG')
        img_io.seek(0)
        
        revealed_b64 = base64.b64encode(img_io.getvalue()).decode('utf-8')
        return jsonify({'result': f'data:image/png;base64,{revealed_b64}'})
    except Exception as e:
        print(f"Error during reveal: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
