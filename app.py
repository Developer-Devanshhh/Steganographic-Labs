import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file
from PIL import Image
from model import make_model
import tensorflow as tf

app = Flask(__name__)

IMG_SHAPE = (64, 64, 3)
print("Loading model architecture...")
encoder, decoder, autoenc = make_model(IMG_SHAPE)

WEIGHTS_PATH = 'model_weights.weights.h5'
if os.path.exists(WEIGHTS_PATH):
    # Dummy prediction to initialize graph
    print("Loading model weights...")
    autoenc.load_weights(WEIGHTS_PATH)
    print("Loaded model weights successfully.")
else:
    print(f"Warning: {WEIGHTS_PATH} not found. Model will output random noise.")

def process_image(img_file):
    img = Image.open(img_file).convert('RGB')
    img = img.resize((64, 64))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def array_to_image(img_array):
    img_array = img_array[0] # remove batch dim
    img_array = np.clip(img_array, 0, 1)
    img_array = (img_array * 255).astype(np.uint8)
    return Image.fromarray(img_array)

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
        
        cover = process_image(cover_file)
        secret = process_image(secret_file)
        
        hidden = encoder.predict([secret, cover])
        hidden_img = array_to_image(hidden)
        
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
        stego = process_image(stego_file)
        
        revealed = decoder.predict(stego)
        revealed_img = array_to_image(revealed)
        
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
