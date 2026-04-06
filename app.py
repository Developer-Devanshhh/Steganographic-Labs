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

def pad_to_multiple(img, target_w, target_h):
    """Pad image with black to reach a multiple-of-64 size."""
    padded = Image.new('RGB', (target_w, target_h), (0, 0, 0))
    padded.paste(img, (0, 0))
    return padded

def split_image_into_chunks(img):
    """Split a PIL image into 64x64 chunks. Image dimensions must be multiples of 64."""
    w, h = img.size
    img_array = np.array(img).astype(np.float32) / 255.0
    chunks = []
    for i in range(0, h, 64):
        for j in range(0, w, 64):
            chunk = img_array[i:i+64, j:j+64, :]
            # Safety: ensure chunk is exactly 64x64 (handles edge rounding)
            if chunk.shape[0] == 64 and chunk.shape[1] == 64:
                chunks.append(chunk)
    return np.array(chunks)

def stitch_image_chunks(chunks, target_w, target_h):
    full_array = np.zeros((target_h, target_w, 3), dtype=np.float32)
    idx = 0
    for i in range(0, target_h, 64):
        for j in range(0, target_w, 64):
            full_array[i:i+64, j:j+64, :] = chunks[idx]
            idx += 1
            
    full_array = np.clip(full_array, 0, 1)
    full_array = (full_array * 255).astype(np.uint8)
    return Image.fromarray(full_array)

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
        
        # Pad both images to the nearest multiple-of-64 size for chunking
        target_w = ((orig_w + 63) // 64) * 64
        target_h = ((orig_h + 63) // 64) * 64
        
        cover_padded = pad_to_multiple(cover_img, target_w, target_h)
        secret_padded = pad_to_multiple(secret_img_resized, target_w, target_h)
        
        cover_chunks = split_image_into_chunks(cover_padded)
        secret_chunks = split_image_into_chunks(secret_padded)
        
        print(f"Cover size: {orig_w}x{orig_h}, Target: {target_w}x{target_h}, Chunks: {len(cover_chunks)}")
        
        # encoder([secret, cover]) -> stego cover image (C')
        hidden_chunks = encoder.predict([secret_chunks, cover_chunks], batch_size=8)

        # Encoder uses sigmoid → output in [0, 1] but may be clustered near 0.5
        # (mismatch with relu-trained weights). Stretch contrast to restore full range.
        h_min = hidden_chunks.min()
        h_max = hidden_chunks.max()
        if h_max > h_min:
            hidden_chunks = (hidden_chunks - h_min) / (h_max - h_min)

        hidden_img_full = stitch_image_chunks(hidden_chunks, target_w, target_h)
        
        hidden_img = hidden_img_full.crop((0, 0, orig_w, orig_h))
        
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
        
        target_w = ((orig_w + 63) // 64) * 64
        target_h = ((orig_h + 63) // 64) * 64
        
        stego_padded = pad_to_multiple(stego_img, target_w, target_h)
        stego_chunks = split_image_into_chunks(stego_padded)
        
        revealed_chunks = decoder.predict(stego_chunks, batch_size=8)

        # Decoder uses tanh activation → output is in [-1, 1]. Map to [0, 1].
        revealed_chunks = (revealed_chunks + 1.0) / 2.0

        # Per-channel contrast stretching to fix color distortion.
        # Global stretching shifts all 3 channels by the same scalar, causing
        # a color cast. Per-channel normalization preserves true colors.
        for c in range(3):
            ch = revealed_chunks[:, :, :, c]
            ch_min, ch_max = ch.min(), ch.max()
            if ch_max > ch_min:
                revealed_chunks[:, :, :, c] = (ch - ch_min) / (ch_max - ch_min)

        revealed_img_full = stitch_image_chunks(revealed_chunks, target_w, target_h)

        # Smooth chunk-boundary seam lines (appear every 64px).
        # We blend a 3px strip at each seam with its neighbours to remove
        # the visible grid without blurring the whole image.
        revealed_arr = np.array(revealed_img_full, dtype=np.float32)
        for row in range(64, target_h, 64):
            if row < target_h:
                revealed_arr[row-1:row+2, :, :] = (
                    revealed_arr[row-2:row+1, :, :] * 0.25 +
                    revealed_arr[row-1:row+2, :, :] * 0.50 +
                    revealed_arr[row:row+3,   :, :] * 0.25
                )
        for col in range(64, target_w, 64):
            if col < target_w:
                revealed_arr[:, col-1:col+2, :] = (
                    revealed_arr[:, col-2:col+1, :] * 0.25 +
                    revealed_arr[:, col-1:col+2, :] * 0.50 +
                    revealed_arr[:, col:col+3,   :] * 0.25
                )
        revealed_arr = np.clip(revealed_arr, 0, 255).astype(np.uint8)
        revealed_img_full = Image.fromarray(revealed_arr)

        revealed_img = revealed_img_full.crop((0, 0, orig_w, orig_h))
        # Final light smooth to feather any remaining seam traces.
        revealed_img = revealed_img.filter(ImageFilter.GaussianBlur(radius=0.6))
        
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
