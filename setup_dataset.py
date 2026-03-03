import os
import requests
import zipfile
from tqdm import tqdm

DATASET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
ZIP_FILE = "tiny-imagenet-200.zip"
EXTRACT_DIR = "."

def download_file(url, target_path):
    print(f"Downloading {url}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(target_path, 'wb') as file, tqdm(
        desc=target_path,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)

def extract_zip(zip_path, extract_to):
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

if __name__ == "__main__":
    if not os.path.exists("tiny-imagenet-200"):
        if not os.path.exists(ZIP_FILE):
            download_file(DATASET_URL, ZIP_FILE)
        extract_zip(ZIP_FILE, EXTRACT_DIR)
        os.remove(ZIP_FILE)
        print("Dataset downloaded and extracted successfully.")
    else:
        print("Dataset already exists.")
