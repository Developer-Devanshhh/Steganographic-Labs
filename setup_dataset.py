import os
import time
import requests
import zipfile
from requests.exceptions import RequestException, ChunkedEncodingError
from tqdm import tqdm

DATASET_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
ZIP_FILE = "tiny-imagenet-200.zip"
EXTRACT_DIR = "."
CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 8
REQUEST_TIMEOUT = 60


def _get_remote_size(session, url):
    try:
        response = session.head(url, allow_redirects=True, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return int(response.headers.get("content-length", 0))
    except RequestException:
        return 0

def download_file(url, target_path):
    print(f"Downloading {url}...")
    session = requests.Session()
    total_size = _get_remote_size(session, url)

    if os.path.exists(target_path) and total_size > 0 and os.path.getsize(target_path) >= total_size:
        print("Existing zip is complete; skipping download.")
        return

    downloaded_size = os.path.getsize(target_path) if os.path.exists(target_path) else 0
    mode = "ab" if downloaded_size > 0 else "wb"

    with tqdm(
        desc=target_path,
        total=total_size if total_size > 0 else None,
        initial=downloaded_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for attempt in range(1, MAX_RETRIES + 1):
            headers = {}
            if downloaded_size > 0:
                headers["Range"] = f"bytes={downloaded_size}-"

            try:
                response = session.get(
                    url,
                    stream=True,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT,
                    allow_redirects=True,
                )
                response.raise_for_status()

                supports_resume = response.status_code == 206
                if downloaded_size > 0 and not supports_resume:
                    # Server ignored the Range request: restart from scratch.
                    downloaded_size = 0
                    mode = "wb"
                    bar.reset(total=total_size if total_size > 0 else None)

                with open(target_path, mode) as file:
                    for data in response.iter_content(chunk_size=CHUNK_SIZE):
                        if not data:
                            continue
                        size = file.write(data)
                        downloaded_size += size
                        bar.update(size)

                if total_size == 0 or downloaded_size >= total_size:
                    break

            except (ChunkedEncodingError, RequestException) as exc:
                if attempt == MAX_RETRIES:
                    raise RuntimeError(
                        f"Failed to download dataset after {MAX_RETRIES} attempts. "
                        f"Last error: {exc}"
                    ) from exc

                wait_seconds = min(2 ** attempt, 30)
                print(f"Download interrupted (attempt {attempt}/{MAX_RETRIES}). Retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)
                mode = "ab" if downloaded_size > 0 else "wb"

    if total_size > 0 and downloaded_size < total_size:
        raise RuntimeError(
            f"Download incomplete: got {downloaded_size} bytes, expected {total_size} bytes."
        )

def extract_zip(zip_path, extract_to):
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

if __name__ == "__main__":
    if not os.path.exists("tiny-imagenet-200"):
        download_file(DATASET_URL, ZIP_FILE)
        if not zipfile.is_zipfile(ZIP_FILE):
            raise RuntimeError("Downloaded file is not a valid ZIP archive. Delete it and retry.")
        extract_zip(ZIP_FILE, EXTRACT_DIR)
        os.remove(ZIP_FILE)
        print("Dataset downloaded and extracted successfully.")
    else:
        print("Dataset already exists.")
