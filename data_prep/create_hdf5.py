"""Download the classified crops of a Labelbox export and write images, labels/class and labels/wsi to HDF5.

    python data_prep/create_hdf5.py --export export.ndjson --size 224 --out data/images_224_new.hdf5

The meta/ groups are added afterwards by derive_metadata.py --write-meta.
"""
import argparse
import json
import os
import numpy as np
from PIL import Image
import requests
from io import BytesIO
from tqdm import tqdm
import h5py
from torchvision import transforms
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import queue
import threading
import time
import signal
import sys

# ----------------------------- Configuration -----------------------------

# Set from the command line (bottom of the file)
NDJSON_FILE_PATH = None   # Labelbox export with image URLs and labels
DESIRED_SIZE = 224        # output image size (square)
HDF5_OUTPUT_PATH = None

# Number of parallel threads for downloading images
MAX_WORKERS = 16

# Maximum size of the download queue
QUEUE_MAXSIZE = 1000

# Write batch size (number of images per write), equal to the HDF5 chunk size
WRITE_BATCH_SIZE = 128

# HDF5 chunk size (number of images per chunk)
# Set to 128, as recommended to match common training access patterns.
HDF5_CHUNK_SIZE = 128  

# Logging configuration
LOG_FILE = 'image_download_errors.log'
DOWNLOAD_LOG_FILE = 'image_download_success.log'
DEBUG_LOG_FILE = 'debug.log'

# Sentinel value to indicate completion
SENTINEL = None

# ----------------------------- Logging Setup -----------------------------

download_logger = logging.getLogger('download_logger')  # successful downloads
debug_logger = logging.getLogger('debug_logger')


def setup_logging():
    """Open the three log files (in the working directory). Called from main(), so importing creates no files."""
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    logging.basicConfig(
        level=logging.ERROR,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )
    for logger, path, level in ((download_logger, DOWNLOAD_LOG_FILE, logging.INFO),
                                (debug_logger, DEBUG_LOG_FILE, logging.DEBUG)):
        logger.setLevel(level)
        handler = logging.FileHandler(path)
        handler.setFormatter(fmt)
        logger.addHandler(handler)

# ----------------------------- Thread-local Requests Session -----------------------------
# Using a per-thread session for connection pooling to speed up HTTP requests.
thread_local = threading.local()

def get_session():
    if not hasattr(thread_local, "session"):
        thread_local.session = requests.Session()
    return thread_local.session

# ----------------------------- Helper Functions -----------------------------

def read_ndjson_as_list(file_path):
    """
    Reads an NDJSON file and returns a list of JSON objects.
    Handles invalid UTF-8 characters safely.
    """
    records = []
    replaced_count = 0
    with open(file_path, 'r', encoding='utf-8', errors='replace') as file:
        for line_num, line in enumerate(file, 1):
            if "�" in line:
                replaced_count += 1
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                logging.error(f"Line {line_num}: JSON decode error: {e}")
    if replaced_count > 0:
        logging.warning(f"{replaced_count} lines contained invalid characters and were replaced.")
    return records


def download_and_process_image(idx, img_url, transform, q, all_label_tuples):
    """
    Downloads an image from a URL, applies transformations, and puts the result into a queue.
    If an error occurs, puts a zero-filled array.
    """
    try:
        session = get_session()
        response = session.get(img_url, timeout=10)
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx and 5xx)
        img = Image.open(BytesIO(response.content)).convert('RGB')  # Ensure 3 channels
        img = transform(img)
        img_array = img.numpy().transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
        img_array = np.clip(img_array * 255, 0, 255).astype('uint8')  # Convert to uint8
        ##################download_logger.info(f"Successfully processed image {idx}")
    except requests.exceptions.RequestException as e:
        logging.error(f"Request error for image {idx} from {img_url}: {e}")
        img_array = np.zeros((DESIRED_SIZE, DESIRED_SIZE, 3), dtype='uint8')
    except Exception as e:
        logging.error(f"Processing error for image {idx} from {img_url}: {e}")
        img_array = np.zeros((DESIRED_SIZE, DESIRED_SIZE, 3), dtype='uint8')
    
    # Put the result into the queue
    # Block until the writer thread has dequeued something
    # grab the 4-tuple for this image
    label_tuple = all_label_tuples[idx]
    q.put((idx, img_array, label_tuple))

# ----------------------------- Writer Function -----------------------------

def writer_thread_func(hdf5_file, q, total_images, lock, write_batch_size=100):
    """
    Continuously reads from the queue and writes to the HDF5 file in batches.
    """
    batch = []
    try:
        with tqdm(total=total_images, desc='Writing to HDF5', unit='image') as pbar:
            while True:
                try:
                    item = q.get(timeout=30)  # Timeout to prevent indefinite blocking
                except queue.Empty:
                    logging.error("Queue is empty before all images were processed.")
                    break
                
                if item is SENTINEL:
                    debug_logger.debug("Received sentinel. Finalizing writer thread.")
                    q.task_done()  # Mark sentinel as processed.
                    break
                
                idx, img_array, label_tuple = item
                # unpack the 4-tuple so each batch entry is length-6
                cl, ws, st, sc = label_tuple
                batch.append((idx, img_array, cl, ws, st, sc))
                q.task_done()
                #############debug_logger.debug(f"Dequeued image {idx}")

                if len(batch) >= write_batch_size:
                    try:
                        # Sort the batch based on indices to ensure increasing order
                        batch = sorted(batch, key=lambda x: x[0])
                        idxs, imgs, cls, ws, st, sc = zip(*batch)
                        with lock:
                            hdf5_file['images'][list(idxs)] = np.stack(imgs)
                            grp = hdf5_file['labels']
                            grp['class'][list(idxs)]   = np.array(cls, dtype='int64')
                            grp['wsi'][list(idxs)]     = np.array(ws, dtype='int64')
                            grp['stain'][list(idxs)]   = np.array(st, dtype='int64')
                            grp['scanner'][list(idxs)] = np.array(sc, dtype='int64')
                        pbar.update(len(batch))
                        batch = []
                    except Exception as e:
                        logging.error(f"Error writing batch to HDF5: {e}")

            # Write any remaining images in the batch
            if batch:
                try:
                    batch = sorted(batch, key=lambda x: x[0])
                    idxs, imgs, cls, ws, st, sc = zip(*batch)
                    with lock:
                        hdf5_file['images'][list(idxs)] = np.stack(imgs)
                        grp = hdf5_file['labels']
                        grp['class'][list(idxs)]   = np.array(cls, dtype='int64')
                        grp['wsi'][list(idxs)]     = np.array(ws,  dtype='int64')
                        grp['stain'][list(idxs)]   = np.array(st,  dtype='int64')
                        grp['scanner'][list(idxs)] = np.array(sc,  dtype='int64')
                    debug_logger.debug(f"Wrote final batch of {len(batch)} images to HDF5")
                    pbar.update(len(batch))
                except Exception as e:
                    logging.error(f"Error writing final batch to HDF5: {e}")
    except Exception as e:
        logging.error(f"Unexpected error in writer thread: {e}")

# ----------------------------- Signal Handling -----------------------------

def signal_handler(sig, frame):
    print("\nGracefully shutting down...")
    sys.exit(0)

# ----------------------------- Main Script -----------------------------

def main():
    setup_logging()
    # Register the signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # ------------------------- Define Transformations -------------------------
    # Define the preprocessing transformations: Resize and Tensor conversion
    preprocess_transform = transforms.Compose([
        transforms.Resize((DESIRED_SIZE, DESIRED_SIZE)),
        transforms.ToTensor(),
        # Normalization is deferred to the training pipeline
    ])

    # ------------------------- Read and Parse NDJSON -------------------------
    print("Reading NDJSON file...")
    data = read_ndjson_as_list(NDJSON_FILE_PATH)
    print(f"Total records found: {len(data)}")

    # Initialize lists to store image URLs and labels
    img_urls = []
    labels = []
    wsi_pre = []
    scanner = []
    stain = []

    # Parse the NDJSON records
    print("Parsing records to extract image URLs and labels...")
    for i, record in enumerate(data):
        try:
            project = record['projects']['cl2g9y96l00yc0z7pauqha415']
            classifications = project['labels'][0]['annotations']['classifications']
            external_id = record.get('data_row', {}).get('external_id', '')

            if not classifications:
                continue

            classification = classifications[0]['radio_answer']['name']

            if classification == 'Indeterminate':
                continue

            img_url = record['data_row']['row_data']
            if not img_url:
                continue

            img_urls.append(img_url)

            if classification == 'No Proliferation':
                labels.append(0)
            elif classification == 'Proliferation':
                labels.append(1)
            else:
                # Handle unexpected classification labels
                labels.append(-1)
                logging.error(f"Unexpected classification label for record {i}: {classification}")
                
            if '_Glomerulus' in external_id:
                wsi_pre.append(external_id.split('_Glomerulus')[0])
            elif '_None' in external_id:
                wsi_pre.append(external_id.split('_None')[0])
            else:
                # Handle unexpected classification labels
                wsi_pre.append(-1)
                logging.error(f"Unexpected classification label for record {i}: {external_id}")
                
            # 1) Build an index of first-seen labels
            mapping = {}
            next_code = 0
            for lbl in wsi_pre:
                if lbl not in mapping:
                    mapping[lbl] = next_code
                    next_code += 1
            
            # 2) Translate the list
            wsi = [mapping[lbl] for lbl in wsi_pre]
                
                
            if external_id.startswith('CHANG'):
                scanner.append(2)
            elif external_id.startswith('KAMBHAM'):
                scanner.append(1)
            elif external_id.startswith('NC'):
                scanner.append(0)
            elif external_id.startswith('C'):
                scanner.append(0)
            else:
                # Handle unexpected classification labels
                scanner.append(-1)
                logging.error(f"Unexpected classification label for record {i}: {external_id}")
                
            t = external_id.lower()
            # Use the correct method name, passing 'NC' as the prefix
            if 'pas' in t:
                stain.append(0)
            elif 'he' in t:
                stain.append(1)
            elif any(kw in t for kw in ["jones", "ms"]):
                stain.append(2)
            elif any(kw in t for kw in ["evg", "tri", "masg", "mge"]):
                stain.append(3)
            else:
                # Handle unexpected classification labels
                stain.append(-1)
                logging.error(f"Unexpected classification label for record {i}: {external_id}")

        except KeyError as e:
            logging.error(f"Record {i}: Missing key {e}")
        except Exception as e:
            logging.error(f"Record {i}: Unexpected error: {e}")

    # build a single list of per-image tuples
    all_label_tuples = list(zip(labels, wsi, stain, scanner))
    
    total_images = len(img_urls)
    print(f"Total valid images to process: {total_images}")
    print(f"Total labels: {len(labels)}")
    print(f"Total wsi: {len(wsi)}")
    print(f"Total scanner: {len(scanner)}")
    print(f"Total stain: {len(stain)}")
    assert len(img_urls) == len(labels), "Number of image URLs and labels do not match."
    assert len(all_label_tuples) == total_images, "Label tuple length mismatch"

    if total_images == 0:
        print("No valid images to process. Exiting.")
        return

    # ------------------------- Optional: Filter Out Invalid Labels -------------------------
    invalid_labels = labels.count(-1)
    if invalid_labels > 0:
        print(f"Total images with unexpected labels: {invalid_labels}")
        print("Filtering out images with invalid labels.")
        valid_indices = [i for i, label in enumerate(labels) if label != -1]
        img_urls = [img_urls[i] for i in valid_indices]
        labels = [labels[i] for i in valid_indices]
        total_images = len(img_urls)
        print(f"Total valid images after filtering: {total_images}")
        print(f"Total labels after filtering: {len(labels)}")

    # ------------------------- Initialize HDF5 File -------------------------
    print(f"Creating HDF5 file at {HDF5_OUTPUT_PATH}...")
    try:
        with h5py.File(HDF5_OUTPUT_PATH, 'w') as hdf5_file:
            

            # Create datasets with optimized settings:
            # - lzf compression for fast (de)compression.
            # - Chunk sizes aligned with common access patterns.
            images_dataset = hdf5_file.create_dataset(
                'images',
                shape=(total_images, DESIRED_SIZE, DESIRED_SIZE, 3),  # (H, W, C)
                dtype='uint8',  # Use uint8 to reduce data size
                compression='lzf',
                chunks=(HDF5_CHUNK_SIZE, DESIRED_SIZE, DESIRED_SIZE, 3)
            )
            
            # group all your label-heads under /labels
            labels_grp = hdf5_file.require_group('labels')

            # now create your *singular* datasets
            labels_grp.create_dataset('class',   shape=(total_images,), dtype='int64', compression='lzf', chunks=(HDF5_CHUNK_SIZE,))
            labels_grp.create_dataset('wsi',     shape=(total_images,), dtype='int64', compression='lzf', chunks=(HDF5_CHUNK_SIZE,))
            labels_grp.create_dataset('stain',   shape=(total_images,), dtype='int64', compression='lzf', chunks=(HDF5_CHUNK_SIZE,))
            labels_grp.create_dataset('scanner', shape=(total_images,), dtype='int64', compression='lzf', chunks=(HDF5_CHUNK_SIZE,))
                        

            # ------------------------- Setup Queue and Writer Thread -------------------------
            q = queue.Queue(maxsize=QUEUE_MAXSIZE)
            hdf5_lock = threading.Lock()  # Initialize the lock
            writer_thread = threading.Thread(
                 target=writer_thread_func, 
                 args=(hdf5_file, q, total_images, hdf5_lock, WRITE_BATCH_SIZE),
                 daemon=True
            )
            writer_thread.start()

            # Start a monitor thread to log writer thread status
            def monitor_writer():
                while writer_thread.is_alive():
                    debug_logger.debug("Writer thread is running.")
                    time.sleep(30)  # Log every 30 seconds

            monitor_thread = threading.Thread(target=monitor_writer, daemon=True)
            monitor_thread.start()

            # ------------------------- Download and Process Images -------------------------
            print("Starting image download and processing...")
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = [
                    executor.submit(download_and_process_image, idx, url, preprocess_transform, q, all_label_tuples)
                    for idx, url in enumerate(img_urls)
                ]
                # Monitor the downloading progress
                for _ in tqdm(as_completed(futures), total=total_images, desc='Downloading Images', unit='image'):
                    pass  # Progress is handled by the writer thread's tqdm

            # After all downloads are submitted, put a sentinel to signal the writer thread to finish
            q.put(SENTINEL)

            # Wait until all items in the queue have been processed
            q.join()

            # Wait for the writer thread to finish
            writer_thread.join()

    except Exception as e:
        logging.error(f"Failed to create or write to HDF5 file: {e}")
        print(f"Failed to create or write to HDF5 file: {e}")
        return

    print(f"HDF5 file saved successfully at {HDF5_OUTPUT_PATH}.")

    # ------------------------- Summary -------------------------
    print("HDF5 creation completed successfully.")
    print(f"Check {DOWNLOAD_LOG_FILE} for successfully downloaded images.")
    print(f"Check {LOG_FILE} for any download or processing errors.")
    print(f"Check {DEBUG_LOG_FILE} for debug information.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="Labelbox export (.ndjson)")
    ap.add_argument("--size", type=int, default=224, help="output image size in pixels (default 224)")
    ap.add_argument("--out", required=True, help="output HDF5 file")
    args = ap.parse_args()
    NDJSON_FILE_PATH, DESIRED_SIZE, HDF5_OUTPUT_PATH = args.export, args.size, args.out
    main()
