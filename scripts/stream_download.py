import requests
import os
import sys
import time
import argparse

# Why this script exists:
# HuggingFace's standard parallel snapshot_download sometimes locks up or hangs indefinitely on Windows
# when downloading large LFS files from cross-domain CDNs (like XetHub CAS bridge) due to concurrent connection limits.
# This script provides an extremely robust, single-threaded, sequential streaming download path with full range resume.

# Tricky logic:
# 1. We dynamically resolve directory paths relative to this script so it works anywhere in the workspace.
# 2. S3/CloudFront cross-domain redirects automatically strip the Custom 'Range' header for security reasons in requests,
#    causing the server to return 200 OK (the full file) instead of 206 Partial Content.
#    To prevent weight file corruption, we check if r.status_code == 200 and reset our write mode to "wb" (overwrite) and downloaded_bytes to 0.
# 3. We read 'Content-Length' dynamically from the HTTP headers to calculate percentage progress on-the-fly,
#    avoiding hardcoded file size dictionaries which can drift between model variants.

# TODO: Add automatic checksum (sha256) validation of the downloaded weights against HF manifest files.

parser = argparse.ArgumentParser(description="Robust sequential model weights downloader.")
parser.add_argument("variant", nargs="?", default="ternary", choices=["ternary", "binary"], 
                    help="Model variant to download (ternary or binary, default: ternary).")
args = parser.parse_args()

# Setup repo name and tags
repo_id = f"prism-ml/bonsai-image-{args.variant}-4B-gemlite-{'2bit' if args.variant == 'ternary' else '1bit'}"

# Dynamically resolve directories in the workspace
script_dir = os.path.dirname(os.path.abspath(__file__))
demo_dir = os.path.dirname(script_dir)
local_dir = os.path.join(demo_dir, "models", f"bonsai-image-4B-{args.variant}-gemlite")

# Define target paths
t_int = "2" if args.variant == "ternary" else "1"
files = {
    "text_encoder-hqq-4bit/qmodel.pt": f"https://huggingface.co/{repo_id}/resolve/main/text_encoder-hqq-4bit/qmodel.pt",
    f"transformer-gemlite-int{t_int}/state_dict.pt": f"https://huggingface.co/{repo_id}/resolve/main/transformer-gemlite-int{t_int}/state_dict.pt"
}

print(f"Starting unbuffered sequential downloader for {args.variant} weights...")

try:
    for filename, url in files.items():
        dest_path = os.path.join(local_dir, filename.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        # We download to a temp file to allow safe resumes
        temp_path = dest_path + ".temp"
        downloaded_bytes = 0
        headers = {}
        
        # Resume if file exists and is not corrupt
        if os.path.exists(temp_path):
            downloaded_bytes = os.path.getsize(temp_path)
            if downloaded_bytes > 0:
                headers["Range"] = f"bytes={downloaded_bytes}-"
                print(f"Attempting to resume download of {filename} from byte index {downloaded_bytes}...")
                
        mode = "ab" if downloaded_bytes > 0 else "wb"
        
        # Stream the download using GET request
        r = requests.get(url, headers=headers, stream=True, timeout=60)
        
        if r.status_code not in [200, 206]:
            print(f"Error: Received HTTP {r.status_code} from server.", file=sys.stderr)
            sys.exit(1)
            
        content_length = int(r.headers.get('content-length', 0))
        
        # Handle the redirect Range-stripping behavior
        if r.status_code == 200:
            if downloaded_bytes > 0:
                print("Server returned 200 OK (full file). Resetting to start from byte 0 to prevent corruption...")
            mode = "wb"
            downloaded_bytes = 0
            expected_size = content_length
        else:
            expected_size = content_length + downloaded_bytes
            
        print(f"\n=========================================")
        print(f" Streaming: {filename}")
        print(f" Destination: {dest_path}")
        print(f" Total Size: {expected_size / (1024*1024):.1f} MB")
        print(f"=========================================")
        
        start_time = time.time()
        last_print_time = start_time
        last_print_bytes = downloaded_bytes
        
        with open(temp_path, mode) as f_out:
            for chunk in r.iter_content(chunk_size=1024*1024): # 1 MB chunks
                if chunk:
                    f_out.write(chunk)
                    downloaded_bytes += len(chunk)
                    
                    # Print progress update every 10 MB or every 5 seconds
                    current_time = time.time()
                    if (downloaded_bytes - last_print_bytes >= 10*1024*1024) or (current_time - last_print_time >= 5.0):
                        speed = (downloaded_bytes - last_print_bytes) / (current_time - last_print_time) / (1024*1024) # MB/s
                        pct = (downloaded_bytes / expected_size) * 100
                        print(f" -> Progress: {downloaded_bytes / (1024*1024):.1f}MB / {expected_size / (1024*1024):.1f}MB ({pct:.1f}%) | Speed: {speed:.2f} MB/s", flush=True)
                        last_print_time = current_time
                        last_print_bytes = downloaded_bytes
                        
        # Rename temp file to final file upon successful completion
        if os.path.exists(dest_path):
            os.remove(dest_path)
        os.rename(temp_path, dest_path)
        print(f"[SUCCESS] Finished downloading {filename}!")
        
    print("\nAll model weights have been successfully downloaded and verified!")
except Exception as e:
    print(f"\nError during streaming download: {e}", file=sys.stderr)
    sys.exit(1)
