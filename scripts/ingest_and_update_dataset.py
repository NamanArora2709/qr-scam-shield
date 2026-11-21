"""
Ingest external QR dataset, deduplicate against existing dataset,
and extract features for new unique images to update dataset_features.csv.
"""

import os
import shutil
import hashlib
import time
from collections import defaultdict
import pandas as pd
from qr_pipeline import QRPipeline

BASE_DIR = r"D:\QR Scam Project"
EXISTING_DATASET_DIR = os.path.join(BASE_DIR, "dataset")
REAL_DIR = os.path.join(EXISTING_DATASET_DIR, "real")
SCAM_DIR = os.path.join(EXISTING_DATASET_DIR, "scam")
CSV_PATH = os.path.join(BASE_DIR, "dataset_features.csv")

NEW_SOURCE_DIR = r"C:\Users\NAMAN ARORA\Downloads\qr_dataset\qr_dataset\images"


def get_existing_hashes():
    """Hash all existing images in the current dataset."""
    seen_hashes = {}
    for root, dirs, files in os.walk(EXISTING_DATASET_DIR):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                p = os.path.join(root, f)
                with open(p, "rb") as fp:
                    h = hashlib.sha256(fp.read()).hexdigest()
                seen_hashes[h] = p
    return seen_hashes


def ingest_unique_images():
    print("=" * 60)
    print("STEP 1: DEDUPLICATING AND INGESTING NEW IMAGES")
    print("=" * 60)

    existing_hashes = get_existing_hashes()
    print(f"Total existing unique image hashes: {len(existing_hashes)}")

    categories = [
        ("benign", REAL_DIR, "ext_benign_", 0),
        ("malicious_direct", SCAM_DIR, "ext_mal_direct_", 1),
        ("malicious_shortened", SCAM_DIR, "ext_mal_short_", 1),
        ("malicious_tampered", SCAM_DIR, "ext_mal_tamper_", 1),
    ]

    copied_files = []
    skipped_cross_dups = 0
    skipped_internal_dups = 0

    seen_new_hashes = set(existing_hashes.keys())

    for cat_name, dest_dir, prefix, label in categories:
        src_cat_dir = os.path.join(NEW_SOURCE_DIR, cat_name)
        if not os.path.exists(src_cat_dir):
            print(f"Warning: Directory not found: {src_cat_dir}")
            continue

        files = sorted(os.listdir(src_cat_dir))
        cat_copied = 0

        for f in files:
            if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                continue

            src_p = os.path.join(src_cat_dir, f)
            with open(src_p, "rb") as fp:
                h = hashlib.sha256(fp.read()).hexdigest()

            if h in existing_hashes:
                skipped_cross_dups += 1
                continue

            if h in seen_new_hashes:
                skipped_internal_dups += 1
                continue

            seen_new_hashes.add(h)
            new_fname = f"{prefix}{f}"
            dest_p = os.path.join(dest_dir, new_fname)
            shutil.copy2(src_p, dest_p)

            copied_files.append({
                "filename": new_fname,
                "filepath": dest_p,
                "label": label,
                "label_name": "real" if label == 0 else "scam",
                "category": cat_name
            })
            cat_copied += 1

        print(f"  * {cat_name:22} -> Copied {cat_copied} unique images to {'real' if label == 0 else 'scam'}")

    print("-" * 60)
    print(f"Total New Unique Images Ingested : {len(copied_files)}")
    print(f"Skipped Duplicates (Cross-Dataset): {skipped_cross_dups}")
    print(f"Skipped Duplicates (Within New)   : {skipped_internal_dups}")
    print("=" * 60)

    return copied_files


def extract_features_for_new_images(new_files):
    print("\n" + "=" * 60)
    print(f"STEP 2: EXTRACTING FEATURES FOR {len(new_files)} NEW IMAGES")
    print("=" * 60)

    pipeline = QRPipeline(model_path="qr_detector.pt")
    new_rows = []
    total = len(new_files)
    start_time = time.time()

    for idx, item in enumerate(new_files, 1):
        f = item["filename"]
        img_path = item["filepath"]
        label = item["label"]
        label_name = item["label_name"]

        try:
            res = pipeline.run(img_path)
            row = {
                "filename": f,
                "label": label,
                "label_name": label_name,
                "detected": 1 if res["success"] else 0,
                "decoder_method": res["decoder_method"]
            }

            forensic = res.get("forensic_features", {})
            row["mean_intensity"] = forensic.get("mean_intensity", 0.0)
            row["std_dev"] = forensic.get("std_dev", 0.0)
            row["edge_density"] = forensic.get("edge_density", 0.0)
            row["blur_score"] = forensic.get("blur_score", 0.0)
            row["noise_level"] = forensic.get("noise_level", 0.0)
            row["contrast"] = forensic.get("contrast", 0.0)
            row["thresh_consistency"] = forensic.get("thresh_consistency", 0.0)
            row["hog_mean"] = forensic.get("hog_mean", 0.0)
            row["hog_std"] = forensic.get("hog_std", 0.0)
            row["lbp_energy"] = forensic.get("lbp_energy", 0.0)

            structural = res.get("structural_features", {})
            row["finder_patterns_count"] = structural.get("finder_patterns_count", 0)
            row["avg_aspect_ratio"] = structural.get("avg_aspect_ratio", 0.0)
            row["quiet_zone_score"] = structural.get("quiet_zone_score", 0.0)
            row["est_module_size"] = structural.get("est_module_size", 0.0)

            payload = res.get("payload_features", {})
            row["url_length"] = payload.get("url_length", 0)
            row["special_chars"] = payload.get("special_chars", 0)
            row["digits"] = payload.get("digits", 0)
            row["https_flag"] = payload.get("https_flag", 0)
            row["suspicious_keyword_flag"] = payload.get("suspicious_keyword_flag", 0)
            row["shortener_flag"] = payload.get("shortener_flag", 0)
            row["is_upi_flag"] = payload.get("is_upi_flag", 0)
            row["ip_address_flag"] = payload.get("ip_address_flag", 0)

            new_rows.append(row)

        except Exception as e:
            print(f"Error on {f}: {e}")

        if idx % 250 == 0 or idx == total:
            elapsed = time.time() - start_time
            rate = idx / (elapsed + 1e-5)
            print(f"    Progress: {idx}/{total} ({idx/total*100:.1f}%) | {rate:.1f} img/sec | Elapsed: {elapsed:.1f}s")

    # Merge with existing CSV
    print("\nMerging with existing dataset_features.csv...")
    if os.path.exists(CSV_PATH):
        df_old = pd.read_csv(CSV_PATH)
        print(f"Existing CSV rows: {len(df_old)}")
    else:
        df_old = pd.DataFrame()

    df_new = pd.DataFrame(new_rows)
    df_combined = pd.concat([df_old, df_new], ignore_index=True)

    # Deduplicate rows by filename just in case
    df_combined.drop_duplicates(subset=["filename"], keep="first", inplace=True)
    df_combined.to_csv(CSV_PATH, index=False)

    print("=" * 60)
    print("DATASET FEATURE UPDATE COMPLETE!")
    print(f"New Combined Rows : {len(df_combined)}")
    print(f"  • Real (0)      : {len(df_combined[df_combined['label'] == 0])}")
    print(f"  • Scam (1)      : {len(df_combined[df_combined['label'] == 1])}")
    print(f"Saved to          : {CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    new_files = ingest_unique_images()
    if new_files:
        extract_features_for_new_images(new_files)
    else:
        print("No new unique images found to ingest.")
