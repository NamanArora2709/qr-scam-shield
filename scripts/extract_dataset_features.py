"""
QR Scam & Fraud Detection - Step 2 (Feature Matrix Builder)
Runs QRPipeline on all 3,000 images in dataset/ and outputs dataset_features.csv
"""

import os
import sys
import time
import pandas as pd
from qr_pipeline import QRPipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
REAL_DIR = os.path.join(DATASET_DIR, "real")
SCAM_DIR = os.path.join(DATASET_DIR, "scam")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset_features.csv")


def extract_features_from_folder(pipeline, folder_path, label, label_name):
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted([f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in valid_exts])
    total = len(files)
    print(f"--> Extracting features from {total} {label_name} images...")

    rows = []
    start_time = time.time()

    for idx, f in enumerate(files, 1):
        img_path = os.path.join(folder_path, f)
        try:
            res = pipeline.run(img_path)
            row = {
                "filename": f,
                "label": label,
                "label_name": label_name,
                "detected": 1 if res["success"] else 0,
                "decoder_method": res["decoder_method"]
            }

            # Forensic features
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

            # Structural features
            structural = res.get("structural_features", {})
            row["finder_patterns_count"] = structural.get("finder_patterns_count", 0)
            row["avg_aspect_ratio"] = structural.get("avg_aspect_ratio", 0.0)
            row["quiet_zone_score"] = structural.get("quiet_zone_score", 0.0)
            row["est_module_size"] = structural.get("est_module_size", 0.0)

            # Payload features
            payload = res.get("payload_features", {})
            row["url_length"] = payload.get("url_length", 0)
            row["special_chars"] = payload.get("special_chars", 0)
            row["digits"] = payload.get("digits", 0)
            row["https_flag"] = payload.get("https_flag", 0)
            row["suspicious_keyword_flag"] = payload.get("suspicious_keyword_flag", 0)
            row["shortener_flag"] = payload.get("shortener_flag", 0)
            row["is_upi_flag"] = payload.get("is_upi_flag", 0)
            row["ip_address_flag"] = payload.get("ip_address_flag", 0)

            rows.append(row)

        except Exception as e:
            print(f"Error processing {f}: {e}")

        if idx % 250 == 0 or idx == total:
            elapsed = time.time() - start_time
            rate = idx / (elapsed + 1e-5)
            print(f"    Progress: {idx}/{total} ({idx/total*100:.1f}%) | {rate:.1f} img/sec | Elapsed: {elapsed:.1f}s")

    return rows


def main():
    print("=" * 60)
    print("STARTING BATCH FEATURE EXTRACTION ACROSS DATASET")
    print(f"Dataset: {DATASET_DIR}")
    print(f"Output : {OUTPUT_CSV}")
    print("=" * 60)

    pipeline = QRPipeline(model_path="qr_detector.pt")

    # 1. Process Real (Label = 0)
    real_rows = extract_features_from_folder(pipeline, REAL_DIR, label=0, label_name="real")

    # 2. Process Scam (Label = 1)
    scam_rows = extract_features_from_folder(pipeline, SCAM_DIR, label=1, label_name="scam")

    all_rows = real_rows + scam_rows
    df = pd.DataFrame(all_rows)

    df.to_csv(OUTPUT_CSV, index=False)
    print("\n" + "=" * 60)
    print(f"FEATURE EXTRACTION COMPLETE!")
    print(f"Total Rows Saved : {len(df)}")
    print(f"Real Samples (0) : {len(df[df['label'] == 0])}")
    print(f"Scam Samples (1) : {len(df[df['label'] == 1])}")
    print(f"CSV File         : {OUTPUT_CSV}")
    print("=" * 60)


if __name__ == "__main__":
    main()
