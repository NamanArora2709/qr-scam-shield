import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qr_pipeline import QRPipeline

pipeline = QRPipeline()

files = [
    ("Case 1 (eBay Subdomain Quishing)", r"C:\Users\NAMAN ARORA\.gemini\antigravity\brain\34e14a53-04a1-4deb-9128-2b4acff09cd2\.user_uploaded\media_1793986433839_0d97998a.png"),
    ("Case 2 (EMVCo P2P Reverse Money Trap)", r"C:\Users\NAMAN ARORA\.gemini\antigravity\brain\34e14a53-04a1-4deb-9128-2b4acff09cd2\.user_uploaded\media_1793986441937_592df945.png"),
    ("Case 3 (Vinted Typosquatting Quishing)", r"C:\Users\NAMAN ARORA\.gemini\antigravity\brain\34e14a53-04a1-4deb-9128-2b4acff09cd2\.user_uploaded\media_1793986457377_6f558d86.png"),
    ("Case 4A (User Uploaded Screenshot 4)", r"C:\Users\NAMAN ARORA\.gemini\antigravity\brain\34e14a53-04a1-4deb-9128-2b4acff09cd2\.user_uploaded\media_1793986462422_3942221b.png"),
    ("Case 4B (Actual Clipped Cielo QR)", r"D:\QR Scam Project\user_test4_extracted.png")
]

for label, f in files:
    res = pipeline.run(f)
    print("=" * 65)
    print(f"TEST: {label}")
    print(f"Success: {res['success']} | Decoder: {res.get('decoder_method')}")
    print(f"Payload: {res.get('decoded_payload')[:65]}")
    v = res.get("verdict", {})
    print(f"Verdict: {v.get('prediction')} | Status: {v.get('status')}")
    print(f"Scam Prob: {v.get('scam_probability')}% | Confidence: {v.get('confidence')}%")
    print("Reasons:")
    for r in v.get("reasons", []):
        print(f"  * {r}")

print("=" * 65)
