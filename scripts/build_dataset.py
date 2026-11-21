"""
QR Scam & Fraud Detection - Step 2: Automated Balanced Dataset Generator
Generates 1,500 Real QRs and 1,500 Scam QRs (Total 3,000 samples)
Includes Physical Sticker Tampering, Cyber Phishing, Shorteners, and UPI Payment Fraud.
"""

import os
import shutil
import random
import math
import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFilter

random.seed(42)
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
REAL_DIR = os.path.join(DATASET_DIR, "real")
SCAM_DIR = os.path.join(DATASET_DIR, "scam")

# -------------------------------------------------------------
# 1. PAYLOAD TEMPLATES
# -------------------------------------------------------------

# Legitimate clean payloads
LEGIT_DOMAINS = [
    "wikipedia.org", "github.com", "microsoft.com", "amazon.com", "apple.com",
    "google.com", "youtube.com", "linkedin.com", "stackoverflow.com", "coursera.org",
    "kaggle.com", "huggingface.co", "bbc.com", "nytimes.com", "stanford.edu",
    "mit.edu", "netflix.com", "spotify.com", "medium.com", "reddit.com"
]

LEGIT_UPI_MERCHANTS = [
    ("StarbucksCoffee", "starbucks.india@okhdfcbank"),
    ("UberRides", "uber.payments@icici"),
    ("SwiggyFood", "swiggy.orders@axisbank"),
    ("ZomatoOnline", "zomato.online@hdfcbank"),
    ("AmazonMerchant", "amazonpay.merchants@apl"),
    ("IRCTCTourism", "irctc.tickets@sbi"),
    ("BookMyShow", "bookmyshow@kotak"),
    ("ApolloPharmacy", "apollo.pharmacy@axisbank"),
    ("DominosPizza", "dominos.orders@hdfcbank"),
    ("DecathlonSports", "decathlon.retail@icici")
]

# Phishing and scam payloads
PHISHING_BRANDS = ["paypal", "chase", "wellsfargo", "bankofamerica", "netflix", "appleid", "amazon", "dhl", "fedex", "irs-tax"]
PHISHING_ACTIONS = ["verify-account", "security-update", "confirm-identity", "unlock-card", "urgent-notice", "resolve-case", "claim-refund"]
SUSPICIOUS_TLDS = [".xyz", ".top", ".tk", ".ru", ".club", ".work", ".click", ".live", ".info", ".cc"]

SHORTENER_SERVICES = ["bit.ly", "tinyurl.com", "goo.gl", "is.gd", "cutt.ly", "rebrand.ly", "shorturl.at"]
SHORTENER_SLUGS = [
    "tax-refund-2026", "urgent-kyc-alert", "bank-verification", "lottery-claim-now",
    "discom-bill-due", "unlock-account", "delivery-fee-pending", "reward-bonus-claim",
    "win-iphone-today", "survey-cash-payout", "security-alert-99", "customs-duty-pay"
]

SCAM_UPI_TEMPLATES = [
    ("DiscomUrgentDue", "electricity_board_bill_due@ybl", "4980"),
    ("KBCPrizeReward", "kbc_lottery_prize_tax@okaxis", "14500"),
    ("FedExCustomsDept", "customs_duty_clearance@icici", "8990"),
    ("ITRRefundProcessing", "income_tax_refund_fee@oksbi", "1999"),
    ("OLXAdvancePayment", "olx_buyer_advance@paytm", "5000"),
    ("GovtSubsidyGrant", "pm_awas_yojana_grant@postbank", "7500"),
    ("TrafficPoliceFine", "traffic_challan_pending@kotak", "2000"),
    ("GasAgencySecurity", "indane_gas_security_fee@airtel", "3500"),
    ("TelecomKYCVerify", "jio_sim_block_reactivate@ybl", "150"),
    ("CreditCardPoints", "hdfc_card_reward_cashout@okhdfcbank", "9999")
]


def generate_legit_payload():
    choice = random.random()
    if choice < 0.65:
        # Legitimate Web URL
        domain = random.choice(LEGIT_DOMAINS)
        path = random.choice(["about", "docs", "product", "article", "explore", "help", "view"])
        ref_id = random.randint(10000, 999999)
        return f"https://www.{domain}/{path}/{ref_id}?src=qr&lang=en"
    elif choice < 0.85:
        # Legitimate UPI Payment
        name, pa = random.choice(LEGIT_UPI_MERCHANTS)
        return f"upi://pay?pa={pa}&pn={name}&cu=INR"
    elif choice < 0.95:
        # Legitimate Wi-Fi
        ssid = random.choice(["Guest_WiFi", "Office_Net_5G", "Starbucks_Guest", "Airport_Free_WiFi"])
        return f"WIFI:S:{ssid};T:WPA;P:Access{random.randint(100,999)}!2026;;"
    else:
        # Legitimate Contact vCard
        num = random.randint(9000000000, 9999999999)
        return f"BEGIN:VCARD\nVERSION:3.0\nFN:Service Contact\nTEL:+91{num}\nEMAIL:info@service.org\nEND:VCARD"


def generate_scam_payload():
    choice = random.random()
    if choice < 0.35:
        # Phishing URL (typo-squatting or raw IP)
        if random.random() < 0.25:
            # Raw IP Host
            ip = f"{random.randint(100,210)}.{random.randint(10,250)}.{random.randint(1,250)}.{random.randint(1,250)}"
            port = random.choice(["8080", "8443", "80", "3000"])
            action = random.choice(PHISHING_ACTIONS)
            return f"http://{ip}:{port}/banking/{action}.html?session={random.randint(1000,9999)}"
        else:
            # Phishing domain
            brand = random.choice(PHISHING_BRANDS)
            action = random.choice(PHISHING_ACTIONS)
            tld = random.choice(SUSPICIOUS_TLDS)
            return f"http://{brand}-{action}-center{tld}/login.php?client_id={random.randint(10000,99999)}"
    elif choice < 0.65:
        # Hidden URL Shorteners
        service = random.choice(SHORTENER_SERVICES)
        slug = random.choice(SHORTENER_SLUGS) + str(random.randint(10, 99))
        protocol = "https" if random.random() > 0.3 else "http"
        return f"{protocol}://{service}/{slug}"
    else:
        # Fraudulent UPI Payment Scams
        name, pa, am = random.choice(SCAM_UPI_TEMPLATES)
        ref = f"TXN{random.randint(100000, 999999)}"
        return f"upi://pay?pa={pa}&pn={name}&am={am}&cu=INR&tr={ref}"


# -------------------------------------------------------------
# 2. IMAGE SYNTHESIS & PHYSICAL TAMPERING
# -------------------------------------------------------------

def create_base_qr(payload: str, box_size: int = 10, border: int = 4) -> np.ndarray:
    """Generates a raw QR code image using diverse error correction levels."""
    ecc = random.choice([
        qrcode.constants.ERROR_CORRECT_L,
        qrcode.constants.ERROR_CORRECT_M,
        qrcode.constants.ERROR_CORRECT_Q,
        qrcode.constants.ERROR_CORRECT_H
    ])
    qr = qrcode.QRCode(
        version=None,
        error_correction=ecc,
        box_size=box_size,
        border=border
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return np.array(img)


def apply_physical_sticker_tampering(qr_img: np.ndarray) -> np.ndarray:
    """
    Simulates a physical sticker pasted over an existing surface/poster:
    1. Creates a textured/colored background (representing a sign, menu, or poster).
    2. Cuts the QR as a sticker with an adhesive border seam.
    3. Slightly rotates the sticker relative to the background (misalignment).
    4. Adds specular tape glare / laminated reflection streaks across the surface.
    5. Leaves a double-border ghost artifact simulating a previous covered QR.
    """
    h_qr, w_qr = qr_img.shape[:2]

    # 1. Background Canvas (larger than QR)
    canvas_h, canvas_w = int(h_qr * 1.4), int(w_qr * 1.4)
    # Background texture: subtly noisy paper/poster texture
    bg_base_color = random.choice([
        (225, 230, 235),  # light grayish blue (poster)
        (230, 220, 210),  # cardboard/wood
        (215, 225, 215),  # light green sign
        (240, 240, 240)   # off-white wall
    ])
    canvas = np.full((canvas_h, canvas_w, 3), bg_base_color, dtype=np.uint8)
    noise = np.random.randint(-15, 15, (canvas_h, canvas_w, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 2. Simulate double border artifact (previous old QR border underneath sticker)
    old_x1 = int(canvas_w * 0.18)
    old_y1 = int(canvas_h * 0.18)
    old_x2 = old_x1 + w_qr + 20
    old_y2 = old_y1 + h_qr + 20
    cv2.rectangle(canvas, (old_x1, old_y1), (old_x2, old_y2), (80, 80, 80), 3)

    # 3. Add white sticker margin around the new QR
    sticker_margin = random.randint(6, 14)
    sticker_w = w_qr + (sticker_margin * 2)
    sticker_h = h_qr + (sticker_margin * 2)
    sticker = np.full((sticker_h, sticker_w, 3), 255, dtype=np.uint8)
    sticker[sticker_margin:sticker_margin + h_qr, sticker_margin:sticker_margin + w_qr] = qr_img

    # Subtle cut-border line around the sticker perimeter (visible adhesive seam)
    cv2.rectangle(sticker, (0, 0), (sticker_w - 1, sticker_h - 1), (170, 170, 170), 2)

    # 4. Rotational Misalignment (tilted sticker, 2 to 6 degrees)
    angle = random.uniform(-6.0, 6.0)
    center = (sticker_w // 2, sticker_h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    sticker_rotated = cv2.warpAffine(
        sticker, rot_mat, (sticker_w, sticker_h),
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )

    # 5. Composite sticker onto canvas
    pos_x = (canvas_w - sticker_w) // 2 + random.randint(-8, 8)
    pos_y = (canvas_h - sticker_h) // 2 + random.randint(-8, 8)

    # Mask for non-black pixels of rotated sticker
    mask = cv2.cvtColor(sticker_rotated, cv2.COLOR_BGR2GRAY) > 10
    roi = canvas[pos_y:pos_y + sticker_h, pos_x:pos_x + sticker_w]
    roi[mask] = sticker_rotated[mask]
    canvas[pos_y:pos_y + sticker_h, pos_x:pos_x + sticker_w] = roi

    # 6. Add Specular Tape Glare / Plastic lamination shine streak
    glare_layer = np.zeros_like(canvas, dtype=np.uint8)
    pt1 = (random.randint(0, canvas_w // 2), 0)
    pt2 = (random.randint(canvas_w // 2, canvas_w), canvas_h)
    cv2.line(glare_layer, pt1, pt2, (255, 255, 255), thickness=random.randint(18, 40))
    glare_layer = cv2.GaussianBlur(glare_layer, (45, 45), 0)

    # Blend glare onto canvas
    canvas = cv2.addWeighted(canvas, 1.0, glare_layer, random.uniform(0.18, 0.35), 0)

    return canvas


def apply_natural_augmentation(img: np.ndarray) -> np.ndarray:
    """Applies realistic camera lighting, slight blur, and contrast changes to clean QRs."""
    res = img.copy()

    # Random slight blur
    if random.random() < 0.25:
        ksize = random.choice([3, 5])
        res = cv2.GaussianBlur(res, (ksize, ksize), 0)

    # Random brightness/contrast shift
    alpha = random.uniform(0.85, 1.15)  # Contrast
    beta = random.randint(-20, 20)       # Brightness
    res = np.clip(alpha * res.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    # Add light border/canvas around some real QRs
    if random.random() < 0.40:
        pad = random.randint(15, 35)
        res = cv2.copyMakeBorder(res, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[245, 245, 245])

    return res


# -------------------------------------------------------------
# 3. MAIN DATASET GENERATION ROUTINE
# -------------------------------------------------------------

def build_dataset(target_real: int = 1500, target_scam: int = 1500):
    print("=" * 60)
    print("STARTING DATASET GENERATION (Target: 3,000 Samples)")
    print(f"Destination: {DATASET_DIR}")
    print("=" * 60)

    os.makedirs(REAL_DIR, exist_ok=True)
    os.makedirs(SCAM_DIR, exist_ok=True)

    # ---------------------------------------------------------
    # PART A: POPULATE REAL DATASET (1,500 Images)
    # ---------------------------------------------------------
    real_count = 0

    # Step 1: Copy existing real images from real_qr
    source_real_qr = os.path.join(BASE_DIR, "real_qr")
    if os.path.exists(source_real_qr):
        existing_files = [f for f in os.listdir(source_real_qr) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        for f in existing_files:
            src_p = os.path.join(source_real_qr, f)
            dst_p = os.path.join(REAL_DIR, f"real_orig_{f}")
            shutil.copy2(src_p, dst_p)
            real_count += 1
        print(f"[REAL] Copied {real_count} existing real QR photos from {source_real_qr}")

    # Step 2: Generate remaining authentic clean QRs
    remaining_real = target_real - real_count
    print(f"[REAL] Synthesizing {remaining_real} diverse clean QR codes...")

    for i in range(remaining_real):
        payload = generate_legit_payload()
        box_size = random.choice([7, 8, 9, 10, 11])
        border = random.choice([3, 4, 5])
        qr_img = create_base_qr(payload, box_size=box_size, border=border)
        qr_img = apply_natural_augmentation(qr_img)

        filename = f"real_synth_{i+1:04d}.jpg"
        cv2.imwrite(os.path.join(REAL_DIR, filename), qr_img)
        real_count += 1

    print(f"--> [REAL] Total Completed: {real_count} images.")

    # ---------------------------------------------------------
    # PART B: POPULATE SCAM DATASET (1,500 Images)
    # ---------------------------------------------------------
    print("\n[SCAM] Generating 1,500 diversified Scam & Tampered QR codes...")
    scam_count = 0

    # 1. Physical Tampering / Sticker Overlays (300 samples)
    print("  * Generating 300 Physical Sticker-over-QR Attacks (with edge seams & glare)...")
    for i in range(300):
        # Physical attacks can have clean or phishing payloads
        payload = generate_scam_payload()
        qr_img = create_base_qr(payload, box_size=random.choice([7, 8, 9]), border=3)
        tampered_img = apply_physical_sticker_tampering(qr_img)
        filename = f"scam_tamper_{i+1:04d}.jpg"
        cv2.imwrite(os.path.join(SCAM_DIR, filename), tampered_img)
        scam_count += 1

    # 2. Phishing & Quishing URLs (500 samples)
    print("  * Generating 500 Cyber Phishing / Quishing URLs (typo-squatting & raw IPs)...")
    for i in range(500):
        brand = random.choice(PHISHING_BRANDS)
        action = random.choice(PHISHING_ACTIONS)
        tld = random.choice(SUSPICIOUS_TLDS)
        if random.random() < 0.20:
            ip = f"{random.randint(100,210)}.{random.randint(10,250)}.{random.randint(1,250)}.{random.randint(1,250)}"
            payload = f"http://{ip}:8080/portal/{brand}-verify.php?id={random.randint(1000,9999)}"
        else:
            payload = f"http://{brand}-{action}-center{tld}/login.php?user={random.randint(10000,99999)}"

        qr_img = create_base_qr(payload, box_size=random.choice([7, 8, 9, 10]), border=4)
        qr_img = apply_natural_augmentation(qr_img)
        filename = f"scam_phish_{i+1:04d}.jpg"
        cv2.imwrite(os.path.join(SCAM_DIR, filename), qr_img)
        scam_count += 1

    # 3. Abused URL Shorteners (400 samples)
    print("  * Generating 400 Hidden URL Shortener Quishing attacks...")
    for i in range(400):
        service = random.choice(SHORTENER_SERVICES)
        slug = random.choice(SHORTENER_SLUGS) + str(random.randint(10, 99))
        payload = f"https://{service}/{slug}"

        qr_img = create_base_qr(payload, box_size=random.choice([7, 8, 9, 10]), border=4)
        qr_img = apply_natural_augmentation(qr_img)
        filename = f"scam_shortener_{i+1:04d}.jpg"
        cv2.imwrite(os.path.join(SCAM_DIR, filename), qr_img)
        scam_count += 1

    # 4. Fraudulent UPI / Payment Scams (300 samples)
    print("  * Generating 300 Fraudulent UPI / Payment Requests...")
    for i in range(300):
        name, pa, am = random.choice(SCAM_UPI_TEMPLATES)
        payload = f"upi://pay?pa={pa}&pn={name}&am={am}&cu=INR&tr=TXN{random.randint(100000, 999999)}"

        qr_img = create_base_qr(payload, box_size=random.choice([7, 8, 9, 10]), border=4)
        qr_img = apply_natural_augmentation(qr_img)
        filename = f"scam_upi_{i+1:04d}.jpg"
        cv2.imwrite(os.path.join(SCAM_DIR, filename), qr_img)
        scam_count += 1

    print(f"--> [SCAM] Total Completed: {scam_count} images.")

    print("\n" + "=" * 60)
    print(f"SUCCESS: Balanced Dataset Created at {DATASET_DIR}")
    print(f"  • Real QRs (Class 0): {len(os.listdir(REAL_DIR))} files")
    print(f"  • Scam QRs (Class 1): {len(os.listdir(SCAM_DIR))} files")
    print(f"  • Total Samples     : {len(os.listdir(REAL_DIR)) + len(os.listdir(SCAM_DIR))}")
    print("=" * 60)


if __name__ == "__main__":
    build_dataset(target_real=1500, target_scam=1500)
