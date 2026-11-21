import re

KNOWN_BRAND_TARGETS = {
    "ebay": ["ebay.com", "ebay.co.uk", "ebay.de", "ebay.fr", "ebay.it", "ebay.in", "ebay.ca", "ebay.com.au"],
    "vinted": ["vinted.com", "vinted.co.uk", "vinted.fr", "vinted.de", "vinted.it", "vinted.es", "vinted.nl"],
    "paybyphone": ["paybyphone.com", "paybyphone.co.uk"],
    "parkmobile": ["parkmobile.io", "parkmobile.com"],
    "ringgo": ["myringgo.co.uk", "ringgo.co.uk"],
    "mipermit": ["mipermit.com"],
    "flowbird": ["flowbird.app", "flowbird.co.uk"],
    "paypal": ["paypal.com", "paypal.me"],
    "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com", "amazon.co.uk", "amazon.in", "amazon.de"],
    "netflix": ["netflix.com"],
    "chase": ["chase.com"],
    "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com"],
    "dhl": ["dhl.com", "dhl.de"],
    "fedex": ["fedex.com"],
    "usps": ["usps.com"],
    "evri": ["evri.com"],
    "ups": ["ups.com"],
    "royalmail": ["royalmail.com"],
    "google": ["google.com"],
    "microsoft": ["microsoft.com", "live.com", "outlook.com"]
}

TYPOSQUAT_PATTERNS = {
    "vlnted": "vinted",
    "v1nted": "vinted",
    "verifi": "verify",
    "paypa1": "paypal",
    "app1e": "apple",
    "arnazon": "amazon",
    "goog1e": "google",
    "netf1ix": "netflix",
    "rnicrosoft": "microsoft",
    "ebav": "ebay"
}

SUSPICIOUS_TLDS = [
    ".sbs", ".top", ".xyz", ".icu", ".buzz", ".cfd", ".rest", ".cam", ".live",
    ".shop", ".cyou", ".click", ".monster", ".quest", ".gdn", ".date",
    ".tk", ".ml", ".ga", ".cf", ".gq", ".ru", ".cn", ".pw", ".cc", ".ws", ".work",
    ".link", ".online", ".site", ".space", ".website", ".info"
]

def analyze_url(url):
    m = re.search(r"https?://([^/:\?]+)([^?#]*)", url.lower())
    if not m: return []
    host = m.group(1)
    path = m.group(2)
    parts = host.split(".")
    apex = ".".join(parts[-2:]) if len(parts) >= 2 else host
    triggers = []

    # 1. Subdomain brand prepending
    for brand, legits in KNOWN_BRAND_TARGETS.items():
        if brand in parts[:-2]:
            if not any(host == l or host.endswith("." + l) for l in legits):
                triggers.append(f"Subdomain Brand Spoofing: Prepends '{brand}' to deceive victims on untrusted host '{apex}'")
        elif brand in apex:
            if not any(host == l or host.endswith("." + l) for l in legits):
                triggers.append(f"Brand Impersonation / Quishing: Domain contains '{brand}' but is not an official verified domain")

    # 2. Typosquatting
    for typo, target in TYPOSQUAT_PATTERNS.items():
        if typo in host:
            triggers.append(f"Typosquatting Detected: '{typo}' visually mimics legitimate brand '{target}'")

    # 3. Random campaign numbers & high digit entropy
    if re.search(r"-\d{4,}", apex) or re.search(r"id\d{5,}", host):
        triggers.append("Phishing Campaign Pattern: Domain contains automated numerical campaign identifier")

    # 4. Suspicious TLD
    for tld in SUSPICIOUS_TLDS:
        if host.endswith(tld):
            triggers.append(f"High-Risk / Low-Cost Abuse TLD: '{tld}' heavily weaponized in phishing campaigns")
            break

    # 5. Phishing keywords in domain or path
    keywords = ["getpayment", "sellerverifi", "payout", "verify", "account", "login", "banking", "secure", "dispute", "refund", "invoice"]
    full_path = host + path
    matched_kws = [kw for kw in keywords if kw in full_path]
    if matched_kws and (len(parts) > 2 or any(host.endswith(tld) for tld in SUSPICIOUS_TLDS) or any(t in host for t in TYPOSQUAT_PATTERNS)):
        triggers.append(f"Suspicious Action Keywords: Contains {matched_kws} in combination with untrusted domain pattern")

    return triggers

def analyze_emvco(data_str):
    triggers = []
    # Check for P2P payment format (QR Ph / GCash / InstaPay / EMVCo)
    # Often contains country code (+63), phone number, recipient name (e.g. Mary Jane Magoya, Mandaluyong)
    if any(k in data_str for k in ["+63", "PH59", "Mandaluyong", "Magoya", "instaPay", "GCash", "QRPh"]):
        name_match = re.search(r"(?:PH59\d{2}|PH59)?([A-Za-z ]{4,30})(?:60\d{2}|\d{4})", data_str)
        recipient = name_match.group(1).strip() if name_match else "individual recipient"
        triggers.append(f"🚨 Reverse Payment / Advance-Fee Scam Risk: This QR is a direct Peer-to-Peer payment transfer TO '{recipient}'. Scammers falsely claim scanning this will 'verify your seller account' or 'receive funds'.")
    return triggers

print("--- Test 1 (eBay Scam) ---")
print(analyze_url("https://ebay.sellerverifi-864365.com/tu5kqzds"))

print("\n--- Test 2 (Vinted Scam) ---")
print(analyze_url("https://vlnted-gb.id5646238.info/getpayment/190520217"))

print("\n--- Test 3 (PayByPhone Scam) ---")
print(analyze_url("https://paybyphone.sbs"))

print("\n--- Test 4 (InstaPay P2P Scam) ---")
print(analyze_emvco("50515+63-956-97754655204601653036085802PH5916Mary Jane Magoya6011Mandaluyong63042BA2"))
