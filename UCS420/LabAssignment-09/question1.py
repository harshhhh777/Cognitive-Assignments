"""Cognitive Assistant for Reading Medicine Bottle Labels.

Perceive (camera image) -> Understand (OCR + field extraction) -> Reason (expiry, dosage, warnings)
-> Respond (plain-language summary, optionally spoken aloud for visually impaired users).

Usage:
    python question1.py                    # runs on sample labels generated in sample_labels/
    python question1.py img1.jpg img2.png  # runs on your own photos (e.g. from an online label dataset)

Colab setup:
    !apt-get install -y tesseract-ocr
    !pip install pytesseract opencv-python-headless gTTS
"""
import os
import re
import sys
from datetime import date

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont

TODAY = date.today()
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


# ---------------------------------------------------------------- sample dataset
SAMPLE_LABELS = {
    "paracetamol.jpg": [
        "PARACETAMOL TABLETS IP", "500 mg", "Each tablet contains Paracetamol IP 500 mg",
        "Dosage: 1 tablet every 6 hours", "Do not exceed 4 tablets in 24 hours",
        "Batch No: PCM2408", "Mfg: 08/2025   Exp: 07/2028", "Mfd by: Sunrise Pharma Ltd",
        "Store below 25°C. Keep out of reach of children."],
    "amoxicillin.jpg": [
        "AMOXICILLIN CAPSULES IP", "250 mg", "Dosage: 1 capsule three times a day",
        "Complete the full course", "Batch No: AMX1123", "Mfg: 01/2023   Exp: 12/2024",
        "Mfd by: Medicare Labs", "Warning: Not for patients allergic to penicillin."],
    "cetirizine.jpg": [
        "CETIRIZINE HYDROCHLORIDE TABLETS", "10 mg", "Dosage: 1 tablet once daily at bedtime",
        "May cause drowsiness. Do not drive.", "Batch No: CTZ5531", "Mfg: 03/2025   Exp: 02/2027",
        "Mfd by: Healwell Pharmaceuticals"],
    "cough_syrup.jpg": [
        "DEXTROMETHORPHAN COUGH SYRUP", "15 mg / 5 ml", "Dosage: 10 ml twice a day after food",
        "Shake well before use", "Batch No: DXS0907", "Mfg: 09/2024   Exp: 01/2027",
        "Mfd by: Cureline Remedies", "Warning: Avoid alcohol. Not for children below 4 years."],
}


def _font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_sample_labels(folder="sample_labels"):
    """Draw printed-style labels with a little noise and tilt, so the OCR has real work to do."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(35)
    paths = []
    for name, lines in SAMPLE_LABELS.items():
        img = Image.new("RGB", (900, 80 + 52 * len(lines)), (250, 248, 240))
        d = ImageDraw.Draw(img)
        d.rectangle([10, 10, img.width - 10, img.height - 10], outline=(30, 90, 160), width=4)
        y = 30
        for i, line in enumerate(lines):
            d.text((40, y), line, fill=(20, 20, 20), font=_font(34 if i == 0 else 26))
            y += 52
        arr = np.array(img).astype(np.int16) + rng.normal(0, 12, (img.height, img.width, 3)).astype(np.int16)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).rotate(
            rng.uniform(-2, 2), expand=True, fillcolor=(255, 255, 255))
        path = os.path.join(folder, name)
        img.save(path, quality=90)
        paths.append(path)
    return paths


# ---------------------------------------------------------------- perception
def preprocess(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, h=15)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return deskew(binary)


def deskew(binary):
    coords = cv2.findNonZero(255 - binary)          # (x, y) of dark pixels
    if coords is None or len(coords) < 50:
        return binary
    angle = cv2.minAreaRect(coords)[-1]            # OpenCV >= 4.5 gives (0, 90]
    angle = angle - 90 if angle > 45 else angle
    if abs(angle) > 15:                            # labels are photographed roughly upright
        return binary
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def clean_ocr(text):
    """Fix common OCR confusions on labels."""
    text = re.sub(r"(\d)\s*mi\b", r"\1 ml", text)        # 10 mi -> 10 ml
    text = re.sub(r"(\d)\s*rng\b", r"\1 mg", text)       # 500 rng -> 500 mg
    text = re.sub(r"\s[|l]P\b", " IP", text)               # |P -> IP
    return text


def read_text(path):
    return clean_ocr(pytesseract.image_to_string(preprocess(path), config="--oem 3 --psm 6"))


# ---------------------------------------------------------------- understanding
def parse_date(text):
    """Accepts 07/2028, 07-28, JUL 2028, JUL-28."""
    m = re.search(r"(\d{1,2})\s*[/.-]\s*(\d{2,4})", text)
    if m:
        month, year = int(m.group(1)), int(m.group(2))
    else:
        m = re.search(r"([A-Za-z]{3})[a-z]*\s*[/.-]?\s*(\d{2,4})", text)
        if not m or m.group(1).upper() not in MONTHS:
            return None
        month, year = MONTHS[m.group(1).upper()], int(m.group(2))
    year += 2000 if year < 100 else 0
    return date(year, month, 1) if 1 <= month <= 12 else None


def extract_fields(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    info = {"name": None, "strength": None, "form": None, "dosage": None, "batch": None,
            "mfg": None, "exp": None, "manufacturer": None, "warnings": []}

    # the drug name is the first mostly-uppercase line
    for l in lines:
        letters = re.sub(r"[^A-Za-z]", "", l)
        if len(letters) >= 5 and sum(c.isupper() for c in letters) / len(letters) > 0.8:
            info["name"] = re.sub(r"\s+(COUGH\s+)?(TABLETS?|CAPSULES?|SYRUP|IP|BP|USP)\b.*", "", l, flags=re.I).title()
            break

    m = re.search(r"(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)(?:\s*/\s*\d+\s*ml)?)", text, re.I)
    info["strength"] = m.group(1) if m else None
    m = re.search(r"\b(tablets?|capsules?|syrup|injection|drops|ointment)\b", text, re.I)
    info["form"] = m.group(1).lower().rstrip("s") if m else None
    m = re.search(r"Dosage\s*[:;]\s*(.+)", text, re.I)
    info["dosage"] = m.group(1).strip() if m else None
    m = re.search(r"(?:Batch|B\.?\s*No|Lot)\.?\s*(?:No\.?)?\s*[:;]?\s*([A-Z0-9-]{4,})", text, re.I)
    info["batch"] = m.group(1) if m else None
    m = re.search(r"Mfg\.?\s*(?:Date)?\s*[:;]?\s*([\w/.-]+\s*[\w/.-]*)", text, re.I)
    info["mfg"] = parse_date(m.group(1)) if m else None
    m = re.search(r"Exp\.?\s*(?:Date)?\s*[:;]?\s*([\w/.-]+\s*[\w/.-]*)", text, re.I)
    info["exp"] = parse_date(m.group(1)) if m else None
    m = re.search(r"(?:Mfd|Manufactured|Mkt)\.?\s*by\s*[:;]?\s*(.+)", text, re.I)
    info["manufacturer"] = m.group(1).strip() if m else None

    warn_words = r"warning|do not|avoid|keep out of reach|may cause|not for|complete the full course|shake well|store"
    info["warnings"] = [l for l in lines if re.search(warn_words, l, re.I)]
    return info


# ---------------------------------------------------------------- reasoning + response
def reason(info):
    alerts, advice = [], []
    if info["exp"] is None:
        alerts.append("I could not read the expiry date. Please check it manually before use.")
    elif info["exp"] < date(TODAY.year, TODAY.month, 1):
        alerts.append(f"DANGER: this medicine EXPIRED in {info['exp']:%B %Y}. Do not take it.")
    else:
        months_left = (info["exp"].year - TODAY.year) * 12 + info["exp"].month - TODAY.month
        if months_left <= 3:
            alerts.append(f"Caution: it expires soon ({info['exp']:%B %Y}, {months_left} month(s) left).")
        else:
            advice.append(f"It is valid until {info['exp']:%B %Y}.")

    text = " ".join(info["warnings"]).lower()
    if "drowsiness" in text or "do not drive" in text:
        advice.append("It can make you sleepy, so avoid driving after taking it.")
    if "alcohol" in text:
        advice.append("Do not drink alcohol while taking this medicine.")
    if "penicillin" in text or "allergic" in text:
        advice.append("Check for allergies before taking it.")
    if "children" in text:
        advice.append("Keep it away from children.")
    if "full course" in text:
        advice.append("Finish the whole course even if you feel better.")
    if info["dosage"] is None:
        alerts.append("No dosage found on the label. Follow your doctor's prescription.")
    return alerts, advice


def respond(info):
    alerts, advice = reason(info)
    parts = [f"This is {info['name'] or 'an unrecognised medicine'}"
             + (f", {info['strength']}" if info["strength"] else "")
             + (f" {info['form']}" if info["form"] else "") + "."]
    if info["dosage"]:
        parts.append(f"Dosage: {info['dosage']}.")
    parts += alerts + advice
    return " ".join(parts)


def speak(text, out="label_audio.mp3"):
    """Optional voice output (needs internet for gTTS)."""
    try:
        from gtts import gTTS
        gTTS(text).save(out)
        return out
    except Exception:
        return None


def assistant(path):
    text = read_text(path)
    info = extract_fields(text)
    reply = respond(info)
    print("=" * 80)
    print("Image   :", path)
    print("OCR text:\n  " + "\n  ".join(l for l in text.splitlines() if l.strip()))
    print("Extracted fields:")
    for k, v in info.items():
        print(f"  {k:12}: {v}")
    print("Assistant says:\n ", reply)
    return info, reply


if __name__ == "__main__":
    images = sys.argv[1:] or make_sample_labels()
    print(f"Today's date: {TODAY}")
    for p in images:
        assistant(p)
