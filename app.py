import base64
import io
import json
import logging
import time
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image, ImageStat, ImageEnhance
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

def preprocess_image(base64_image: str, max_size: int = 1020) -> tuple[str, float]:
    """Preprocess image: resize, compress, check brightness, auto-adjust if needed, enhance contrast."""
    try:
        start_time = time.time()
        image_data = base64.b64decode(base64_image)
        image = Image.open(io.BytesIO(image_data))

        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize if larger than max_size
        width, height = image.size
        if width > max_size or height > max_size:
            ratio = min(max_size / width, max_size / height)
            new_size = (int(width * ratio), int(height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            logger.info(f"Resized image from {width}x{height} to {new_size[0]}x{new_size[1]}")

        stat = ImageStat.Stat(image)
        brightness = stat.mean[0]
        logger.info(f"Image brightness: {brightness}")

        if brightness < 100:
            logger.info("Brightness < 100, auto-adjusting brightness and contrast")
            brightness_factor = 150 / max(brightness, 1)
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness_factor)

        contrast_enhancer = ImageEnhance.Contrast(image)
        image = contrast_enhancer.enhance(1.5)

        output_buffer = io.BytesIO()
        image.save(output_buffer, format='JPEG', quality=85)
        processed_base64 = base64.b64encode(output_buffer.getvalue()).decode('utf-8')

        elapsed = time.time() - start_time
        return processed_base64, elapsed
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}")
        raise

def ocr_stage(base64_image: str) -> tuple[str, float]:
    """Stage 1: Call OCR LLM to extract text from image."""
    try:
        start_time = time.time()
        payload = {
            "model": "LightOnOCR-2-1B-ocr-soup",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract all text visible in this image. Return only the extracted text."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]
                }
            ]
        }

        response = requests.post(
            "http://ocr:8080/v1/chat/completions",
            json=payload,
            timeout=300
        )
        response.raise_for_status()
        data = response.json()

        raw_text = data["choices"][0]["message"]["content"]
        logger.info(f"OCR raw output: {raw_text}")

        elapsed = time.time() - start_time
        return raw_text.strip(), elapsed
    except Exception as e:
        logger.error(f"OCR stage failed: {e}")
        raise

def cleanup_stage(raw_text: str) -> tuple[dict, float]:
    """Stage 2: Call cleanup LLM to extract CNP and last name."""
    try:
        start_time = time.time()
        prompt = f"""You are an expert OCR cleanup assistant. Your task is to correct OCR-induced errors and extract identity card fields.

CLEANUP RULES:
1. Fix obvious OCR typos (e.g., 'rn' misread as 'm', '0' misread as 'O', '1' misread as 'l' or 'I')
2. Rejoin words split arbitrarily across line breaks
3. Preserve the original structure and line breaks
4. DO NOT add new content or rewrite sentences

EXTRACTION TASK - Find and extract these 3 fields:

1. CNP (Cod Numeric Personal):
   - Appears after "CNP" label
   - Exactly 13 consecutive digits
   - Extract ONLY the 13 digits, ignore trailing text

2. NUME (Last Name / Nom / Family name):
   - Appears AFTER the label: "Nume", "Nom", or "Last name"
   - On Romanian IDs, this is typically in ALL CAPS
   - This is the FAMILY NAME / SURNAME

3. PRENUME (First Name / Prenom / Given name):
   - Appears AFTER the label: "Prenume", "Prenom", or "First name"
   - This is the GIVEN NAME / FIRST NAME
   - Usually comes AFTER the last name on the card

FIELD ORDER ON ROMANIAN ID:
The fields appear in this order: CNP → NUME (Last Name) → PRENUME (First Name)

RESPONSE FORMAT - Return ONLY valid JSON:
{{"cnp": "13_digits_or_null", "last_name": "family_name_or_null", "first_name": "given_name_or_null"}}

CONFIDENCE RULE:
- Only include a field if you are confident you found the correct label and value
- If uncertain, use null for that field

OCR INPUT TEXT (preserve line breaks):
{raw_text}"""

        payload = {
            "model": "default",
            "messages": [{"role": "user", "content": prompt}]
        }

        response = requests.post(
            "http://text:8080/v1/chat/completions",
            json=payload,
            timeout=300
        )
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"]["content"]
        logger.info(f"Cleanup stage raw output: {content}")

        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        if json_start != -1 and json_end > json_start:
            json_str = content[json_start:json_end]
            result = json.loads(json_str)
        else:
            result = json.loads(content)

        elapsed = time.time() - start_time
        return result, elapsed
    except Exception as e:
        logger.error(f"Cleanup stage failed: {e}")
        raise

def validate_cnp(cnp: str) -> bool:
    """Validate CNP is exactly 13 digits."""
    if not cnp:
        return False
    return len(cnp) == 13 and cnp.isdigit()

@app.route('/upload', methods=['POST'])
def upload():
    """Handle image upload and OCR processing."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Missing request body"}), 400

        filedata = data.get('image') or data.get('filedata')
        if not filedata:
            return jsonify({"error": "Missing 'image' or 'filedata' in request"}), 400

        if ',' in filedata:
            filedata = filedata.split(',', 1)[1]

        logger.info("Starting image preprocessing")
        processed_image, img_time = preprocess_image(filedata)

        logger.info("Starting OCR stage")
        raw_ocr, ocr_time = ocr_stage(processed_image)

        logger.info("Starting cleanup stage")
        cleanup_result, cleanup_time = cleanup_stage(raw_ocr)

        cnp = cleanup_result.get('cnp', '')
        last_name = cleanup_result.get('last_name', '')
        first_name = cleanup_result.get('first_name', '')

        if not validate_cnp(cnp):
            logger.warning(f"Invalid CNP: {cnp}")
            cnp = None

        result = {
            "cnp": cnp,
            "last_name": last_name,
            "first_name": first_name,
            "raw_ocr": raw_ocr,
            "timings": {
                "image_processing": round(img_time, 2),
                "ocr_inference": round(ocr_time, 2),
                "text_cleanup": round(cleanup_time, 2),
                "total": round(img_time + ocr_time + cleanup_time, 2)
            }
        }

        logger.info(f"Final result: {result}")
        return jsonify(result)

    except Exception as e:
        logger.exception("Error processing upload")
        return jsonify({"error": str(e)}), 500

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)
