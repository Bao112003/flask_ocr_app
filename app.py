from flask import Flask, request, render_template
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import os
import zipfile

app = Flask(__name__)

# ===============================
# 🔧 Khởi tạo upload folder
# ===============================
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===============================
# 🧩 Giải nén model nếu cần
# ===============================
if not os.path.exists("ocr_model"):
    if os.path.exists("ocr_model.zip"):
        with zipfile.ZipFile("ocr_model.zip", "r") as zip_ref:
            zip_ref.extractall("ocr_model")

# ===============================
# ⚙️ Load model OCR
# ===============================
processor = TrOCRProcessor.from_pretrained("ocr_model")
model = VisionEncoderDecoderModel.from_pretrained("ocr_model")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ===============================
# 🏠 Trang chủ
# ===============================
@app.route('/')
def index():
    return render_template('index.html')

# ===============================
# 📸 API dự đoán OCR
# ===============================
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return render_template('index.html', result="❌ No image uploaded")

    file = request.files['image']
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    # Mở ảnh và chạy OCR
    image = Image.open(path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return render_template('index.html', result=text, image_path=path)

# ===============================
# 🚀 Run app
# ===============================
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
