"""
Dermal Image Classification - Web Application
==============================================
Flask server for differential diagnosis of dermatological conditions.
Provides top-3 predictions with confidence scores and clinical descriptions.
"""

import os
import json
import torch
import torch.nn.functional as F
from torch.amp import autocast
from torchvision import transforms, models
from PIL import Image
from flask import Flask, request, jsonify, render_template
import io

app = Flask(__name__)

# ─── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "dermal_model.pth")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
IMG_SIZE = 300
CONFIDENCE_THRESHOLD = 40.0  # Minimum confidence (%) to consider a valid detection

# Clinical descriptions for differential diagnosis
CLINICAL_INFO = {
    "Eczema": {
        "description": "A chronic inflammatory skin condition causing red, itchy, and dry patches. Often appears on the face, hands, and skin folds.",
        "severity": "Moderate",
        "action": "Consult a dermatologist for prescription-strength treatment."
    },
    "Melanoma": {
        "description": "A serious form of skin cancer that develops from pigment-producing cells (melanocytes). Look for asymmetry, irregular borders, color variation, and diameter > 6mm.",
        "severity": "High — Urgent",
        "action": "⚠️ Seek immediate medical evaluation. Early detection is critical."
    },
    "Atopic Dermatitis": {
        "description": "A chronic, relapsing form of eczema causing intensely itchy, inflamed skin. Often associated with allergies and asthma (atopic triad).",
        "severity": "Moderate",
        "action": "Consult a dermatologist for long-term management plan."
    },
    "Basal Cell Carcinoma (BCC)": {
        "description": "The most common type of skin cancer. Appears as a pearly, waxy bump or flat, flesh-colored lesion. Slow-growing but can be locally invasive.",
        "severity": "High",
        "action": "⚠️ Consult a dermatologist for biopsy and treatment planning."
    },
    "Melanocytic Nevi (NV)": {
        "description": "Common benign moles formed by clusters of melanocytes. Usually round/oval, uniform color, and less than 6mm. Monitor for changes (ABCDE criteria).",
        "severity": "Low",
        "action": "Routine monitoring. Report any changes in size, shape, or color."
    },
    "Benign Keratosis-like Lesions (BKL)": {
        "description": "Non-cancerous skin growths including seborrheic keratoses, solar lentigines, and lichen planus-like keratoses. Usually brown, waxy, stuck-on appearance.",
        "severity": "Low",
        "action": "Generally benign. Cosmetic removal available if desired."
    },
    "Psoriasis pictures Lichen Planus and related diseases": {
        "description": "Chronic autoimmune conditions causing scaly, silvery plaques (psoriasis) or purplish, flat-topped bumps (lichen planus). Can affect skin, nails, and joints.",
        "severity": "Moderate",
        "action": "Consult a dermatologist for systemic or topical therapy."
    },
    "Seborrheic Keratoses and other Benign Tumors": {
        "description": "Common non-cancerous skin growths that appear as brown, black, or pale spots. Waxy, scaly, slightly elevated appearance. Very common in older adults.",
        "severity": "Low",
        "action": "No treatment necessary. Removal for cosmetic reasons is optional."
    },
    "Tinea Ringworm Candidiasis and other Fungal Infections": {
        "description": "Fungal infections causing ring-shaped, red, scaly patches (tinea), white patches (candidiasis), or nail discoloration. Contagious through direct contact.",
        "severity": "Moderate",
        "action": "Treatable with antifungal medications. Consult a doctor for persistent cases."
    },
    "Warts Molluscum and other Viral Infections": {
        "description": "Viral skin infections including warts (HPV), molluscum contagiosum (poxvirus). Appear as small, raised, rough bumps or dome-shaped papules.",
        "severity": "Low to Moderate",
        "action": "Many resolve spontaneously. Treatment options include cryotherapy or topical agents."
    },
}

# ─── Model Loading ─────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
class_names = None


def load_model():
    """Load trained model and class names."""
    global model, class_names

    print(f"Loading model from {MODEL_PATH}...")

    # Load class names
    with open(CLASS_NAMES_PATH, 'r') as f:
        class_names = json.load(f)

    num_classes = len(class_names)

    # Recreate model architecture (EfficientNet-B3)
    model = models.efficientnet_b3(weights=None)
    in_features = model.classifier[1].in_features  # 1536 for B3
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.3),
        torch.nn.Linear(in_features, 512),
        torch.nn.ReLU(),
        torch.nn.Dropout(p=0.2),
        torch.nn.Linear(512, num_classes),
    )

    # Load weights
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"✅ Model loaded! ({num_classes} classes, device: {device})")
    print(f"   Best validation accuracy: {checkpoint.get('val_acc', 'N/A')}")


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict_image(image_bytes):
    """Run inference and return top-3 differential diagnosis."""
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        with autocast("cuda"):
            outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    # Get top-3 predictions
    top3_probs, top3_indices = torch.topk(probabilities, 3)
    top3_probs = top3_probs.cpu().numpy()
    top3_indices = top3_indices.cpu().numpy()

    # Check if top prediction confidence is below threshold
    max_confidence = float(top3_probs[0] * 100)
    if max_confidence < CONFIDENCE_THRESHOLD:
        return None  # No skin condition detected

    results = []
    for i, (prob, idx) in enumerate(zip(top3_probs, top3_indices)):
        name = class_names[idx]
        info = CLINICAL_INFO.get(name, {
            "description": "Clinical information not available.",
            "severity": "Unknown",
            "action": "Consult a dermatologist."
        })
        results.append({
            "rank": i + 1,
            "condition": name,
            "confidence": float(prob * 100),
            "description": info["description"],
            "severity": info["severity"],
            "action": info["action"],
        })

    return results


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        image_bytes = file.read()
        results = predict_image(image_bytes)

        if results is None:
            return jsonify({
                "success": True,
                "no_condition_detected": True,
                "message": "No skin infection or condition detected. The uploaded image does not appear to contain a recognizable dermatological condition. Please upload a clear image of the affected skin area.",
                "disclaimer": "This is an AI-assisted tool for educational purposes only. It does NOT replace professional medical advice. Always consult a qualified dermatologist for diagnosis and treatment."
            })

        return jsonify({
            "success": True,
            "no_condition_detected": False,
            "diagnosis": results,
            "disclaimer": "This is an AI-assisted tool for educational purposes only. It does NOT replace professional medical advice. Always consult a qualified dermatologist for diagnosis and treatment."
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    print("\n🌐 Starting web server at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
