
import os
import json
import uuid
import tempfile
import zipfile
import numpy as np
import tensorflow as tf

from flask import Flask, redirect, render_template, request, url_for
from PIL import Image, UnidentifiedImageError

from PIL import ImageOps
from tensorflow.keras.applications.efficientnet import preprocess_input


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

MODEL_PATH = os.path.join(
    BASE_DIR, "final_plant_disease_model001.keras"
)
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
DISEASE_INFO_PATH = os.path.join(BASE_DIR, "plant_disease.json")

IMG_SIZE = (224, 224)
NUM_CLASSES = 38
CONFIDENCE_THRESHOLD = 70.0

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}

# The saved model contains settings that this Keras version rejects.
# Remove them from a temporary copy; the original file is not changed.
UNSUPPORTED = {"input_axes", "output_axes", "renorm",
               "renorm_clipping", "renorm_momentum"}


def clean(node):
    if isinstance(node, dict):
        return {k: clean(v) for k, v in node.items()
                if k not in UNSUPPORTED
                and not (k == "quantization_config" and v is None)}
    if isinstance(node, list):
        return [clean(v) for v in node]
    return node


def load_compatible_model(path):
    with tempfile.TemporaryDirectory() as folder:
        copy = os.path.join(folder, "model.keras")
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(copy, "w") as dst:
            for name in src.namelist():
                data = src.read(name)
                if name == "config.json":
                    data = json.dumps(clean(json.loads(data)))
                dst.writestr(name, data)
        return tf.keras.models.load_model(copy, compile=False)


model = load_compatible_model(MODEL_PATH)


with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

with open(DISEASE_INFO_PATH, "r", encoding="utf-8") as f:
    disease_info = json.load(f)

if model.output_shape[-1] != len(class_names):
    raise ValueError(
        f"Model outputs {model.output_shape[-1]} classes, "
        f"but class_names.json contains {len(class_names)}."
    )

if len(class_names) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} class names, found {len(class_names)}."
    )

print("Disease model loaded:", MODEL_PATH)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

def normalise(name):
    """Make class names and plant_disease.json names comparable."""
    name = name.replace("_(including_sour)", "").replace("_(maize)", "")
    return name.rstrip("_")


info_by_name = {normalise(i["name"]): i for i in disease_info}


def pretty(label):
    plant, _, condition = label.partition("___")
    clean = lambda t: " ".join(t.replace("_", " ").split())
    return clean(plant), clean(condition)


def looks_like_leaf(img):
    """Rough colour check: enough green, yellow or brown pixels.
    It blocks obvious non-leaf images but is not a real leaf detector."""
    hsv = np.array(img.resize((128, 128)).convert("HSV"), dtype=float)
    hue = hsv[..., 0] * 360 / 255
    mask = (hue >= 15) & (hue <= 170) & (hsv[..., 1] > 50) & (hsv[..., 2] > 40)
    return mask.mean() >= 0.15


def show(**context):
    return render_template("home.html", **context)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def home():
    return show()


@app.route("/upload", methods=["GET"])
def upload_page():
    return redirect(url_for("home"))


@app.route("/upload", methods=["POST"])
def upload():
    img_file = request.files.get("img")
    if not img_file or not img_file.filename:
        return show(error="Choose a leaf photo first.")
    if not allowed_file(img_file.filename):
        return show(error="Use a JPG, PNG, WEBP or BMP image.")

    try:
        with Image.open(img_file.stream) as uploaded:
            # Apply phone rotation before the model sees the photo.
            img = ImageOps.exif_transpose(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return show(error="That file could not be read as an image.")

    filename = f"{uuid.uuid4().hex}.jpg"
    img.save(os.path.join(UPLOAD_FOLDER, filename), "JPEG", quality=92)
    image_url = url_for("static", filename=f"uploads/{filename}")

    if not looks_like_leaf(img):
        return show(image_url=image_url,
                    error="This does not look like a leaf. Try a close-up of one leaf.")

    try:
        # Bilinear matches image_dataset_from_directory used in training.
        arr = np.array(img.resize(IMG_SIZE, Image.BILINEAR), dtype="float32")[None]
        preds = model.predict(preprocess_input(arr), verbose=0)[0]
    except Exception:
        app.logger.exception("Prediction failed")
        return show(image_url=image_url,
                    error="Prediction failed. See the terminal for details.")

    top = []
    for i in np.argsort(preds)[::-1][:3]:
        plant, condition = pretty(class_names[i])
        top.append({"plant": plant, "condition": condition,
                    "score": round(float(preds[i]) * 100, 1)})

    label = class_names[int(np.argmax(preds))]
    info = info_by_name.get(normalise(label), {
        "cause": "No information available.",
        "cure": "Consult a local agricultural expert."})

    return show(image_url=image_url, top=top, info=info,
                healthy=label.endswith("healthy"),
                unsure=float(np.max(preds)) * 100 < CONFIDENCE_THRESHOLD)


@app.errorhandler(413)
def file_too_large(error):
    return show(error="The image is too large. The limit is 10 MB."), 413


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
