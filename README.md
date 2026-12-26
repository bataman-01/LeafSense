# LeafSense

A web app that recognises plant leaf diseases from a photo, built with EfficientNetB0 (transfer learning) and Flask.

## Features
- Classifies 38 classes (healthy and diseased) across 14 crops
- Shows the top 3 predictions with scores
- Gives the likely cause and suggested action
- Warns when confidence is low
- Drag-and-drop upload, dark mode and mobile layout

## Results
Test accuracy: **98.36%** on 7,013 images.

Weaker classes:

| Class | Metric |
|---|---|
| Corn gray leaf spot | Recall 0.86 |
| Tomato early blight | Recall 0.91 |
| Tomato target spot | Precision 0.88 |

## Run locally
Tested with TensorFlow 2.20.0 and Keras 3.12.4.

```bash
git clone https://github.com/bataman-01/LeafSense.git
cd LeafSense
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python final.py
```

Open http://127.0.0.1:5000 and upload a leaf photo.

## Evaluate the model
The dataset is not included. Place test images in `dataset/test/<class_name>/`, then run:

```bash
python evaluate_model.py
```

## Files
- `final.py`: Flask app and prediction
- `efficientnet_model.ipynb`: model training
- `evaluate_model.py`: test metrics
- `plant_disease.json`: cause and action for each class

## Limitations
- Accuracy was measured on the test split. Real field photos may give lower accuracy.
- The leaf check is a simple colour filter and can be fooled.
- The model can be wrong even with a high score. Confirm with an agricultural expert before treating crops.

## Author
Aman Mahra, MCA, GBPUAT
