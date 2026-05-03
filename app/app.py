import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Paths
MODEL_PATH = r"C:\Users\kavan\Documents\Mini project2final\scripts\bilstm.h5"
TOKENIZER_PATH = r"C:\Users\kavan\Documents\Mini project2final\scripts\tokenizer.pkl"
LABEL_ENCODER_PATH = r"C:\Users\kavan\Documents\Mini project2final\scripts\label_encoder.pkl"

print("Loading model...")
model = load_model(MODEL_PATH)

# Load tokenizer (from pickle)
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# Load label encoder
with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

# Set MAXLEN (hardcoded since no preproc)
MAXLEN = 150

def classify_text(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAXLEN, padding="post", truncating="post")

    pred = model.predict(padded)
    label_idx = int(np.argmax(pred, axis=1)[0])
    confidence = float(np.max(pred))

    label = label_encoder.inverse_transform([label_idx])[0]
    return label, confidence

# Flask app
app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Sentiment Analysis</title>
</head>
<body style="font-family: Arial, sans-serif; text-align: center; margin-top: 50px;">
    <h2>Amazon Review Sentiment Analysis (BiLSTM)</h2>
    <form method="POST">
        <textarea name="text" rows="4" cols="50" placeholder="Enter a review..."></textarea><br><br>
        <input type="submit" value="Classify">
    </form>
    {% if result %}
        <h3>Prediction: {{ result }} (Confidence: {{ confidence }}%)</h3>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result, confidence = None, None
    if request.method == "POST":
        text = request.form["text"]
        result, conf = classify_text(text)
        confidence = round(conf * 100, 2)
    return render_template_string(HTML_TEMPLATE, result=result, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
