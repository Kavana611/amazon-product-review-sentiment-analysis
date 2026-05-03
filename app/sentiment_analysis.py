import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# ---------------------------
# Load dataset once
# ---------------------------
data = pd.read_csv(r"C:\Users\kavan\Documents\Mini project2final\data\raw\Reviews.csv")

# ---------------------------
# Load trained model
# ---------------------------
model = load_model(r'C:\Users\kavan\Documents\Mini project2final\scripts\bilstm.h5')

# ---------------------------
# Load tokenizer and label encoder
# ---------------------------
with open(r'C:\Users\kavan\Documents\Mini project2final\scripts\tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

with open(r'C:\Users\kavan\Documents\Mini project2final\scripts\label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Ensure max_len matches your model's training
max_len = 150

# ---------------------------
# Analyze product function
# ---------------------------
def analyze_product(product_id):
    # Filter reviews by ProductId
    product_reviews = data[data['ProductId'] == product_id].copy()

    if product_reviews.empty:
        # Return None if no reviews found
        return None, "Product ID not found or has no reviews.", None

    # Use raw 'Text' column without cleaning
    texts = product_reviews['Text'].astype(str).tolist()

    # Tokenize and pad sequences
    sequences = tokenizer.texts_to_sequences(texts)
    padded_sequences = pad_sequences(sequences, maxlen=max_len)

    # Predict sentiment
    pred_probs = model.predict(padded_sequences, verbose=0)
    pred_classes = np.argmax(pred_probs, axis=1)
    pred_labels = le.inverse_transform(pred_classes)

    # Count sentiment labels
    rating_counts = {
        'Positive': np.sum(pred_labels == 'Positive'),
        'Neutral': np.sum(pred_labels == 'Neutral'),
        'Negative': np.sum(pred_labels == 'Negative'),
    }

    total_reviews = sum(rating_counts.values())
    if total_reviews == 0:
        return None, "No valid reviews found for this product.", None

    # Determine overall rating and recommendation
    if rating_counts['Positive'] / total_reviews > 0.6:
        overall_rating = 'Positive'
        recommendation = "The product is performing excellently 😄. Keep maintaining the quality and service."
    elif rating_counts['Neutral'] / total_reviews > 0.5:
        overall_rating = 'Neutral'
        recommendation = "The product is doing okay 😊. Consider improving aspects as per customer feedback."
    else:
        overall_rating = 'Negative'
        recommendation = "The product has poor reception 😢. Investigate negative reviews, improve quality, support, or pricing."

    # Save sentiment distribution graph
    static_dir = r'C:\Users\kavan\Documents\Mini project2final\app\static'
    os.makedirs(static_dir, exist_ok=True)

    graph_filename = f'sentiment_graph_{product_id}.png'
    graph_path = os.path.join(static_dir, graph_filename)

    plt.figure(figsize=(8, 5))
    plt.bar(rating_counts.keys(), rating_counts.values(), color=['green', 'blue', 'red'])
    plt.xlabel('Sentiment')
    plt.ylabel('Number of Reviews')
    plt.title(f'Sentiment Distribution for Product ID: {product_id}')
    plt.tight_layout()
    plt.savefig(graph_path)
    plt.close('all')

    return overall_rating, recommendation, graph_filename
