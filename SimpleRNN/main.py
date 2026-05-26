# Step1 : Import Libraries and load the model
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# Load the IMDB dataset
word_index = imdb.get_word_index()
reverse_word_index = {value: key for (key, value) in word_index.items()}

# Load the pre-trained model
model = load_model('simplernn_imdb.h5')

# Step2 Helper function to decode reviews and preprocess input text
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]  # 2 is for unknown words
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review


## Streamlit app
import streamlit as st
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review to predict its sentiment (Positive/Negative).")

# User input
user_input = st.text_area("Movie Review", "Type your review here...")

if st.button("Predict Sentiment"):

    prepocessed_review = preprocess_text(user_input)

    ## Make prediction
    prediction = model.predict(prepocessed_review)
    sentiment = 'Positive' if prediction[0][0] >= 0.5 else 'Negative'

    st.write(f"Predicted Sentiment: {sentiment}")
    st.write(f"Confidence: {prediction[0][0]:.2f}")
else:
    st.write("Please enter a review and click the button to predict sentiment.")