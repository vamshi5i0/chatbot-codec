import json
import random
import re

# Try to import nltk, but don't crash if it's not installed.
try:
    import nltk
    nltk.download('punkt', quiet=True)
except Exception:
    print("Warning: NLTK not available. Continuing without it. "
          "Install with `pip install nltk` if you want full tokenization support.")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

intents = {
    "intents": [
        {
            "tag": "greeting",
            "patterns": ["hi", "hello", "hey", "good morning", "good evening"],
            "responses": ["Hello! How can I assist you today?", "Hi there! How can I help you?"]
        },
        {
            "tag": "order_status",
            "patterns": ["where is my order", "track order", "order status", "my package"],
            "responses": ["Sure, please provide your order ID.", "I can help track your order. What's the order number?"]
        },
        {
            "tag": "return_policy",
            "patterns": ["return policy", "can i return my item", "refund", "return product"],
            "responses": ["You can return any product within 30 days.", "Our return policy allows returns within 30 days of purchase."]
        },
        {
            "tag": "goodbye",
            "patterns": ["bye", "goodbye", "see you"],
            "responses": ["Goodbye! Have a great day!", "See you again!"]
        }
    ]
}

patterns = []
responses = []

# Simple preprocessing function to keep vectorization consistent without needing NLTK.
def preprocess_text(text):
    text = text.lower()
    # remove punctuation except keep numbers/letters and spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(preprocess_text(pattern))
        responses.append(random.choice(intent["responses"]))

# Fit TF-IDF vectorizer on preprocessed patterns
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

def get_response(user_input):
    user_input_processed = preprocess_text(user_input)
    user_vec = vectorizer.transform([user_input_processed])
    similarity = cosine_similarity(user_vec, X)

    idx = similarity.argmax()
    score = similarity[0][idx]

    if score < 0.2:
        return "I'm sorry, I didn't understand. Can you rephrase?"

    return responses[idx]

print("Customer Service Chatbot Activated! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break
    print("Bot:", get_response(user_input))
