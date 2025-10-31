from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
import streamlit as st
import time
from streamlit_extras.add_vertical_space import add_vertical_space
import re


model = torch.load("model100_1.pth", map_location=torch.device("cpu"))

label2id = {"O": 0, "B-EVENT": 1, "I-EVENT": 2, "B-CAUSE": 3, "I-CAUSE": 4}
id2label = {v: k for k, v in label2id.items()}

def clean_text(text):
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)  # Remove text inside brackets (both [] and ())
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)  # Remove special characters
    text = re.sub(r"\s+", " ", text).strip()  # Remove extra spaces
    return text.lower()  # Convert to lowercase


def predict_event_cause(text):
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    inputs = tokenizer(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
    
    predictions = torch.argmax(outputs.logits, dim=-1).cpu().numpy()[0]
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"].cpu().numpy()[0])

    event = []
    cause = []

    for token, label_id in zip(tokens, predictions):
        label = id2label[label_id]
        if "EVENT" in label:
            event.append(token)
        elif "CAUSE" in label:
            cause.append(token)

    event_text = tokenizer.convert_tokens_to_string(event)
    cause_text = tokenizer.convert_tokens_to_string(cause)

    # Clean extracted text
    cleaned_event = clean_text(event_text)
    cleaned_cause = clean_text(cause_text)

    return {"Event": cleaned_event, "Cause": cleaned_cause}

st.set_page_config(page_title="Event-Cause Prediction", page_icon="🔍", layout="centered")

st.markdown(
    """
    <style>
        .main {background-color: #f4f4f4;}
        .stTextArea textarea {border-radius: 10px; border: 1px solid #ccc;}
        .stButton button {border-radius: 10px; font-size: 18px; padding: 10px 20px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔍 Event-Cause Prediction App")
st.write("Enter a text passage, and the model will extract events and their causes.")

add_vertical_space(1)

user_input = st.text_area("✏️ Enter your text here:", height=150)

if st.button("🚀 Predict"):
    if user_input.strip():
        with st.spinner("Processing..."):
            time.sleep(1)  # Simulating a loading effect
            result = predict_event_cause(user_input)
        
        st.success("✅ Prediction Complete!")
        
        st.markdown(
            f"""
            <div style="padding: 10px; border-radius: 10px; background-color: #51aef3;">
                <h4>📌 Extracted Event:</h4>
                <p style="font-size: 18px; font-weight: bold; color: #1565c0;">{result['Event']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        st.markdown(
            f"""
            <div style="padding: 10px; border-radius: 10px; background-color: #7BC55E;">
                <h4>🔥 Extracted Cause:</h4>
                <p style="font-size: 18px; font-weight: bold; color: #c62828;">{result['Cause']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("⚠️ Please enter some text for prediction.")
