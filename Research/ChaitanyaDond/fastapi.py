from fastapi import FastAPI, Request
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer
import re

# Define labels
label2id = {"O": 0, "B-EVENT": 1, "I-EVENT": 2, "B-CAUSE": 3, "I-CAUSE": 4}
id2label = {v: k for k, v in label2id.items()}

# Load models
model = torch.load("model100_1.pth", map_location=torch.device("cpu"))
model.eval()

# Tokenizer for event-cause extraction
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# FastAPI app
app = FastAPI(title="Event-Cause Prediction API")

# Request model
class TextInput(BaseModel):
    text: str

# Text cleaner
def clean_text(text):
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

# Event-Cause prediction function
def predict_event_cause(text):
    inputs = tokenizer(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=-1).cpu().numpy()[0]
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"].cpu().numpy()[0])

    event, cause = [], []

    for token, label_id in zip(tokens, predictions):
        label = id2label[label_id]
        if "EVENT" in label:
            event.append(token)
        elif "CAUSE" in label:
            cause.append(token)

    event_text = tokenizer.convert_tokens_to_string(event)
    cause_text = tokenizer.convert_tokens_to_string(cause)

    return {
        "Event": clean_text(event_text),
        "Cause": clean_text(cause_text)
    }

# API route
@app.post("/predict")
async def predict(input_text: TextInput):
    if not input_text.text.strip():
        return {"error": "Empty input text."}
    result = predict_event_cause(input_text.text)
    return result
