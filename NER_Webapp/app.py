from flask import Flask, render_template, request
from model.crf_model import load_trained_model
from utils.preprocessing import preprocess_text
from model.feature_extractor import extract_bert_embeddings, combine_features, sent2features
import re
from datetime import datetime

app = Flask(__name__)
crf_model = load_trained_model()

# Month names list for detection
MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"
]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# Function to detect granular date/day/month/year entities
def detect_date_entities(tokens):
    detected = []
    for tok in tokens:
        tok_lower = tok.lower()
        clean_tok = re.sub(r"(st|nd|rd|th)$", "", tok_lower)  # remove 1st, 2nd endings

        if clean_tok.isdigit() and 1 <= int(clean_tok) <= 31:
            detected.append((tok, "DAY_NUM"))
        elif tok_lower in MONTHS:
            detected.append((tok, "MONTH"))
        elif tok_lower in DAYS:
            detected.append((tok, "DAY_NAME"))
        elif tok.isdigit() and len(tok) == 4 and 1900 <= int(tok) <= datetime.now().year + 50:
            detected.append((tok, "YEAR"))
        elif re.match(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", tok):
            detected.append((tok, "DATE"))
        elif re.match(r"(?:\d{1,2}(st|nd|rd|th)?\s+)?(" + "|".join(MONTHS) + r")(?:\s+\d{4})?", tok_lower):
            detected.append((tok, "DATE"))
        else:
            detected.append((tok, None))
    return detected

@app.route("/", methods=["GET", "POST"])
def index():
    entities = []
    text = ""
    if request.method == "POST":
        text = request.form["text"]
        tokens, _ = preprocess_text(text)

        # Run CRF prediction
        bert_vecs = extract_bert_embeddings(text)
        combined = combine_features(tokens, bert_vecs)
        features = sent2features(combined)
        preds = crf_model.predict([features])[0]

        # Apply granular date/month/year/day detection
        date_entities = detect_date_entities(tokens)
        final_entities = []
        for (token, model_pred), (_, date_pred) in zip(zip(tokens, preds), date_entities):
            if date_pred:  # Override with granular date tags
                final_entities.append((token, date_pred))
            else:
                final_entities.append((token, model_pred))

        entities = final_entities

    return render_template("index.html", text=text, entities=entities)

if __name__ == "__main__":
    app.run(debug=True)
