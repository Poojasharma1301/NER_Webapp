import os
import joblib
import sklearn_crfsuite
from tqdm import tqdm
import traceback

from utils.load_conll_data import load_conll_data
from utils.preprocessing import preprocess_text
from model.feature_extractor import extract_bert_embeddings, combine_features, sent2features

print("📥 Loading dataset...")
X, y = [], []
sentences, labels = load_conll_data()

print(f"Total sentences: {len(sentences)}")

for idx, (sent, label_seq) in enumerate(tqdm(zip(sentences, labels), total=len(sentences), desc="Processing")):
    try:
        # Preprocess sentence and extract tokens
        tokens, _ = preprocess_text(sent)

        # Get BERT embeddings
        bert_vecs = extract_bert_embeddings(sent)

        # Combine handcrafted + BERT features
        combined = combine_features(tokens, bert_vecs)

        # Final CRF-compatible feature format
        features = sent2features(combined)

        # Align features and labels
        min_len = min(len(features), len(label_seq))
        if min_len == 0:
            continue

        X.append(features[:min_len])
        y.append(label_seq[:min_len])

    except Exception as e:
        traceback.print_exc()
        print(f"⚠️ Error in sentence {idx}: {e}")

print(f"Total samples used: {len(X)}")

print("Training CRF model...")
crf = sklearn_crfsuite.CRF()
crf.fit(X, y)

# Ensure save path exists
os.makedirs("ner_webapp/model", exist_ok=True)

print("Saving model...")
joblib.dump(crf, "ner_webapp/model/ner_crf.pkl")
print("Model saved at ner_webapp/model/ner_crf.pkl")
