from transformers import BertTokenizer, BertModel
import torch
import numpy as np

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased')

'''
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained('prajjwal1/bert-tiny')
bert_model = AutoModel.from_pretrained('prajjwal1/bert-tiny')
'''

def extract_bert_embeddings(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = bert_model(**inputs)
    return outputs.last_hidden_state.squeeze(0).detach().numpy()

def combine_features(tokens, embeddings):
    features = []
    for i, token in enumerate(tokens):
        combined = {
            "word": token,
            "prefix": token[:3],
            "suffix": token[-3:],
            "isupper": token.isupper(),
            "istitle": token.istitle(),
            "isdigit": token.isdigit(),
            "bert": embeddings[i] if i < len(embeddings) else np.zeros(768)
        }
        features.append(combined)
    return features


def sent2features(sent):
    return [
        {
            "word.lower()": token["word"].lower(),
            "prefix": token["prefix"],
            "suffix": token["suffix"],
            "isupper": token["isupper"],
            "istitle": token["istitle"],
            "isdigit": token["isdigit"],
            "bert_mean": token["bert"].mean()  # Flattened BERT vector
        }
        for token in sent
    ]
