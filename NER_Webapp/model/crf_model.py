import pickle

def load_trained_model(model_path="model/ner_crf.pkl"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model
