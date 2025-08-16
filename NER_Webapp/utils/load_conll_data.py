from datasets import load_dataset

def load_conll_data():
    dataset = load_dataset("conll2003", split="train", trust_remote_code=True,)
    label_list = dataset.features["ner_tags"].feature.names
    texts, labels = [], []
    for item in dataset:
        tokens = item["tokens"]
        ner_tags = item["ner_tags"]
        label_names = [label_list[tag] for tag in ner_tags]
        texts.append(" ".join(tokens))
        labels.append(label_names)
    return texts, labels
