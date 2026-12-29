import glob
import json
import os

import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer

fichiers = glob.glob("/kaggle/input/**/train-00000-of-00001.parquet", recursive=True) or ["train-00000-of-00001.parquet"]
df = pd.read_parquet(fichiers[0])


def separate_punc(doc_text):
    return [token.lower() for token in doc_text.split(" ") if token not in '\n\n \n\n\n!"-#$%&()--.*+,-/:;<=>?@[\\]^_`{|}~\t\n ']


for colonne, code, max_len, taille in [("french", "fr", 41, 10734), ("wolof", "wo", 34, 8024)]:
    phrases = df[colonne].dropna().str.replace("\n", " ").str.strip()
    phrases = phrases[phrases.str.split().str.len().between(3, 30)]
    data = "\n".join(phrases.sample(2500, random_state=42))
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([" ".join(separate_punc(data))])
    obtenu = len(tokenizer.word_index) + 1
    print(code, "vocabulaire :", obtenu, "attendu :", taille)
    if obtenu != taille:
        print("ERREUR : le vocabulaire ne correspond pas au modèle", code)
        continue
    os.makedirs(f"models/{code}", exist_ok=True)
    with open(f"models/{code}/vocab.json", "w", encoding="utf-8") as f:
        json.dump({"index_word": tokenizer.index_word, "max_len": max_len - 1, "nom": "BidirectionalGRU"}, f, ensure_ascii=False)
