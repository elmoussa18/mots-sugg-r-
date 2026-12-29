import html
import json
import os
import re

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Auto-complétion Wolof & Français", page_icon=":material/edit_note:")

DOSSIER = os.path.dirname(os.path.abspath(__file__))

EXEMPLES = {
    "wo": ["Nanga def", "Maa ngi", "Dama bëgg", "Li nga", "Ndax mën nga"],
    "fr": ["Je ne", "Il y a", "Nous avons", "C'est une", "Est-ce que"],
}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
@import url('https://cdn.jsdelivr.net/npm/remixicon@4.6.0/fonts/remixicon.css');

:root {--nuit: #14123a; --orange: #ff6b00;}
.stApp {background: var(--nuit);}
.stApp, .stApp input, .stApp button p {font-family: 'Poppins', sans-serif;}
header[data-testid="stHeader"] {background: transparent;}
.stApp label p, .stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stCaptionContainer"] p {color: white;}

.banniere {background: var(--orange); border-radius: 18px; padding: 32px 20px;
           text-align: center; margin-bottom: 24px;}
.banniere h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.stApp .banniere p {color: var(--nuit); font-weight: 600; margin: 8px 0 0;}
.banniere i {font-size: 2.6rem; color: var(--nuit);}

.titre {font-weight: 600; color: white; margin: 14px 0 6px;}
.titre i {color: var(--orange); margin-right: 8px;}

.stApp button[data-baseweb="tab"][aria-selected="true"] p {color: var(--orange);}
[data-baseweb="tab-highlight"] {background: var(--orange);}

.stApp .stButton button {background: transparent; border: 1.5px solid var(--orange);
                         border-radius: 10px;}
.stApp .stButton button p, .stApp .stButton button span {color: white;}
.stApp .stButton button:hover, .stApp .stButton button[kind="primary"] {background: var(--orange);}

.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"] {background: white; border-radius: 10px;}
.stApp input {background: white; color: var(--nuit); -webkit-text-fill-color: var(--nuit);}

.puce {display: inline-block; border: 1.5px solid var(--orange); color: white;
       border-radius: 999px; padding: 6px 16px; margin: 4px; font-weight: 600;}
.resultat {background: white; color: var(--nuit); border-left: 8px solid var(--orange);
           border-radius: 12px; padding: 20px; font-size: 1.25rem; font-weight: 600;}
</style>
"""


def titre(icone, texte):
    st.markdown(f'<div class="titre"><i class="{icone}"></i>{texte}</div>', unsafe_allow_html=True)


def chemin_modele(code):
    for nom in ("model.keras", "model.h5"):
        chemin = os.path.join(DOSSIER, "models", code, nom)
        if os.path.exists(chemin):
            return chemin
    return None


@st.cache_resource
def charger(code):
    model = load_model(chemin_modele(code), compile=False)
    with open(os.path.join(DOSSIER, "models", code, "vocab.json"), encoding="utf-8") as f:
        return model, json.load(f)


def nettoyer(texte):
    texte = texte.lower().replace("’", "'")
    texte = re.sub(r"[^\w\s'-]|[\d_]", " ", texte)
    return [m.strip("'-") for m in texte.split() if m.strip("'-")]


def probabilites(texte, model, v):
    word_index = {m: int(i) for i, m in v["index_word"].items()}
    seq = [word_index[m] for m in nettoyer(texte) if m in word_index]
    p = model.predict(pad_sequences([seq], maxlen=v["max_len"]), verbose=0)[0]
    p[0] = 0
    if v["index_word"]["1"] == "<oov>":
        p[1] = 0
    return p


def choisir_exemple(code, exemple):
    st.session_state[f"t_{code}"] = exemple


def autocompletion(code):
    if chemin_modele(code) is None or not os.path.exists(os.path.join(DOSSIER, "models", code, "vocab.json")):
        st.warning(f"Il manque le modèle ou vocab.json dans models/{code}/")
        return
    model, v = charger(code)

    titre("ri-lightbulb-line", "Essayez un exemple")
    colonnes = st.columns(len(EXEMPLES[code]))
    for colonne, exemple in zip(colonnes, EXEMPLES[code]):
        colonne.button(exemple, key=f"ex_{code}_{exemple}", width="stretch",
                       on_click=choisir_exemple, args=(code, exemple))

    texte = st.text_input("Début de phrase", key=f"t_{code}", placeholder="Écrivez ici...")
    n = st.slider("Nombre de mots à ajouter", 1, 20, 5, key=f"n_{code}")

    if st.button("Compléter", icon=":material/auto_awesome:", key=f"b_{code}", type="primary", width="stretch"):
        if not texte.strip():
            st.info("Écrivez d'abord un début de phrase.")
            return
        with st.spinner("Génération en cours..."):
            p = probabilites(texte, model, v)
            puces = "".join(f'<span class="puce">{html.escape(v["index_word"][str(i)])}</span>'
                            for i in np.argsort(p)[::-1][:5])
            for _ in range(n):
                texte += " " + v["index_word"][str(int(np.argmax(probabilites(texte, model, v))))]
        titre("ri-list-check-2", "Mots suivants probables")
        st.markdown(puces, unsafe_allow_html=True)
        titre("ri-quill-pen-line", "Phrase complétée")
        st.markdown(f'<div class="resultat">{html.escape(texte)}</div>', unsafe_allow_html=True)
    st.caption(f"Modèle utilisé : {v['nom']}")


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown('<div class="banniere"><i class="ri-quill-pen-line"></i><h1>Auto-complétion de texte</h1>'
            '<p>Deep Learning en wolof et en français</p></div>', unsafe_allow_html=True)

onglet_wo, onglet_fr = st.tabs(["Wolof", "Français"])
with onglet_wo:
    autocompletion("wo")
with onglet_fr:
    autocompletion("fr")