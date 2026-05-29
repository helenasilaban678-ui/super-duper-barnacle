import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from collections import Counter
from itertools import combinations
from math import log

st.set_page_config(page_title="Kemiripan Dokumen", layout="wide")
st.title("📄 Aplikasi Analisis Kemiripan Dokumen")
st.caption("Implementasi Matematika Terapan: Himpunan, Kombinatorika, Boolean, Matriks, Determinan, Vektor")

# Fungsi preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.split()

# 1. HIMPUNAN: Union & Intersection
def himpunan_ops(doc1, doc2):
    set1, set2 = set(doc1), set(doc2)
    union = set1.union(set2)
    inter = set1.intersection(set2)
    jaccard = len(inter)/len(union) if union else 0
    return set1, set2, union, inter, jaccard

# 2. KOMBINATORIKA: Bigram + C(n,2)
def kombinatorika(doc):
    bigrams = list(zip(doc, doc[1:]))
    n = len(set(doc))
    comb = n*(n-1)//2 # C(n,2)
    return bigrams, comb

# 3. BOOLEAN 3 variabel: A=ada di doc1, B=ada di doc2, C=jaccard>0.3
def boolean_sederhana(A, B, C):
    # F = A'B C + A B' C + A B C' + A B C -> disederhanakan jadi F = A C + B C
    F = (A and C) or (B and C)
    return F, "F = A·C + B·C" # hasil penyederhanaan

# 4. MATRIKS + 5. DETERMINAN: TF-IDF
def buat_tfidf(docs):
    vocab = sorted(list(set([w for d in docs for w in d])))
    N = len(docs)

    # Hitung DF
    df = {w: sum(1 for d in docs if w in d) for w in vocab}

    # Matriks TF-IDF
    matrix = []
    for doc in docs:
        tf = Counter(doc)
        row = []
        for w in vocab:
            tf_val = tf[w]/len(doc) if doc else 0
            idf_val = log(N/df[w]) if df[w] > 0 else 0
            row.append(tf_val * idf_val)
        matrix.append(row)

    mat = np.array(matrix)
    det = np.linalg.det(mat @ mat.T) # determinan Gram matrix
    return vocab, mat, det

# 6. VEKTOR: Cosine Similarity
def cosine_sim(v1, v2):
    dot = np.dot(v1, v2)
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    return dot/(norm1*norm2) if norm1*norm2!= 0 else 0

# UI Input
col1, col2 = st.columns(2)
with col1:
    doc1 = st.text_area("Dokumen 1", "Matematika terapan digunakan untuk menyelesaikan masalah nyata")
with col2:
    doc2 = st.text_area("Dokumen 2", "Matematika terapan dipakai menyelesaikan problem di dunia nyata")

if st.button("Hitung Kemiripan"):
    d1 = preprocess(doc1)
    d2 = preprocess(doc2)

    st.header("1. Himpunan")
    set1, set2, union, inter, jaccard = himpunan_ops(d1, d2)
    st.latex(r"Jaccard = \frac{|A ∩ B|}{|A ∪ B|}")
    st.write(f"$|A| = {len(set1)},\ |B| = {len(set2)},\ |A∪B| = {len(union)},\ |A∩B| = {len(inter)}$")
    st.success(f"Jaccard Similarity = {jaccard:.3f}")

    st.header("2. Kombinatorika")
    bigrams, comb = kombinatorika(d1+d2)
    st.write(f"Jumlah bigram unik: {len(set(bigrams))}")
    st.write(f"Kemungkinan pasangan kata C(n,2) dari {len(set(d1+d2))} kata unik = {comb}")

    st.header("3. Boolean 3 Variabel")
    A = len(set1) > 0
    B = len(set2) > 0
    C = jaccard > 0.3
    F, rumus = boolean_sederhana(A, B, C)
    st.latex(r"F(A,B,C)")
    st.write(f"A: ada kata di doc1 = {A}, B: ada kata di doc2 = {B}, C: Jaccard>0.3 = {C}")
    st.write(f"Rumus sederhana: {rumus}")
    st.info(f"Hasil F = {F} → Dokumen {'mirip' if F else 'tidak mirip'} menurut logika Boolean")

    st.header("4. Matriks TF-IDF + 5. Determinan")
    vocab, mat, det = buat_tfidf([d1, d2])
    df_tfidf = pd.DataFrame(mat, columns=vocab, index=["Doc1", "Doc2"])
    st.dataframe(df_tfidf.round(3))
    st.latex(r"TF-IDF = TF \times \log\frac{N}{DF}")
    st.write(f"Determinan Gram Matrix = {det:.6f}")
    st.write("Interpretasi: Determinan ≠ 0 → vektor dokumen bebas linear, solusi unik")

    st.header("6. Vektor - Cosine Similarity")
    cos = cosine_sim(mat[0], mat[1])
    st.latex(r"\cos\theta = \frac{A \cdot B}{\|A\|\|B\|}")
    st.success(f"Cosine Similarity = {cos:.3f} → Kemiripan {cos*100:.1f}%")

    st.header("7. Visualisasi Grafik")
    fig, ax = plt.subplots()
    ax.bar(["Jaccard", "Cosine"], [jaccard, cos], color=['orange','blue'])
    ax.set_ylim(0,1)
    ax.set_ylabel("Nilai Kemiripan")
    for i,v in enumerate([jaccard, cos]):
        ax.text(i, v+0.02, f"{v:.3f}", ha='center')
    st.pyplot(fig)

    st.balloons()