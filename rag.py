import os
from dotenv import load_dotenv
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()
cle_api = os.getenv("GROQ_API_KEY")

# --- Initialisation faite UNE SEULE FOIS au démarrage du serveur ---
modele = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("cours_ia")


def decouper_en_chunks(texte, taille=500, overlap=50):
    debut = 0
    chunks = []
    while debut < len(texte):
        fin = debut + taille
        chunks.append(texte[debut:fin])
        debut += taille - overlap
    return chunks


def indexer_pdf(chemin_fichier, nom_fichier):
    reader = PdfReader(chemin_fichier)
    chunks = []
    metadonnees = []

    for num_page, page in enumerate(reader.pages, start=1):
        texte_page = page.extract_text()
        for c in decouper_en_chunks(texte_page):
            chunks.append(c)
            metadonnees.append({"source": nom_fichier, "page": num_page})

    embeddings = modele.encode(chunks)

    collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadonnees,
        ids=[f"{nom_fichier}_chunk_{i}" for i in range(len(chunks))]
    )

    return len(chunks)


def repondre_question(question):
    embedding_question = modele.encode([question]).tolist()

    resultats = collection.query(
        query_embeddings=embedding_question,
        n_results=3
    )

    print("--- CHUNKS RÉCUPÉRÉS ---")

    chunks_pertinents = resultats["documents"][0]
    metadonnees_pertinentes = resultats["metadatas"][0]

    morceaux_contexte = []
    for doc, meta in zip(chunks_pertinents, metadonnees_pertinentes):
        morceaux_contexte.append(f"[Source: {meta['source']}, page {meta['page']}]\n{doc}")

    contexte = "\n\n".join(morceaux_contexte)

    prompt = f"""Réponds à la question en te basant UNIQUEMENT sur le contexte fourni ci-dessous.
Cite la source (fichier + page) utilisée dans ta réponse.
Si le contexte ne contient pas la réponse, dis-le clairement.

Contexte :
{contexte}

Question : {question}

Réponse :"""

    headers = {
        "Authorization": f"Bearer {cle_api}",
        "Content-Type": "application/json"
    }

    donnees = {
    "model": "openai/gpt-oss-120b",
    "messages": [{"role": "user", "content": prompt}]
}

    reponse = requests.post("https://api.groq.com/openai/v1/chat/completions", json=donnees, headers=headers)
    resultat = reponse.json()
    return resultat["choices"][0]["message"]["content"]