from fastapi import FastAPI, UploadFile
from pydantic import BaseModel
from rag import repondre_question, indexer_pdf
import shutil

app = FastAPI()

class Question(BaseModel):
    texte: str

@app.get("/")
def accueil():
    return {"message": "Assistant de révision en ligne"}

@app.post("/ask")
def poser_question(question: Question):
    reponse = repondre_question(question.texte)
    return {"reponse": reponse}

@app.post("/upload")
def uploader_pdf(fichier: UploadFile):
    chemin_temporaire = f"temp_{fichier.filename}"
    with open(chemin_temporaire, "wb") as f:
        shutil.copyfileobj(fichier.file, f)

    nb_chunks = indexer_pdf(chemin_temporaire, fichier.filename)
    return {"message": f"{fichier.filename} indexé avec succès", "chunks_crees": nb_chunks}
