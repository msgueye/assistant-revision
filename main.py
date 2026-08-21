from fastapi import FastAPI, UploadFile, Form
from pydantic import BaseModel
from rag import repondre_question, indexer_pdf, generer_quiz 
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
def uploader_pdf(fichier: UploadFile, type_document: str = Form("cours")):
    chemin_temporaire = f"temp_{fichier.filename}"
    with open(chemin_temporaire, "wb") as f:
        shutil.copyfileobj(fichier.file, f)

    nb_chunks = indexer_pdf(chemin_temporaire, fichier.filename, type_document)
    return {"message": f"{fichier.filename} indexé avec succès ({type_document})", "chunks_crees": nb_chunks}

@app.get("/quiz")
def endpoint_quiz():
    quiz = generer_quiz()
    return {"quiz": quiz}
    
