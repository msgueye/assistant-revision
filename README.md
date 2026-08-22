# Assistant de révision — RAG + Agent sur mes cours

Je suis en 3e année d'école d'ingénieur (INSA Rennes, spécialité IA), et comme la plupart des étudiants, je me retrouve chaque semestre avec des dizaines de PDF de cours à réviser sous forme de slides denses, mal organisés, difficiles à interroger rapidement. J'ai construit cet outil pour résoudre mon propre problème : pouvoir poser une question directe sur mes cours et obtenir une réponse sourcée, plutôt que de re-parcourir des PDF entiers.

C'est aussi mon premier vrai projet d'AI Engineering construit de A à Z (pas un tutoriel suivi passivement) : ingestion de documents, recherche vectorielle, génération augmentée, exposition via une API, et un agent qui croise plusieurs documents pour produire quelque chose de nouveau (un quiz ciblé).

## Ce que ça fait

- **Indexer un PDF de cours** : extraction du texte, découpage en chunks, calcul d'embeddings, stockage dans une base vectorielle
- **Poser une question sur un cours** : recherche sémantique + génération de réponse par un LLM, avec citation de la source (fichier + page)
- **Générer un quiz ciblé** : en croisant les cours indexés avec d'anciens sujets d'examens, le système repère les thèmes qui reviennent le plus souvent et génère des questions dessus

## Architecture

```
PDF de cours ──┐
               ├─► Extraction texte (pypdf, page par page)
               │
               ▼
       Découpage en chunks (500 caractères, overlap de 50)
               │
               ▼
       Embeddings multilingues (sentence-transformers)
               │
               ▼
       Stockage vectoriel persistant (ChromaDB)
               │
    ┌──────────┴──────────┐
    ▼                     ▼
Recherche par        Filtrage par
similarité            métadonnée (type)
(question posée)     (cours vs annale)
    │                     │
    ▼                     ▼
Génération LLM       Analyse croisée +
sourcée (Groq)       génération de quiz
```

## Stack technique

- **Python** — FastAPI, pypdf, sentence-transformers, chromadb
- **Embeddings** — `paraphrase-multilingual-MiniLM-L12-v2` (multilingue, nécessaire pour des cours en français)
- **Base vectorielle** — ChromaDB, en persistance locale
- **LLM** — Groq (modèle `openai/gpt-oss-120b`), choisi pour son tier gratuit sans carte bancaire
- **API** — FastAPI avec documentation Swagger auto-générée

## Endpoints

| Endpoint | Méthode | Description |
|---|---|---|
| `/upload` | POST | Indexe un PDF (paramètre `type_document` : `cours` ou `annale`) |
| `/ask` | POST | Pose une question, retourne une réponse sourcée |
| `/quiz` | GET | Génère un quiz basé sur les thèmes récurrents des annales indexées |

## Exemple

**Question posée à `/ask` :**
```json
{"texte": "Quelle est la différence entre l'hypothèse H0 et l'hypothèse H1 dans un test statistique ?"}
```

**Réponse obtenue :**
> L'hypothèse nulle H0 représente l'affirmation selon laquelle il n'y a aucun effet ou aucune différence... L'hypothèse alternative H1 constitue l'opposition à H0...
> *Sources : TP4_Tests_Statistiques.pdf, pages 3 et 6*

## Limites connues (honnêtement)

- **Extraction PDF bruitée sur les schémas** : `pypdf` extrait le texte à plat, sans comprendre la mise en page visuelle — les chiffres et labels de diagrammes peuvent se retrouver mélangés au texte normal
- **Erreurs de calcul possibles côté LLM** : lors d'un test, le système a fait une erreur de comptage sur un exercice de distance de Manhattan (mauvais décompte d'occurrences dans un document), propageant une erreur dans le résultat final. Le RAG réduit les hallucinations sur les *faits*, mais ne garantit pas l'exactitude des *calculs* effectués par le LLM
- **Génération de quiz simplifiée** : l'identification des "thèmes récurrents" repose sur l'analyse du LLM à partir d'un échantillon de chunks (max 20 par catégorie), pas sur une analyse statistique rigoureuse de fréquence

## Lancer le projet

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Créer un fichier `.env` avec :
```
GROQ_API_KEY=ta_cle_groq
```

Lancer le serveur :
```bash
uvicorn main:app --reload
```

Documentation interactive disponible sur `http://127.0.0.1:8000/docs`

## Prochaines étapes

Ce projet est actif — je continue à le faire évoluer :
- Un agent capable de choisir dynamiquement entre chercher dans mes cours ou faire une recherche web, selon la question posée (function calling)
- Dockerisation pour un déploiement plus propre
- Réutilisation directe sur mes cours de 4e année
