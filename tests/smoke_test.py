"""Smoke test : valide la chaîne complète LLM (passerelle Kimi) + embeddings locaux + RAGAS.

Ce script n'est pas un test unitaire : il vérifie que l'infrastructure technique
fournie fonctionne avant de construire le projet dessus.
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Permet ``import src.…`` même lancé depuis tests/ (python tests/smoke_test.py)
sys.path.insert(0, str(__file__).rsplit(os.sep, 2)[0])

# --- 1. LLM via passerelle OpenAI-compatible -------------------------------
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.environ["CHAT_MODEL"],
    base_url=os.environ["LLM_BASE_URL"],
    api_key=os.environ["LLM_API_KEY"],
    temperature=1,  # seule valeur acceptée par la passerelle
    max_tokens=200,
)
rep = llm.invoke("Réponds en un mot : capitale de la France ?")
print("1. LLM OK ->", rep.content[:50])

# --- 2. Embeddings locaux (fastembed, ONNX) --------------------------------
from langchain_community.embeddings import FastEmbedEmbeddings

emb = FastEmbedEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
v = emb.embed_query("pourcentage à 3 points")
print("2. Embeddings OK -> dim", len(v))

# --- 3. RAGAS de bout en bout ----------------------------------------------
# Même montage que evaluate_ragas.py (pattern validé) : fabrique centralisée
# src.llm.get_langchain_llm + bypass_temperature (la passerelle n'accepte que
# temperature=1) + adaptateur embeddings exposant ``model`` en chaîne (sinon
# ValidationError dans l'événement analytics de RAGAS -> answer_relevancy NaN).
from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, Faithfulness

from src.config import settings
from src.llm import get_langchain_llm


class _EmbeddingsPourRagas:
    """Adaptateur minimal : délègue à FastEmbed mais expose ``model`` en chaîne."""

    def __init__(self, interne) -> None:
        self._interne = interne
        self.model = interne.model_name

    def embed_documents(self, texts):
        return self._interne.embed_documents(texts)

    def embed_query(self, text):
        return self._interne.embed_query(text)

data = Dataset.from_list(
    [
        {
            "question": "Quel joueur a marqué le plus de points ?",
            "answer": "Shai Gilgeous-Alexander a marqué 2485 points.",
            "contexts": ["Shai Gilgeous-Alexander (OKC) a marqué 2485 points en saison régulière 2024-25."],
            "reference": "Shai Gilgeous-Alexander avec 2485 points.",
        }
    ]
)

scores = evaluate(
    data,
    metrics=[Faithfulness(), AnswerRelevancy()],
    llm=LangchainLLMWrapper(get_langchain_llm(max_tokens=8000), bypass_temperature=True, bypass_n=True),
    embeddings=LangchainEmbeddingsWrapper(
        _EmbeddingsPourRagas(FastEmbedEmbeddings(model_name=settings.embedding_model))
    ),
)
print("3. RAGAS OK ->")
print(scores)
print(scores.to_pandas())
