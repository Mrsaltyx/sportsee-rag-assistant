"""Debug : comprendre pourquoi les métriques RAGAS renvoient NaN."""
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
for noisy in ["httpx", "httpcore", "openai", "faiss", "filelock"]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from datasets import Dataset
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness

llm = ChatOpenAI(
    model=os.environ["CHAT_MODEL"],
    base_url=os.environ["LLM_BASE_URL"],
    api_key=os.environ["LLM_API_KEY"],
    temperature=1,
    max_tokens=2000,
)
emb = FastEmbedEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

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
    metrics=[Faithfulness()],
    llm=LangchainLLMWrapper(llm, bypass_temperature=True),  # la passerelle n'accepte que temperature=1
    embeddings=LangchainEmbeddingsWrapper(emb),
    raise_exceptions=True,
)
print(scores)
