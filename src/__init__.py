"""Package ``src`` du projet RAG SportSee (NBA).

Ce package regroupe les briques réutilisables du pipeline de données et du futur
agent de questions-réponses :

- ``config``        : configuration centralisée (lue depuis ``.env``) ;
- ``llm``           : fabrique unique d'accès au LLM de la passerelle ;
- ``schemas``       : modèles Pydantic v2 qui valident les données à chaque étape ;
- ``data_pipeline`` : extraction (OCR vision), nettoyage, découpage en chunks ;
- ``vector_store``  : index vectoriels FAISS pour la recherche sémantique.

L'ensemble du code est documenté en français, dans un souci pédagogique :
le projet doit rester compréhensible par un novice en data science.
"""
