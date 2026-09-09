"""Génère les figures et le document du comparatif avant/après (Étape 3)."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RACINE = Path(__file__).resolve().parent
RES = RACINE / "results"
FIG = RACINE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

METRIQUES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
NOMS_FR = ["Fidélité", "Pertinence", "Précision ctx", "Rappel ctx"]
COMMUNES = None  # calculé : ids présents dans les 2 CSV


def lire(tag):
    with open(RES / f"eval_{tag}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def moy(lignes, m):
    vals = [float(l[m]) for l in lignes if l.get(m) not in ("", None)]
    return sum(vals) / len(vals) if vals else math.nan


base, agent = lire("baseline"), lire("agent")
ids_base = {l["id"] for l in base}
ids_agent = {l["id"] for l in agent}
communes = ids_base & ids_agent
nouvelles = ids_agent - ids_base  # mixte_02..05 côté agent uniquement si baseline en retard
print(f"baseline: {len(base)} | agent: {len(agent)} | communes: {len(communes)}")

# Vérif : la baseline couvre-t-elle les 22 ?
print("ids baseline manquants côté agent:", sorted(ids_agent - ids_base))

cats = ["simple", "complexe", "bruite", "numerique", "mixte"]

# --- Figure 1 : comparatif global (questions communes) ---
b_c = [l for l in base if l["id"] in communes]
a_c = [l for l in agent if l["id"] in communes]
mb = [moy(b_c, m) for m in METRIQUES]
ma = [moy(a_c, m) for m in METRIQUES]

x = np.arange(len(METRIQUES))
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - 0.19, mb, 0.36, label="Baseline (prototype)", color="#c0504d")
b2 = ax.bar(x + 0.19, ma, 0.36, label="Agent enrichi (RAG + SQL)", color="#2e75b6")
for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, NOMS_FR)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score RAGAS moyen (0 à 1)")
ax.set_title(f"Comparatif global baseline vs agent enrichi\n({len(communes)} questions communes du jeu de test)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "comparatif_global.png", dpi=150)
plt.close(fig)

# --- Figure 2 : par catégorie (fidélité + pertinence + précision + rappel en facettes) ---
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
for ax, m, nom in zip(axes, METRIQUES, NOMS_FR):
    vb = [moy([l for l in b_c if l["categorie"] == c], m) for c in cats]
    va = [moy([l for l in a_c if l["categorie"] == c], m) for c in cats]
    xx = np.arange(len(cats))
    ax.bar(xx - 0.19, vb, 0.36, color="#c0504d", label="Baseline" if m == METRIQUES[0] else None)
    ax.bar(xx + 0.19, va, 0.36, color="#2e75b6", label="Agent" if m == METRIQUES[0] else None)
    ax.set_xticks(xx, ["simple", "cplx", "bruit", "num", "mixte"], fontsize=8)
    ax.set_title(nom, fontsize=10)
    ax.set_ylim(0, 1.05)
axes[0].set_ylabel("Score moyen")
axes[0].legend(fontsize=8)
fig.suptitle("Scores RAGAS par catégorie de question — baseline vs agent enrichi")
fig.tight_layout()
fig.savefig(FIG / "comparatif_categories.png", dpi=150)
plt.close(fig)

# --- Figure 3 : outils utilisés par l'agent (depuis le cache de réponses) ---
rep_agent = json.load(open(RES / "reponses_agent.json", encoding="utf-8"))["reponses"]
compte = Counter()
for r in rep_agent:
    outils = tuple(sorted(r.get("outils_utilises") or ["aucun"]))
    compte[outils] += 1
fig, ax = plt.subplots(figsize=(7, 4))
labels = [" + ".join(k) for k in compte]
ax.barh(labels, list(compte.values()), color="#2e75b6")
ax.set_xlabel("Nombre de questions")
ax.set_title("Outils réellement appelés par l'agent (22 questions)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "outils_utilises.png", dpi=150)
plt.close(fig)

# --- Document comparatif ---
def ligne_tableau(tag_lignes, prefixe=""):
    out = []
    for c in cats + ["GLOBAL"]:
        sous = tag_lignes if c == "GLOBAL" else [l for l in tag_lignes if l["categorie"] == c]
        out.append([c] + [moy(sous, m) for m in METRIQUES])
    return out

tb = {r[0]: r[1:] for r in ligne_tableau(b_c)}
ta = {r[0]: r[1:] for r in ligne_tableau(a_c)}

def f(v):
    return "—" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{v:.2f}"

md = ["# Comparatif avant / après — évaluation RAGAS", "",
      f"Questions communes évaluées : **{len(communes)}** (les 4 questions mixtes ajoutées à l'Étape 3 font l'objet d'une section séparée).",
      "Métriques de 0 (mauvais) à 1 (parfait).", "",
      "| Catégorie | Fidélité avant → après | Pertinence avant → après | Précision ctx avant → après | Rappel ctx avant → après |", "|---|---|---|---|---|"]
for c in cats + ["GLOBAL"]:
    md.append(f"| **{c}** | {f(tb[c][0])} → **{f(ta[c][0])}** | {f(tb[c][1])} → **{f(ta[c][1])}** | {f(tb[c][2])} → **{f(ta[c][2])}** | {f(tb[c][3])} → **{f(ta[c][3])}** |")
md += ["", "## Questions mixtes étendues (robustesse texte + chiffres)", "",
       "| Question | Fidélité | Pertinence | Précision ctx | Rappel ctx |", "|---|---|---|---|---|"]
for l in a_c and [l for l in agent if l["id"] in ("mixte_02", "mixte_03", "mixte_04", "mixte_05")]:
    md.append(f"| {l['id']} | {l['faithfulness'] or 'NaN'} | {l['answer_relevancy'] or 'NaN'} | {l['context_precision'] or 'NaN'} | {l['context_recall'] or 'NaN'} |")
md += ["", f"Outils appelés par l'agent : {dict(compte)}", ""]
(RES / "comparatif_tableaux.md").write_text("\n".join(md), encoding="utf-8")
print("Figures + tableaux écrits.")
print("\n".join(md[:12]))
