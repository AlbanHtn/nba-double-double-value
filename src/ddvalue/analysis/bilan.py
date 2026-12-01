"""Bilan REPRODUCTIBLE du protocole, sans saisie de paris (DECISIONS 2026-10-24).

Aucun journal de paris n'est tenu. Le bilan se reconstruit donc à partir de
ce que l'algo a produit (`slate_prediction`, dernière relance de chaque soirée)
et des cotes que l'on envoie chaque jour (`cotes/<ligue>/cotes_JJ-MM-AA_3books.csv`) :

    pari du protocole  =  segment gelé (archétype + plage de minutes)
                          ET  meilleure cote Winamax / Unibet  >=  cote mini
                          (`pricing.value.cote_mini_prix_unique`, règle du 01/10)

C'est le pari que la règle déclenche, pas un pari réel : mise fixe d'une
unité, au meilleur prix des deux opérateurs du §1. bet365 n'y entre jamais.
Un joueur qui n'a pas joué est remboursé (VOID, amendement du 03/10) : Winamax
l'a confirmé, pas Unibet (hypothèse). Aucune information du futur : le résultat
sert à solder le pari, jamais à le choisir.

La mise « de Kelly fractionnée » est une colonne HYPOTHÉTIQUE d'analyse. Elle
n'est pas une recommandation : le §6 du pré-enregistrement interdit de varier la
mise pendant la phase de mesure, et rien n'en valide l'usage à ce stade.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..ingest.availability import normaliser_nom
from ..pricing import value as V

KELLY_FRACTION = 0.125     # un huitième de Kelly : P est incertaine, surtout en début de saison
KELLY_PLAFOND = 2.0        # unités (1 u = 1 % du capital de référence)
COLONNES_COTES = ("winamax", "unibet", "betclic", "bet365")
BOOKS_PROTOCOLE = ("winamax", "unibet", "betclic")   # §1 du pré-enregistrement : opérateurs de la mesure


def lire_cotes(dossier: Path, date) -> pd.DataFrame:
    """Cotes du jour, indexées par nom normalisé ; vide si le fichier n'existe pas."""
    f = Path(dossier) / f"cotes_{pd.Timestamp(date):%d-%m-%y}_3books.csv"
    if not f.exists():
        return pd.DataFrame(columns=list(COLONNES_COTES))
    t = pd.read_csv(f)
    for k in COLONNES_COTES:    # fichiers d'avant l'ajout d'un opérateur : colonne absente = pas de cote
        if k not in t.columns:
            t[k] = np.nan
    t["cle"] = t["joueur"].map(lambda n: normaliser_nom(str(n)))
    return t.drop_duplicates("cle").set_index("cle")[list(COLONNES_COTES)]


def carte_depuis_csv(chemin: Path) -> tuple[str, dict]:
    """Carte `Côtes_de_la_nuit` (entrée de `run_slate_pregame.py`) depuis le CSV 3 opérateurs :
    meilleur prix Winamax / Unibet, bet365 en dernier recours (la carte sert à l'algo, pas au
    bilan). Seul le POINT DÉCIMAL du prix devient virgule : un `.replace(".", ",")` sur la ligne
    entière a déjà fabriqué « P,J, Washington » et fait disparaître le joueur (24/10/2026)."""
    t = pd.read_csv(chemin)
    for k in COLONNES_COTES:
        if k not in t.columns:
            t[k] = np.nan
    prix = t[list(BOOKS_PROTOCOLE)].max(axis=1).fillna(t["bet365"])
    L = []
    for m, g in t.assign(prix=prix).dropna(subset=["prix"]).groupby("match", sort=False):
        L += [f"{m} :", ""] + [f"{r.joueur} - {f'{r.prix:g}'.replace('.', ',')}" for r in g.itertuples()] + [""]
    return "\n".join(L), {"lignes_csv": len(t), "lignes_carte": int(prix.notna().sum()),
                          "sans_cote": t[prix.isna()]["joueur"].tolist()}


def mise_kelly(p, cote, fraction: float = KELLY_FRACTION, plafond: float = KELLY_PLAFOND):
    """Unités à miser (1 u = 1 % du capital de référence), Kelly fractionné sur P − marge.

    P − marge (marge = `config.VALUE_THRESHOLD_PP`) est exactement la probabilité
    de la règle de déclenchement : `cote >= 1/(P − marge)` équivaut à
    `(P − marge) × cote >= 1`, donc la mise est > 0 si et seulement si le pari
    se déclenche. f = ((P−m)·cote − 1)/(cote − 1), mise = 100·fraction·f.
    """
    pc = np.asarray(p, float) - config.VALUE_THRESHOLD_PP / 100.0
    cote = np.asarray(cote, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(cote > 1, (pc * cote - 1.0) / (cote - 1.0), 0.0)
    return np.clip(100.0 * fraction * np.maximum(f, 0.0), 0.0, plafond)


def paris_protocole(slate: pd.DataFrame, cotes_par_date: dict,
                    books: tuple = BOOKS_PROTOCOLE) -> pd.DataFrame:
    """Une ligne par joueur coté chez l'un des `books` : tous les candidats, avec
    `pari` vrai si la règle le déclenche. Colonnes de résultat : `issue`
    (WIN / LOSE / VOID / None si non joué encore), `pnl` (mise fixe 1 u).
    Par défaut les deux opérateurs du protocole ; `books` élargi (avec bet365) =
    VUE HORS PROTOCOLE, jamais mêlée à la mesure (§1, §6)."""
    lignes = []
    for x in slate.itertuples():
        d = pd.Timestamp(x.slate_date).normalize()
        c = cotes_par_date.get(d)
        cle = normaliser_nom(x.player_name)
        if c is None or cle not in c.index:
            continue
        b = c.at[cle, "bet365"]
        wu = [(c.at[cle, k], k) for k in COLONNES_COTES if k in books and pd.notna(c.at[cle, k])]
        if not wu:
            continue
        cote, book = max(wu)
        mini = V.cote_mini_prix_unique(float(x.p_dd_joue))
        seg = bool(x.archetype == config.SEGMENT_ARCHETYPE
                   and config.SEGMENT_MIN_MINUTES <= x.minutes_prevues <= config.SEGMENT_MAX_MINUTES)
        value = mini is not None and cote >= mini
        joue = None if pd.isna(x.dd_reel) and pd.isna(x.minutes_reel) else bool(pd.notna(x.minutes_reel) and x.minutes_reel > 0)
        if joue is None:
            issue, pnl = None, np.nan
        elif not joue:
            issue, pnl = "VOID", 0.0
        elif bool(x.dd_reel):
            issue, pnl = "WIN", cote - 1.0
        else:
            issue, pnl = "LOSE", -1.0
        lignes.append({
            "date": d, "player_id": int(x.player_id), "joueur": x.player_name, "equipe": x.team_abbr,
            "archetype": x.archetype, "minutes_prevues": float(x.minutes_prevues),
            "minutes_reel": None if pd.isna(x.minutes_reel) else float(x.minutes_reel),
            "p": float(x.p_dd_joue), "cote": float(cote), "book": book,
            "bet365": None if pd.isna(b) else float(b), "mini": mini, "seg": seg, "value": bool(value),
            "pari": bool(seg and value), "issue": issue, "pnl": pnl,
            "dd": None if pd.isna(x.dd_reel) else bool(x.dd_reel),
            "mise_kelly": float(mise_kelly(float(x.p_dd_joue), cote)) if value else 0.0})
    return pd.DataFrame(lignes)


def resume(paris: pd.DataFrame) -> dict:
    """Totaux sur les paris soldés (WIN / LOSE ; les VOID sont comptés à part)."""
    s = paris[paris["issue"].isin(["WIN", "LOSE"])]
    n = len(s)
    out = {"n": n, "void": int((paris["issue"] == "VOID").sum()), "gagnes": int((s["issue"] == "WIN").sum()),
           "attendus": float(s["p"].sum()), "pnl": float(s["pnl"].sum()),
           "roi": float(s["pnl"].sum() / n) if n else float("nan"),
           "pnl_kelly": float((s["pnl"] * s["mise_kelly"]).sum()),
           "mise_kelly": float(s["mise_kelly"].sum())}
    out["roi_kelly"] = out["pnl_kelly"] / out["mise_kelly"] if out["mise_kelly"] else float("nan")
    return out
