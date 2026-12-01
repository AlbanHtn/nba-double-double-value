"""Validation de l'ingestion des rapports d'absence, sans réseau.

ÉCRIT SUR LE FORMAT RÉEL, pas sur un format supposé. Une première version de ce
test utilisait une mise en page tabulaire inventée ; le PDF officiel, une fois
extrait, ne contient AUCUNE structure de ligne — un token par ligne, et les
noms composés coupés en deux (« Alexander- » / « Walker, » / « Nickeil »). Le
parseur écrit sur le format supposé produisait zéro enregistrement sur le vrai
fichier. L'échantillon ci-dessous est copié d'un rapport réel.

Six questions :
1. Les enregistrements sont-ils extraits d'un flux de tokens ?
2. Les noms coupés par un trait d'union sont-ils recollés ?
3. Le nom s'arrête-t-il au bon endroit, sans mordre sur la raison précédente ?
4. Les suffixes générationnels (Jr., III) sont-ils gardés dans le nom ?
5. Une équipe « NOT YET SUBMITTED » crée-t-elle un joueur fantôme ?
6. L'adaptateur manuel produit-il le même schéma et refuse-t-il l'inconnu ?

Aucun accès réseau.
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.ingest import availability as A

# Flux de tokens tel que pypdf le rend sur le rapport officiel : un mot par
# ligne, contexte non répété, noms composés coupés.
RAPPORT = "\n".join("""
Injury Report: 04/12/26 05:00 PM Page 1 of 16
Game Date Game Time Matchup Team Player Name Current Status Reason
04/12/2026 06:00 (ET) ATL@MIA Atlanta Hawks Alexander-
Walker, Nickeil Out Injury/Illness - Left Knee; Soreness
Daniels, Dyson Doubtful Injury/Illness - Low Back; Spasms
Miami Heat Adebayo, Bam Available
Ware, Kel'el Questionable Injury/Illness - Left Ankle; Sprain
04/12/2026 09:30 (ET) POR@SAC Portland Trail Blazers Williams
III, Robert Out Injury/Illness - Left Knee; Injury Management
Clingan, Donovan Available
Sacramento Kings NOT YET SUBMITTED
Page 2 of 16
""".split())


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def main() -> None:
    df = A.parse_report_text(RAPPORT, source="nba_official",
                             captured_at="2026-04-12T17:00:00")
    print(f"### 1-4. Extraction depuis un flux de tokens ({len(df)} lignes)")
    for _, r in df.iterrows():
        print(f"    {r['player_name']:<24}{r['status']:<14}"
              f"{str(r['reason'] or '')[:38]}")

    attendus = {
        "Alexander-Walker, Nickeil": "OUT",
        "Daniels, Dyson": "DOUBTFUL",
        "Adebayo, Bam": "AVAILABLE",
        "Ware, Kel'el": "QUESTIONABLE",
        "Williams III, Robert": "OUT",
        "Clingan, Donovan": "AVAILABLE",
    }
    obtenus = dict(zip(df["player_name"], df["status"]))
    manquants = set(attendus) - set(obtenus)
    check(f"les {len(attendus)} joueurs sont extraits ({manquants or 'aucun manquant'})",
          not manquants)
    faux = {k: (v, obtenus.get(k)) for k, v in attendus.items()
            if obtenus.get(k) != v}
    check(f"les statuts sont corrects ({faux or 'aucun écart'})", not faux)
    check("le nom coupé par un trait d'union est recollé",
          "Alexander-Walker, Nickeil" in obtenus)
    check("le suffixe générationnel est conservé",
          "Williams III, Robert" in obtenus)
    parasites = [n for n in obtenus if any(
        m in n for m in ("Soreness", "Spasms", "Hawks", "Heat", "Blazers"))]
    check(f"aucun nom ne mord sur la raison ou l'équipe ({parasites or 'aucun'})",
          not parasites)

    print("\n### 5. NOT YET SUBMITTED ne crée pas de joueur")
    check("aucun enregistrement pour Sacramento",
          not any("Sacramento" in n or "Kings" in n for n in obtenus))
    check("le statut NOT_SUBMITTED reste distinct dans la nomenclature",
          config.AVAILABILITY_P_PLAY["NOT_SUBMITTED"]
          != config.AVAILABILITY_P_PLAY["AVAILABLE"])

    print("\n### Contexte propagé")
    d = df.set_index("player_name")
    print(f"  Daniels -> {d.loc['Daniels, Dyson', 'matchup']} | "
          f"Clingan -> {d.loc['Clingan, Donovan', 'matchup']}")
    check("l'affiche est propagée au bon groupe",
          d.loc["Daniels, Dyson", "matchup"] == "ATL@MIA"
          and d.loc["Clingan, Donovan", "matchup"] == "POR@SAC")
    check("la date est propagée",
          bool((df["game_date"] == pd.Timestamp("2026-04-12")).all()))

    print("\n### 6. Adaptateur manuel")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "absents.csv"
        p.write_text("game_date,player_name,status\n"
                     "2026-04-12,\"Herro, Tyler\",out\n"
                     "2026-04-12,\"Ware, Kel'el\",Questionable\n",
                     encoding="utf-8")
        man = A.load_manual(p)
        check("le schéma est le même",
              {"game_date", "player_name", "status", "source",
               "captured_at"} <= set(man.columns))
        check("les statuts sont normalisés quelle que soit la casse",
              sorted(set(man["status"])) == ["OUT", "QUESTIONABLE"])
        mauvais = Path(tmp) / "faux.csv"
        mauvais.write_text("game_date,player_name,status\n"
                           "2026-04-12,\"X, Y\",peut-etre\n", encoding="utf-8")
        try:
            A.load_manual(mauvais)
            check("un statut inconnu est refusé", False)
        except ValueError:
            check("un statut inconnu est refusé", True)

    print("\n### 7. URLs et P(joue)")
    urls = A.report_urls("2026-04-12", "05PM")
    check("les deux conventions de nommage sont proposées",
          any(u.endswith("_05PM.pdf") for u in urls)
          and any(u.endswith("_05_00PM.pdf") for u in urls))
    p = A.p_play(["OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "AVAILABLE"])
    print(f"  P(joue) = {[round(x, 2) for x in p]}")
    check("P(joue) est strictement croissante avec la disponibilité",
          bool((p.diff().dropna() > 0).all()))

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
