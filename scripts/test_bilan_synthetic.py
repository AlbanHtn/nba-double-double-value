"""Bilan du protocole (`analysis/bilan.py`), vérité connue par construction.

Une soirée de 8 joueurs dont chaque cas est choisi pour qu'on sache d'avance si
le protocole déclenche, ce qu'il rapporte, et pourquoi :
A  intérieur, P 50 %, Winamax 2,20 (mini 2,08), DD         -> pari, WIN  +1,20
B  intérieur, même cote, pas de DD                        -> pari, LOSE −1
C  intérieur, cote 2,00 < mini 2,08                        -> pas de pari
D  ailier, cote très au-dessus de la mini                  -> value, hors segment
E  intérieur, pari déclenché mais n'a pas joué             -> VOID 0
F  intérieur, Winamax 2,10, Unibet 2,30                    -> pari au meilleur prix, Unibet
G  intérieur, seul bet365 au-dessus de la mini             -> pas de pari (hors §1)
H  intérieur, pari déclenché, pas de résultat encore       -> issue None, hors résumé
Aucun accès réseau ni base.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_slate_pregame as R
from ddvalue import config
from ddvalue.analysis import bilan as B
from ddvalue.ingest.availability import normaliser_nom


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def main() -> None:
    seg, hors = config.SEGMENT_ARCHETYPE, "wing"
    d = pd.Timestamp("2026-10-30")
    mn = (config.SEGMENT_MIN_MINUTES + config.SEGMENT_MAX_MINUTES) / 2

    def ligne(i, nom, arch, p, dd, mr=30.0):
        return {"slate_date": d, "player_id": i, "player_name": nom, "team_abbr": "AAA", "archetype": arch,
                "minutes_prevues": mn, "p_dd_joue": p, "minutes_reel": mr, "dd_reel": dd}

    slate = pd.DataFrame([
        ligne(1, "Joueur A", seg, 0.50, True), ligne(2, "Joueur B", seg, 0.50, False),
        ligne(3, "Joueur C", seg, 0.50, True), ligne(4, "Joueur D", hors, 0.50, True),
        ligne(5, "Joueur E", seg, 0.50, None, mr=np.nan), ligne(6, "Joueur F", seg, 0.50, True),
        ligne(7, "Joueur G", seg, 0.50, True), ligne(8, "Joueur H", seg, 0.50, None, mr=np.nan),
        ligne(9, "Joueur I", seg, 0.50, None, mr=np.nan)])
    slate.loc[slate.player_id == 5, "minutes_reel"] = 0.0
    slate.loc[slate.player_id == 5, "dd_reel"] = False
    cotes = pd.DataFrame(
        {"winamax": [2.20, 2.20, 2.00, 5.00, 2.20, 2.10, np.nan, 2.20, np.nan],
         "unibet": [np.nan, np.nan, np.nan, np.nan, np.nan, 2.30, np.nan, np.nan, np.nan],
         "betclic": [np.nan, np.nan, np.nan, np.nan, np.nan, 2.25, np.nan, np.nan, 2.40],
         "bet365": [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 2.50, np.nan, np.nan]},
        index=[normaliser_nom(f"Joueur {c}") for c in "ABCDEFGHI"])
    mini = 1 / (0.50 - config.VALUE_THRESHOLD_PP / 100)
    print(f"\ncote mini à P = 50 % : {mini:.4f}")
    check("2,20 est au-dessus de la mini, 2,00 en dessous", 2.20 >= mini > 2.00)

    p = B.paris_protocole(slate, {d: cotes}).set_index("joueur")
    print(p[["pari", "value", "seg", "cote", "book", "issue", "pnl"]].to_string())
    check("A, B, E, F, H déclenchés", all(p.loc[f"Joueur {c}", "pari"] for c in "ABEFH"))
    check("C (cote sous la mini) non déclenché", not p.loc["Joueur C", "pari"])
    check("G : seul bet365 au-dessus de la mini -> aucune cote Winamax / Unibet, absent des candidats",
          "Joueur G" not in p.index)
    check("D : value mais hors segment, pas un pari", p.loc["Joueur D", "value"] and not p.loc["Joueur D", "pari"])
    check("F : meilleur prix des deux opérateurs = Unibet 2,30",
          p.loc["Joueur F", "book"] == "unibet" and p.loc["Joueur F", "cote"] == 2.30)
    check("A gagne cote − 1, B perd 1, E remboursé", abs(p.loc["Joueur A", "pnl"] - 1.20) < 1e-12
          and p.loc["Joueur B", "pnl"] == -1.0 and p.loc["Joueur E", "issue"] == "VOID" and p.loc["Joueur E", "pnl"] == 0.0)
    check("I : seul Betclic (opérateur du §1) au-dessus de la mini -> pari au prix Betclic",
          p.loc["Joueur I", "pari"] and p.loc["Joueur I", "book"] == "betclic" and p.loc["Joueur I", "cote"] == 2.40)
    check("F : Unibet 2,30 reste devant Betclic 2,25 (meilleur prix des trois)", p.loc["Joueur F", "book"] == "unibet")
    check("H sans résultat : issue vide, pnl NaN", pd.isna(p.loc["Joueur H", "issue"]) and np.isnan(p.loc["Joueur H", "pnl"]))

    r = B.resume(p[p["pari"]].reset_index())
    attendu = (1.20 - 1.0) + (2.30 - 1.0)       # A + B + F (WIN, 2,30 − 1)
    print(f"  résumé : {r}")
    check("3 paris soldés (A, B, F), 1 VOID, H exclu", r["n"] == 3 and r["void"] == 1)
    check("2 DD sur 3, attendus 3 × 0,5 = 1,5", r["gagnes"] == 2 and abs(r["attendus"] - 1.5) < 1e-12)
    check(f"P&L à mise fixe = {attendu:.2f} (1,20 − 1 + 1,30), ROI = P&L / 3",
          abs(r["pnl"] - attendu) < 1e-12 and abs(r["roi"] - attendu / 3) < 1e-12)

    print("\n### Mise de Kelly fractionnée (colonne hypothétique)")
    pc = 0.50 - config.VALUE_THRESHOLD_PP / 100
    f = (pc * 2.20 - 1) / 1.20
    check(f"A : 100 × {B.KELLY_FRACTION} × f = {100 * B.KELLY_FRACTION * f:.4f} u (calcul à la main)",
          abs(p.loc["Joueur A", "mise_kelly"] - 100 * B.KELLY_FRACTION * f) < 1e-12)
    check("mise nulle exactement à la cote mini, nulle en dessous",
          float(B.mise_kelly(0.50, mini)) < 1e-9 and float(B.mise_kelly(0.50, 2.00)) == 0.0)
    check("mise plafonnée", float(B.mise_kelly(0.9, 5.0)) == B.KELLY_PLAFOND)
    check("mise > 0 si et seulement si le pari est value (200 cas)",
          all((B.mise_kelly(pp, cc) > 0) == (cc >= 1 / (pp - 0.02) + 1e-9)
              for pp, cc in zip(np.random.default_rng(1).uniform(0.05, 0.9, 200),
                                np.random.default_rng(2).uniform(1.1, 40, 200))))
    check("P&L Kelly = Σ pnl × mise", abs(r["pnl_kelly"] - sum(
        p.loc[f"Joueur {c}", "pnl"] * p.loc[f"Joueur {c}", "mise_kelly"] for c in "ABF")) < 1e-12)
    print("\n### Vue élargie à bet365 (hors protocole) : ne change rien au protocole")
    pe = B.paris_protocole(slate, {d: cotes}, books=B.COLONNES_COTES).set_index("joueur")
    with tempfile.TemporaryDirectory() as ancien:
        pd.DataFrame({"match": ["X - Y"], "joueur": ["Joueur A"], "winamax": [2.2], "unibet": [np.nan],
                      "bet365": [2.0]}).to_csv(Path(ancien) / f"cotes_{d:%d-%m-%y}_3books.csv", index=False)
        lu = B.lire_cotes(Path(ancien), d)
    check("fichier d'avant Betclic (colonne absente) relu : cote Winamax gardée, Betclic vide",
          lu.loc[normaliser_nom("Joueur A"), "winamax"] == 2.2 and lu["betclic"].isna().all())
    check("G devient un pari avec bet365 admis, au prix bet365", pe.loc["Joueur G", "pari"]
          and pe.loc["Joueur G", "book"] == "bet365" and pe.loc["Joueur G", "cote"] == 2.50)
    check("les autres candidats gardent le même pari et le même P&L", all(
        pe.loc[f"Joueur {c}", "pari"] == p.loc[f"Joueur {c}", "pari"]
        and (pe.loc[f"Joueur {c}", "pnl"] == p.loc[f"Joueur {c}", "pnl"] or pd.isna(p.loc[f"Joueur {c}", "pnl"]))
        for c in "ABCDEFHI"))
    check("par défaut, bet365 reste exclu",
          "Joueur G" not in B.paris_protocole(slate, {d: cotes}).set_index("joueur").index)

    print("\n### Carte fabriquée depuis le CSV : seul le point décimal du prix devient virgule")
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "c.csv"
        pd.DataFrame({"match": ["Heat - Hornets"] * 4,
                      "joueur": ["P.J. Washington", "Jabari Smith Jr.", "Bam Adebayo", "Sans Cote"],
                      "winamax": [4.15, np.nan, 1.86, np.nan], "unibet": [np.nan, 7.0, 1.81, np.nan],
                      "bet365": [4.0, 6.5, 1.85, np.nan]}).to_csv(csv, index=False)
        txt, st = B.carte_depuis_csv(csv)
        L = [l for l in txt.splitlines() if l.strip()]
        check("noms à point intacts, cote décimale à virgule, cote entière sans virgule",
              "P.J. Washington - 4,15" in L and "Jabari Smith Jr. - 7" in L and "Bam Adebayo - 1,86" in L)
        check("la ligne sans aucune cote est signalée, pas écrite", st["sans_cote"] == ["Sans Cote"]
              and not any("Sans Cote" in l for l in L) and st["lignes_csv"] == 4 and st["lignes_carte"] == 3)
        f = Path(tmp) / "carte.txt"
        f.write_text(txt + "\nHeat - Hornets :\nJoueur Cassé - abc\nAutre Joueur - 3,5\nTexte libre sans cote\n",
                     encoding="utf-8")
        lue = R.parse_odds_file(str(f))
        check("la carte fabriquée est relue en entier par l'algo (3 + 1 lignes)",
              len(lue) == 4 and "P.J. Washington" in set(lue["player_name"]))
        check("lignes_non_lues remonte exactement les lignes ignorées en silence",
              R.lignes_non_lues(str(f)) == ["Joueur Cassé - abc", "Texte libre sans cote"])
        print("\n### Mode aperçu : gabarit sans cotes")
        g = Path(tmp) / "gabarit.txt"
        g.write_text("Heat - Hornets :\n\nBam Adebayo - \nKarl-Anthony Towns -\nNaz Reid - 3,1\n", encoding="utf-8")
        ap = R.parse_odds_file(str(g), apercu=True)
        check("aperçu : 3 joueurs lus, cote NaN pour les lignes vides, 3,1 lue",
              len(ap) == 3 and ap["cote"].isna().sum() == 2 and ap["cote"].dropna().iloc[0] == 3.1
              and "Karl-Anthony Towns" in set(ap["player_name"]))
        check("sans aperçu, ces lignes vides restent signalées comme non lues",
              R.lignes_non_lues(str(g)) == ["Bam Adebayo -", "Karl-Anthony Towns -"] and len(R.parse_odds_file(str(g))) == 1)
    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
