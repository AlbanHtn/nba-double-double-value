"""Audit Avdija — poids du prior des taux : K actuel contre K saison à saison.

    DDVALUE_LEAGUE=nba python scripts/run_k_backtest.py --bras a --tranche 0/3
    DDVALUE_LEAGUE=nba python scripts/run_k_backtest.py --combiner

POURQUOI (DECISIONS 2026-10-23). Le prior d'un taux est le taux du joueur la
saison précédente, mais son poids K est estimé par la dispersion ENTRE
joueurs : 55 / 66 / 78 possessions (pts / reb / ast), à peine plus qu'un
match. En début de saison, un match atypique déplace le taux de 40 % (Avdija,
10 rebonds en 23 min : P(DD) 25 % -> 53 %). Candidat : K estimé d'une saison
à l'autre (`player_rates._k_saison_a_saison`, test synthétique
`test_rates_k_synthetic.py`) : 156 / 495 / 411.

PROTOCOLE, FIXÉ AVANT LANCEMENT (23/10/2026) :
- base de référence (saisons régulières 2015-16 à 2025-26), saisons de test
  2017-18 à 2025-26 (deux saisons antérieures au moins pour le candidat) ;
  soirées des 15 premiers matchs d'équipe de chaque saison (le défaut porte
  sur le début de saison) ; chemin pré-match de production
  (`pipeline.predict_pregame_slate`, tronqué à `< date`), roster du soir,
  pas de rapport d'absence (P(DD | joue) n'en dépend pas sur des joueurs qui
  ont joué) ; tirages réduits (`--n-sims`, 2 000 par défaut) ;
- bras (a) : production ; bras (k) : `RATES_K_METHODE = 'saison'` ;
- population : segment gelé, matchs d'équipe 1-15 ;
- E1 : biais P − y (IC 95 % par grappe joueur) et `calibration_test`, par bras ;
- E2 : joueur-soirs du segment où P_a − P_k >= 2 pt (là où le K actuel
  gonfle) : biais de chaque bras ;
- DÉCISION : le candidat est retenu si (i) en E2, le bras (a) surestime
  (IC qui exclut 0, biais >= 2 pt) et pas le bras (k) (|biais| < 2 pt ou IC
  qui contient 0) ; et (ii) en E1, le bras (k) n'est pas moins bien calibré :
  |biais_k| <= |biais_a| + 0,5 pt, p de calibration >= 0,05, perte log
  <= celle de (a). Sinon : production inchangée, le dire.
Lecture seule. Sorties : `reports/<ligue>/k_backtest_report.txt` (versionné),
CSV par tranche (gitignorés).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb

from ddvalue import config
from ddvalue.analysis import calibration as C
from ddvalue.possessions import pace as PACE
import run_pregame_backtest as M1

M1.BRAS["k"] = {"RATES_K_METHODE": "saison"}
SAISONS_TEST = [f"{a}-{(a + 1) % 100:02d}" for a in range(2017, 2026)]
DEBUT = 15
SEUIL = 0.02


def charger():
    con = duckdb.connect(str(config.REFERENCE_DB_PATH), read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    tg["game_date"] = pd.to_datetime(tg["game_date"])
    return pg, tg


def dates_debut(tg: pd.DataFrame) -> list[tuple[str, pd.Timestamp]]:
    idx = PACE.team_game_index(tg)
    d = idx[idx["season"].isin(SAISONS_TEST) & (idx["team_game_idx"] < DEBUT)]
    return sorted({(s, pd.Timestamp(g)) for s, g in zip(d["season"], d["game_date"])})


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = sys.argv[1:]
    n_sims = int(args[args.index("--n-sims") + 1]) if "--n-sims" in args else 2000
    if "--combiner" not in args:
        b = args[args.index("--bras") + 1]
        k, n = map(int, args[args.index("--tranche") + 1].split("/")) if "--tranche" in args else (0, 1)
        limite = int(args[args.index("--limite") + 1]) if "--limite" in args else None
        pg, tg = charger()
        dates = dates_debut(tg)[k::n][:limite]
        print(f"{len(dates)} soirées, bras {b}, tranche {k}/{n}, {n_sims} tirages", flush=True)
        morceaux = []
        for saison in sorted({s for s, _ in dates}):
            ds = [d for s, d in dates if s == saison]
            r = M1.backtest(pg, tg, saison, n_sims, ds, journal=lambda m: print(saison, m, flush=True),
                            bras_choisis=(b,))
            if len(r):
                morceaux.append(r.assign(saison=saison))
        res = pd.concat(morceaux, ignore_index=True)
        res.to_csv(config.REPORTS_DIR / f"k_backtest_{b}_t{k}.csv", index=False)
        print(f"terminé : {len(res)} lignes", flush=True)
        return

    res = pd.concat([pd.read_csv(f, parse_dates=["date"], dtype={"game_id": str})
                     for f in sorted(config.REPORTS_DIR.glob("k_backtest_*_t*.csv"))], ignore_index=True)
    seg = res[M1.dans_segment(res) & (res["game_idx"] < DEBUT)]
    L = ["AUDIT AVDIJA — K du prior des taux : production (a) contre saison à saison (k)",
         f"Saisons {SAISONS_TEST[0]} à {SAISONS_TEST[-1]}, matchs d'équipe 1-{DEBUT}, segment gelé. "
         f"Lignes : {len(res)}.", ""]
    e1 = {}
    for b in ("a", "k"):
        d = seg[seg["bras"] == b]
        m, lo, hi = M1.biais_grappe(d["p"], d["y"], d["player_id"])
        t = C.calibration_test(d["p"].to_numpy(), d["y"].to_numpy())
        e1[b] = {"n": len(d), "biais": m, "lo": lo, "hi": hi, "p": t.p_value, "ece": t.ece,
                 "ref": t.ece_null_mean, "ll": logloss(d["p"], d["y"])}
        L.append(f"E1 bras ({b}) : n = {len(d)}, P moy {100 * d['p'].mean():.2f}, DD obs {100 * d['y'].mean():.2f}, "
                 f"biais {100 * m:+.2f} pt [{100 * lo:+.2f} ; {100 * hi:+.2f}], ECE {t.ece:.2f} (réf. {t.ece_null_mean:.2f}), "
                 f"p = {t.p_value:.3f}, perte log {e1[b]['ll']:.4f}")
    a = seg[seg["bras"] == "a"].set_index(["date", "player_id"])
    kk = seg[seg["bras"] == "k"].set_index(["date", "player_id"])
    j = a.join(kk[["p"]], rsuffix="_k", how="inner")
    div = j[(j["p"] - j["p_k"]) >= SEUIL]
    e2 = {}
    for nom, col in (("a", "p"), ("k", "p_k")):
        m, lo, hi = M1.biais_grappe(div[col], div["y"], div.reset_index()["player_id"])
        e2[nom] = (m, lo, hi)
        L.append(f"E2 (P_a − P_k >= 2 pt, n = {len(div)}) bras ({nom}) : P moy {100 * div[col].mean():.2f}, "
                 f"DD obs {100 * div['y'].mean():.2f}, biais {100 * m:+.2f} pt [{100 * lo:+.2f} ; {100 * hi:+.2f}]")
    a_sur = e2["a"][1] > 0 and e2["a"][0] >= SEUIL
    k_ok = abs(e2["k"][0]) < SEUIL or (e2["k"][1] <= 0 <= e2["k"][2])
    e1_ok = (abs(e1["k"]["biais"]) <= abs(e1["a"]["biais"]) + 0.005 and e1["k"]["p"] >= 0.05
             and e1["k"]["ll"] <= e1["a"]["ll"])
    L += ["", f"(i) E2 : (a) surestime {'OUI' if a_sur else 'non'} ; (k) correct {'OUI' if k_ok else 'non'}",
          f"(ii) E1 : (k) au moins aussi bien calibré {'OUI' if e1_ok else 'non'}",
          "DÉCISION : " + ("K SAISON À SAISON RETENU (amendement §9, correction de bug)" if a_sur and k_ok and e1_ok
                           else "PRODUCTION INCHANGÉE (critère non rempli)")]
    txt = "\n".join(L)
    print(txt)
    (config.REPORTS_DIR / "k_backtest_report.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
