"""M5, étape 1 — la production rate-t-elle quelque chose quand un titulaire manque ?

    DDVALUE_LEAGUE=nba python scripts/run_realloc_besoin.py

POURQUOI (audit 2026-10, C10 et point 5). La réallocation des minutes après
absence (`minutes/reallocation.py`, support de la thèse informationnelle)
n'est branchée dans aucun chemin de prédiction. Avant de la brancher, mesurer
s'il y a un manque à combler : sinon, la brancher ne ferait que déplacer P.
Le critère de l'audit (« le biais baisse ») est dégénéré — ajouter des minutes
fait monter P, donc baisser `y − P`, même sans manque — d'où cette étape.

PROTOCOLE, FIXÉ AVANT LANCEMENT (DECISIONS 2026-10-04) :
- P = celles de la production (bras (b) de M1, `pregame_backtest_bras_b.csv`),
  P(DD | joue), saison `MINUTES_TEST_SEASON`, joueurs ayant joué ;
- soir signalé : un coéquipier (même équipe, même soir) membre de la rotation
  (`rotation_membres`, calculée SAISON PAR SAISON, matchs antérieurs
  seulement), déclaré OUT ou DOUBTFUL à la dernière version du rapport du
  jour, de même archétype N−1 que le joueur, et à au moins
  `TITULAIRE_MIN_MINUTES` de moyenne sur ses matchs antérieurs de la saison ;
- manque d'information si `moyenne(y − P)` sur les joueur-soirs signalés est
  > 0 avec IC95 % par grappe joueur qui exclut 0 -> étape 2 (backtest avec et
  sans réallocation) ; sinon, ne rien construire.

Lecture seule sur la base. Sortie : `reports/<ligue>/realloc_besoin_report.txt`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddvalue import config, db
from ddvalue.analysis import calibration as C
from ddvalue.analysis import exp0_dependence as exp0
from ddvalue.minutes import reallocation as RA
import run_pregame_backtest as BT

TITULAIRE_MIN_MINUTES = 26.0      # même seuil que reallocation_report (« titulaire »)
STATUTS = ("OUT", "DOUBTFUL")     # = config.REALLOC_STATUTS_ABSENTS


def archetypes(pg: pd.DataFrame, saison: str) -> dict:
    """Archétype de chaque joueur sur `saison` (profil per-36), comme le pipeline."""
    s = pg[pg["season"] == saison]
    fl = s.assign(**{f"f_{c}": (s[c] >= config.DD_THRESHOLD).astype(int)
                     for c in config.CATEGORIES})
    fl["f_dd"] = (sum(fl[f"f_{c}"] for c in config.CATEGORIES) >= 2).astype(int)
    return exp0.player_season_summary(fl).set_index("player_id")["archetype"].to_dict()


def titulaires_absents(pg: pd.DataFrame, avail: pd.DataFrame, saison: str,
                       arch: dict) -> pd.DataFrame:
    """(game_id, team_id, archetype) de chaque titulaire de rotation déclaré
    absent, sans information postérieure au match."""
    s = pg[pg["season"] == saison].sort_values("game_date")
    rot = RA.rotation_membres(s)                       # une saison : pas de fuite inter-saisons
    # moyenne de minutes du joueur sur ses matchs ANTÉRIEURS de la saison
    s = s.assign(min_moy_avant=s.groupby("player_id")["minutes"]
                 .transform(lambda x: x.shift(1).expanding().mean()))
    dernier = (s[["player_id", "game_date", "min_moy_avant"]]
               .rename(columns={"game_date": "date_jeu"}))
    matchs = s[["game_id", "team_id", "game_date"]].drop_duplicates()
    cand = rot.merge(matchs, on=["game_id", "team_id"])
    # statut déclaré : dernière version du rapport du jour
    av = (avail.sort_values("captured_at").drop_duplicates(["game_date", "player_id"], keep="last"))
    av = av[av["status"].isin(STATUTS)][["game_date", "player_id"]]
    cand = cand.merge(av, on=["game_date", "player_id"])
    # niveau du titulaire : moyenne avant ce match (dernière ligne jouée avant)
    dernier = dernier.sort_values("date_jeu")
    cand = cand.sort_values("game_date")
    cand = pd.merge_asof(cand, dernier, left_on="game_date", right_on="date_jeu",
                         by="player_id", allow_exact_matches=False)
    cand = cand[cand["min_moy_avant"] >= TITULAIRE_MIN_MINUTES]
    cand["archetype"] = cand["player_id"].map(arch)
    return cand.dropna(subset=["archetype"])[["game_id", "team_id", "archetype"]].drop_duplicates()


def signaler(res: pd.DataFrame, absents: pd.DataFrame) -> pd.Series:
    """True si un titulaire de même archétype manque à l'équipe ce soir-là."""
    cle = absents.groupby(["game_id", "team_id"])["archetype"].apply(set).to_dict()
    return pd.Series([r.archetype in cle.get((r.game_id, r.team_id), set())
                      for r in res.itertuples()], index=res.index)


def mesurer(d: pd.DataFrame) -> dict:
    if len(d) == 0:
        return {"n": 0}
    # biais_grappe(a, b) = moyenne(a − b) : arguments inversés pour y − P
    m, lo, hi = BT.biais_grappe(d["y"], d["p"], d["player_id"])
    t = C.calibration_test(d["p"].to_numpy(), d["y"].to_numpy())
    return {"n": len(d), "y_moins_p": m, "ic": (lo, hi), "p_value": t.p_value,
            "manque": bool(lo > 0)}


def reduction_abs(y, pb, pr, grappes, n_boot: int = 2000, seed: int = 0
                  ) -> tuple[float, float, float]:
    """|moyenne(y − pb)| − |moyenne(y − pr)| et son IC95 % par bootstrap
    APPARIÉ de grappes (joueur) : même tirage de joueurs pour les deux bras.
    Positif = le bras r rapproche P de la vérité ; négatif = il l'en éloigne
    (dépassement compris). Critère non dégénéré, contrairement à « le biais
    baisse » (audit M5)."""
    y, pb, pr = (np.asarray(v, float) for v in (y, pb, pr))
    ids, inv = np.unique(np.asarray(grappes), return_inverse=True)
    sb = np.bincount(inv, weights=y - pb)
    sr = np.bincount(inv, weights=y - pr)
    n = np.bincount(inv).astype(float)
    est = abs(float(np.mean(y - pb))) - abs(float(np.mean(y - pr)))
    t = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    nb = n[t].sum(axis=1)
    boot = np.abs(sb[t].sum(axis=1) / nb) - np.abs(sr[t].sum(axis=1) / nb)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi)


def etape2(res_b: pd.DataFrame, res_r: pd.DataFrame, absents: pd.DataFrame) -> dict:
    """Critère fixé avant lancement (DECISIONS 2026-10-04) : adoption si, sur
    les joueur-soirs signalés, la réduction d'écart absolu a un IC excluant 0
    (borne basse > 0), ET si `calibration_test` sur le segment, toute la
    saison, ne rejette pas le bras r (p >= 0,05)."""
    m = res_b.merge(res_r[["date", "player_id", "p", "minutes_prevues"]],
                    on=["date", "player_id"], suffixes=("_b", "_r"))
    m["signale"] = signaler(m, absents)
    sig = m[m["signale"]]
    out = {"n_sig": len(sig)}
    if len(sig):
        out["biais_b"] = float((sig["y"] - sig["p_b"]).mean())
        out["biais_r"] = float((sig["y"] - sig["p_r"]).mean())
        out["reduction"] = reduction_abs(sig["y"], sig["p_b"], sig["p_r"], sig["player_id"])
    seg = m[(m["archetype"] == config.SEGMENT_ARCHETYPE)
            & m["minutes_prevues_r"].between(config.SEGMENT_MIN_MINUTES,
                                             config.SEGMENT_MAX_MINUTES)]
    t_r = C.calibration_test(seg["p_r"].to_numpy(), seg["y"].to_numpy())
    out["seg_n"], out["seg_p_r"] = len(seg), t_r.p_value
    out["seg_biais_r"] = BT.biais_grappe(seg["y"], seg["p_r"], seg["player_id"])
    sig_seg = sig[(sig["archetype"] == config.SEGMENT_ARCHETYPE)
                  & sig["minutes_prevues_r"].between(config.SEGMENT_MIN_MINUTES,
                                                     config.SEGMENT_MAX_MINUTES)]
    out["sig_seg_n"] = len(sig_seg)
    if len(sig_seg):
        out["sig_seg"] = (float((sig_seg["y"] - sig_seg["p_b"]).mean()),
                          float((sig_seg["y"] - sig_seg["p_r"]).mean()),
                          reduction_abs(sig_seg["y"], sig_seg["p_b"], sig_seg["p_r"],
                                        sig_seg["player_id"]))
    out["adopter"] = bool(len(sig) and out["reduction"][1] > 0 and t_r.p_value >= 0.05)
    return out


def main() -> None:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    saison = config.MINUTES_TEST_SEASON
    res = pd.read_csv(config.REPORTS_DIR / "pregame_backtest_bras_b.csv",
                      parse_dates=["date"], dtype={"game_id": str})
    con = db.connect(read_only=True)
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    avail = con.execute("SELECT game_date, player_id, status, captured_at "
                        "FROM player_availability WHERE player_id IS NOT NULL").df()
    con.close()
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    avail["game_date"] = pd.to_datetime(avail["game_date"])

    saisons = sorted(pg["season"].unique())
    arch = archetypes(pg, saisons[saisons.index(saison) - 1])
    absents = titulaires_absents(pg, avail, saison, arch)

    if "--etape2" in sys.argv[1:]:
        res_r = pd.concat([pd.read_csv(f, parse_dates=["date"], dtype={"game_id": str})
                           for f in sorted(config.REPORTS_DIR.glob("pregame_backtest_t*_bras_r.csv"))],
                          ignore_index=True)
        o = etape2(res, res_r, absents)
        red = o.get("reduction", (float("nan"),) * 3)
        L = ["=" * 78, f"M5, ÉTAPE 2 — RÉALLOCATION PRÉ-MATCH, AVEC / SANS ({config.LEAGUE}, {saison})",
             "=" * 78, "",
             f"Bras r = production + réallocation (alpha {config.PREGAME_REALLOC_ALPHA}, "
             f"beta {config.PREGAME_REALLOC_BETA}, {config.PREGAME_REALLOC_MODE}, "
             "vacance de référence nulle), rapport du jour.",
             f"Lignes appariées : {len(res_r)}. Signalés (titulaire même arch. déclaré absent) : {o['n_sig']}.", "",
             f"  signalés : y − P production {100*o['biais_b']:+.2f} pt -> avec réallocation "
             f"{100*o['biais_r']:+.2f} pt",
             f"  réduction d'écart absolu {100*red[0]:+.2f} pt, IC95 % apparié grappe "
             f"[{100*red[1]:+.2f} ; {100*red[2]:+.2f}]"]
        if o.get("sig_seg_n"):
            bb, br, rs = o["sig_seg"]
            L.append(f"  signalés du segment (n = {o['sig_seg_n']}) : {100*bb:+.2f} -> {100*br:+.2f} pt, "
                     f"réduction {100*rs[0]:+.2f} [{100*rs[1]:+.2f} ; {100*rs[2]:+.2f}]")
        m, lo, hi = o["seg_biais_r"]
        L += [f"  segment entier, bras r (n = {o['seg_n']}) : calibration_test p = {o['seg_p_r']:.3f}, "
              f"y − P {100*m:+.2f} pt [{100*lo:+.2f} ; {100*hi:+.2f}]", "", "=" * 78,
              "DÉCISION (critère fixé avant lancement) : "
              + ("ADOPTER la réallocation pré-match" if o["adopter"] else "NE PAS adopter"),
              "=" * 78]
        txt = "\n".join(L)
        print(txt)
        (config.REPORTS_DIR / "realloc_backtest_report.txt").write_text(txt + "\n", encoding="utf-8")
        return
    mins = pg[["player_id", "game_id", "minutes"]]
    res = res.merge(mins, on=["player_id", "game_id"], how="left")
    res["signale"] = signaler(res, absents)

    tous, sig = res, res[res["signale"]]
    seg = sig[BT.dans_segment(sig)]
    r_sig, r_seg = mesurer(sig), mesurer(seg)
    r_tous = mesurer(tous)

    def ligne(lab, r, d):
        if r["n"] == 0:
            return f"  {lab:<34} n = 0"
        return (f"  {lab:<34} n = {r['n']:6d} | y − P {100*r['y_moins_p']:+.2f} pt "
                f"[{100*r['ic'][0]:+.2f} ; {100*r['ic'][1]:+.2f}] | ECE p = "
                f"{r['p_value']:.3f} | minutes prévues − réelles "
                f"{(d['minutes_prevues'] - d['minutes']).mean():+.2f}")

    L = ["=" * 78, f"M5, ÉTAPE 1 — BESOIN DE RÉALLOCATION ({config.LEAGUE}, {saison})",
         "=" * 78, "",
         f"P de production (bras b de M1). Titulaire = rotation, déclaré "
         f"{'/'.join(STATUTS)}, >= {TITULAIRE_MIN_MINUTES:.0f} min de moyenne avant,",
         f"même archétype {saisons[saisons.index(saison) - 1]}. "
         f"{len(absents)} absences de titulaire repérées.", "",
         ligne("tous les joueur-soirs", r_tous, tous),
         ligne("signalés (titulaire même arch. absent)", r_sig, sig),
         ligne("signalés, segment big 20-34", r_seg, seg), "",
         "=" * 78,
         "VERDICT (critère fixé avant lancement) : "
         + ("MANQUE D'INFORMATION -> étape 2 (backtest avec / sans réallocation)"
            if r_sig.get("manque") else
            "pas de manque détectable -> ne pas brancher la réallocation"),
         "=" * 78]
    txt = "\n".join(L)
    print(txt)
    (config.REPORTS_DIR / "realloc_besoin_report.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
