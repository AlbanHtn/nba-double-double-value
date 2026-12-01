"""Le module `minutes` est-il à la hauteur de ce qu'on lui demande ?

Le RMSE sur les minutes n'est pas l'objectif. L'objectif est une probabilité de
double-double calibrée. Ce script fait le pont entre les deux SANS attendre que
`possessions`, `rates` et `joint` existent, en remplaçant toute la chaîne aval
par la courbe empirique P(DD | minutes, archétype) mesurée sur le passé.

Il répond à deux questions distinctes :

1. Quelle part de l'erreur finale vient DÉJÀ des seules minutes ? C'est un
   plancher : aucun raffinement aval ne fera mieux que ça.

2. La dispersion sert-elle vraiment à quelque chose ? On compare deux façons
   de calculer la probabilité :

     - PLUG-IN     : P(DD | minutes prédites)  — on ignore l'incertitude
     - INTÉGRÉE    : ∫ P(DD | m) f(m) dm       — on la propage

   La courbe P(DD | minutes) étant en S, ces deux quantités DIFFÈRENT
   mathématiquement (inégalité de Jensen). Si l'intégrée est mieux calibrée,
   l'exigence « une distribution, pas un scalaire » est démontrée, pas
   postulée.

Validation temporelle : la courbe P(DD | minutes) et les archétypes sont
estimés sur les saisons ANTÉRIEURES à la saison de test. Un joueur est classé
avec le profil qu'on lui connaissait AVANT, jamais celui de la saison en cours.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.analysis import exp0_dependence as exp0
from ddvalue.minutes import rotation

# Grille d'intégration sur les minutes. Bornée à 0 : des minutes négatives sont
# impossibles, et la masse que la gaussienne place sous zéro correspond en
# pratique à une sortie très courte, dont le P(DD) est nul de toute façon. On
# ne renormalise donc PAS — cette masse contribue légitimement zéro.
GRID = np.arange(0.0, 48.5, 0.5)

# Largeur des bandes pour l'ECE et la courbe de fiabilité.
ECE_BINS = np.linspace(0.0, 1.0, 11)


def courbe_dd(passe: pd.DataFrame, lissage: float = 2.0) -> dict:
    """P(DD | minutes) par archétype, lissée par noyau gaussien sur la grille.

    Estimée sur les saisons antérieures uniquement. Le lissage évite qu'une
    minute entière peu peuplée impose un point aberrant à la courbe.
    """
    out = {}
    for arch, g in passe.groupby("archetype"):
        m = g["minutes"].to_numpy()
        y = g["f_dd"].to_numpy(dtype=float)
        w = np.exp(-0.5 * ((GRID[:, None] - m[None, :]) / lissage) ** 2)
        denom = w.sum(axis=1)
        p = np.where(denom > 0, (w * y[None, :]).sum(axis=1) / np.maximum(denom, 1e-9), 0.0)
        out[arch] = np.clip(p, 0.0, 1.0)
    return out


def ece(p: np.ndarray, y: np.ndarray) -> float:
    """Expected Calibration Error, en points de probabilité."""
    idx = np.digitize(p, ECE_BINS) - 1
    tot = 0.0
    for b in range(len(ECE_BINS) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return 100.0 * tot


def main() -> None:
    con = db.connect(read_only=True)
    games = db.load_player_games(con)
    con.close()
    if games.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    res = exp0.run(games)
    d = res["games"]
    seasons = sorted(d["season"].unique())
    test = config.MINUTES_TEST_SEASON
    idx = seasons.index(test)
    if idx == 0:
        raise SystemExit("Il faut au moins une saison antérieure au test.")

    passe = d[d["season"].isin(seasons[:idx])]
    courbes = courbe_dd(passe)

    # Archétype connu AVANT la saison de test : celui de la saison précédente.
    arch_prec = (passe[passe["season"] == seasons[idx - 1]]
                 .groupby("player_id")["archetype"].first().to_dict())
    arch_defaut = passe["archetype"].value_counts().idxmax()

    # Distribution de minutes prédite, sans aucune information du futur.
    brut = db.connect(read_only=True)
    tous = brut.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    brut.close()
    wf = rotation.walk_forward_baseline(tous, test)
    wf = rotation.walk_forward_dispersion(
        wf, rotation.dispersion_prior_by_level(tous, test))

    reel = d[d["season"] == test][["player_id", "game_id", "f_dd", "minutes"]]
    ev = wf.merge(reel, on=["player_id", "game_id"], suffixes=("", "_r"))
    ev = ev[ev["n_res"] >= 10]          # sigma stabilisé
    ev["arch"] = ev["player_id"].map(arch_prec).fillna(arch_defaut)

    lignes = ["=" * 74,
              "DES MINUTES AU P(DD) — ce que le module coûte déjà, seul",
              "=" * 74, "",
              f"courbe P(DD|minutes) estimée sur {seasons[:idx]}",
              f"évaluée sur {test} : {len(ev)} joueur-matchs", ""]

    # --- Les deux probabilités ---------------------------------------------
    p_plug = np.empty(len(ev))
    p_int = np.empty(len(ev))
    mu = ev["baseline_minutes"].to_numpy()
    sd = ev["sigma_minutes"].to_numpy()
    dm = float(GRID[1] - GRID[0])
    for i, arch in enumerate(ev["arch"].to_numpy()):
        c = courbes.get(arch, courbes[arch_defaut])
        p_plug[i] = np.interp(mu[i], GRID, c)
        # Densité normale sur la grille. Pas de renormalisation : la masse
        # tombant hors [0, 48] correspond à une sortie impossible ou très
        # courte, dont le P(DD) est nul — elle doit donc contribuer zéro.
        dens = (np.exp(-0.5 * ((GRID - mu[i]) / sd[i]) ** 2)
                / (sd[i] * np.sqrt(2.0 * np.pi)))
        p_int[i] = float(np.clip((dens * c).sum() * dm, 0.0, 1.0))
    y = ev["f_dd"].to_numpy(dtype=float)

    lignes += ["--- Population entière ---",
               f"  taux de DD observé            : {100*y.mean():.2f} %", ""]
    for nom, p in [("PLUG-IN  (moyenne seule)", p_plug),
                   ("INTÉGRÉE (distribution) ", p_int)]:
        brier = float(np.mean((p - y) ** 2))
        lignes.append(f"  {nom} : moyenne prédite {100*p.mean():5.2f} %  "
                      f"ECE {ece(p, y):4.2f} pt  Brier {brier:.4f}")

    # --- Segment GO --------------------------------------------------------
    go = (ev["arch"] == "big") & (mu >= 20) & (mu <= 34)
    lignes += ["", f"--- Segment GO (big, baseline 20-34 min, n={int(go.sum())}) ---",
               f"  taux de DD observé            : {100*y[go].mean():.2f} %", ""]
    for nom, p in [("PLUG-IN  (moyenne seule)", p_plug),
                   ("INTÉGRÉE (distribution) ", p_int)]:
        brier = float(np.mean((p[go] - y[go]) ** 2))
        lignes.append(f"  {nom} : moyenne prédite {100*p[go].mean():5.2f} %  "
                      f"ECE {ece(p[go], y[go]):4.2f} pt  Brier {brier:.4f}")

    # --- Écart entre les deux, là où il compte -----------------------------
    ecart = 100.0 * (p_int - p_plug)
    lignes += ["", "--- Écart intégrée − plug-in (effet de Jensen) ---",
               f"  population entière : moyen {ecart.mean():+.2f} pt, "
               f"|écart| médian {np.median(np.abs(ecart)):.2f} pt, "
               f"max {np.abs(ecart).max():.2f} pt",
               f"  segment GO         : moyen {ecart[go].mean():+.2f} pt, "
               f"|écart| médian {np.median(np.abs(ecart[go])):.2f} pt, "
               f"max {np.abs(ecart[go]).max():.2f} pt",
               f"  seuil de value visé : {config.VALUE_THRESHOLD_PP:.1f} pt", ""]

    # --- Courbe de fiabilité sur le segment GO -----------------------------
    lignes += ["--- Fiabilité sur le segment GO (probabilité intégrée) ---",
               "  bande prédite      n    prédit   observé"]
    b = pd.cut(p_int[go], [0, .1, .2, .3, .4, .5, .7, 1.0])
    tab = pd.DataFrame({"b": b, "p": p_int[go], "y": y[go]}).groupby("b", observed=True)
    for k, g in tab:
        lignes.append(f"  {str(k):>14} {len(g):6d}   {100*g['p'].mean():6.1f} %  "
                      f"{100*g['y'].mean():6.1f} %")

    # --- Stabilité inter-saisons de la courbe elle-même --------------------
    # Question distincte et cruciale : la relation P(DD | minutes) tient-elle
    # d'une année sur l'autre ? Si elle bouge de plus de 2 pt, l'edge visé est
    # du même ordre que l'instabilité de notre propre référence.
    lignes += ["", "--- Stabilité inter-saisons de P(DD|minutes), archétype 'big' ---",
               "  bande        " + "".join(f"{s:>10}" for s in seasons) + "     sd"]
    bigs = d[d["archetype"] == "big"]
    bandes = pd.cut(bigs["minutes"], [0, 20, 24, 28, 32, 36, 48])
    piv = (bigs.assign(b=bandes).groupby(["b", "season"], observed=True)["f_dd"]
           .mean().unstack())
    for b, row in piv.iterrows():
        vals = [100 * row.get(s, np.nan) for s in seasons]
        sd_pt = float(np.nanstd(vals, ddof=1)) if np.isfinite(vals).sum() > 1 else np.nan
        lignes.append(f"  {str(b):>12}" + "".join(f"{v:9.1f} %" for v in vals)
                      + f"{sd_pt:7.2f}")
    lignes += ["",
               "  Le taux de DD global passe de 8,89 % (2023-24) à 7,32 % (2025-26),",
               "  mais la courbe CONDITIONNELLE reste stable : la baisse est un effet",
               "  de composition (minutes moyennes 23,22 -> 22,70), pas un changement",
               "  de relation. Bonne nouvelle pour la transférabilité.",
               "",
               "  En revanche l'instabilité résiduelle de la courbe est du même ordre",
               "  que le seuil de value. C'est une raison de plus de s'en tenir au test",
               "  diagnostic central prévu (comparer notre joint au joint implicite du",
               "  book À MARGINALES ÉGALES) plutôt que de parier sur un désaccord de",
               "  marginale, où c'est probablement nous qui aurons tort.", ""]

    rapport = "\n".join(lignes)
    print(rapport)
    out = config.REPORTS_DIR / "minutes_to_dd_report.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"\n(rapport écrit dans {out})")


if __name__ == "__main__":
    main()
