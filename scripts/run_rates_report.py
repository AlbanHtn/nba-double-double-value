"""Module `rates` sur données réelles, évalué AU SEUIL et pas seulement au RMSE.

Deux lectures séparées, parce qu'elles répondent à des questions différentes :

- **taux seuls** — on donne au modèle les minutes et le pace RÉELS du match.
  Isole l'erreur propre aux taux. C'est le plancher du module.
- **chaîne complète** — minutes prédites × pace prédit × taux prédits. C'est ce
  que produira la production.

Et deux métriques, parce que le RMSE ment ici : il est dominé par les cas loin
du seuil, alors que tout le marché DD se joue à 10. On mesure donc aussi la
probabilité P(catégorie >= 10) via une binomiale négative, dont le paramètre de
dispersion est estimé au passage — `marginals` en aura besoin.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config, db
from ddvalue.minutes import rotation
from ddvalue.possessions import pace as P
from ddvalue.rates import player_rates as R


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def ece(p, y, nb: int = 10) -> float:
    p, y = np.asarray(p), np.asarray(y)
    b = np.clip((p * nb).astype(int), 0, nb - 1)
    t = 0.0
    for i in range(nb):
        s = b == i
        if s.sum():
            t += s.mean() * abs(p[s].mean() - y[s].mean())
    return 100.0 * t


def p_seuil(mu, k, seuil: int = config.DD_THRESHOLD):
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-6)
    return stats.nbinom.sf(seuil - 1, k, k / (k + mu))


def main() -> None:
    con = db.connect(read_only=True)
    tg = con.execute("SELECT * FROM team_game WHERE season_type = 'RS'").df()
    pg = con.execute("SELECT * FROM player_game WHERE season_type = 'RS'").df()
    con.close()
    if tg.empty:
        raise SystemExit("Base vide — lancer scripts/run_ingest.py d'abord.")

    test = config.MINUTES_TEST_SEASON
    gp = P.game_pace(tg)

    # --- possessions réelles, pour l'estimation des taux -------------------
    d = pg[pg["minutes"] > 0].merge(gp[["game_id", "pace"]], on="game_id")
    d["poss"] = d["pace"] * d["minutes"] / 48.0

    rates = R.walk_forward_rates(d, test)
    fac = R.opponent_rebound_factor(tg, gp, test)
    L = ["=" * 74, "MODULE RATES — évalué au seuil, pas seulement au RMSE",
         "=" * 74, "",
         f"saison de test : {test}",
         "K estimé par catégorie (en possessions) : "
         + ", ".join(f"{c}={rates.attrs['K'][c]:.0f}" for c in config.CATEGORIES),
         ""]

    ev = rates.merge(fac[["game_id", "team_id", "facteur_reb"]],
                     on=["game_id", "team_id"], how="left")
    ev["facteur_reb"] = ev["facteur_reb"].fillna(1.0)
    ev = ev[ev["poss_cum"] > 0]          # au moins un match d'historique

    # --- 1. Taux seuls : minutes et pace réels ------------------------------
    # On force les deux variantes ici pour pouvoir les comparer, quel que soit
    # l'état de config.RATES_APPLY_OPP_REB.
    sans = R.predict_counts(ev)
    avec = sans.copy()
    avec["pred_reb"] = sans["pred_reb"] * ev["facteur_reb"].to_numpy()

    L += [f"--- 1. Taux seuls (minutes et pace réels), n={len(ev)} ---",
          f"  {'cat':>5}{'RMSE':>10}{'biais':>10}"]
    for c in config.CATEGORIES:
        L.append(f"  {c:>5}{rmse(ev[c], sans[f'pred_{c}']):10.4f}"
                 f"{float((sans[f'pred_{c}'] - ev[c]).mean()):+10.4f}")

    # --- 2. Dispersion pour `marginals` -------------------------------------
    L += ["", "--- 2. Surdispersion par catégorie (paramètre k de la NB) ---",
          "  (variance résiduelle vs moyenne : au-delà de 1, une Poisson ne "
          "suffit pas)"]
    ks = {}
    for c in config.CATEGORIES:
        mu = sans[f"pred_{c}"].to_numpy()
        var = float(np.mean((ev[c].to_numpy() - mu) ** 2))
        mbar = float(np.mean(mu))
        ks[c] = mbar ** 2 / max(var - mbar, 1e-6)
        L.append(f"  {c:>5} : moyenne {mbar:6.3f}  variance résiduelle "
                 f"{var:6.3f}  ratio {var/mbar:5.2f}  k = {ks[c]:7.2f}")

    # --- 3. Au seuil de 10 : l'ajustement adverse sert-il ? ----------------
    L += ["", "--- 3. Probabilité P(catégorie >= 10) — la métrique qui compte ---"]
    for c in config.CATEGORIES:
        y = (ev[c].to_numpy() >= config.DD_THRESHOLD).astype(float)
        p0 = p_seuil(sans[f"pred_{c}"], ks[c])
        L.append(f"\n  {c} — taux réel {100*y.mean():.2f} %")
        variantes = [("sans ajust. adverse", p0)]
        if c == "reb":
            variantes.append(("avec ajust. adverse",
                              p_seuil(avec[f"pred_{c}"], ks[c])))
        for lab, p in variantes:
            L.append(f"    {lab:<22} prédit {100*p.mean():5.2f} %  "
                     f"ECE {ece(p, y):4.2f} pt  Brier {np.mean((p-y)**2):.5f}")
        if c == "reb":
            p1 = p_seuil(avec[f"pred_{c}"], ks[c])
            z = (p0 > 0.15) & (p0 < 0.85)
            L += [f"    zone de bascule (n={int(z.sum())}) : écart moyen "
                  f"{100*np.abs(p1[z]-p0[z]).mean():.2f} pt, "
                  f"max {100*np.abs(p1[z]-p0[z]).max():.2f} pt"]

    # --- 4. Chaîne complète : minutes prédites -----------------------------
    wf = rotation.walk_forward_baseline(pg, test)
    wf = rotation.walk_forward_dispersion(
        wf, rotation.dispersion_prior_by_level(pg, test))
    wfp = P.walk_forward_pace(tg, test)
    chaine = ev.merge(wf[["player_id", "game_id", "baseline_minutes"]],
                      on=["player_id", "game_id"], how="inner")
    chaine = chaine.merge(wfp[["game_id", "team_id", "pace_prevu"]],
                          on=["game_id", "team_id"], how="inner")
    chaine["poss"] = chaine["pace_prevu"] * chaine["baseline_minutes"] / 48.0
    pred_ch = R.predict_counts(chaine)

    L += ["", f"--- 4. Chaîne complète (minutes ET pace prédits), n={len(chaine)} ---",
          f"  {'cat':>5}{'RMSE':>10}{'vs taux seuls':>16}"]
    for c in config.CATEGORIES:
        r_ch = rmse(chaine[c], pred_ch[f"pred_{c}"])
        r_seul = rmse(ev[c], sans[f"pred_{c}"])
        L.append(f"  {c:>5}{r_ch:10.4f}{100*(r_ch-r_seul)/r_seul:15.1f} %")

    L += ["",
          "  Lecture : l'écart entre les deux blocs est le prix de l'incertitude",
          "  sur les minutes. C'est là que se trouve encore la marge, pas dans",
          "  le raffinement des taux.", ""]

    rapport = "\n".join(L)
    print(rapport)
    out = config.REPORTS_DIR / "rates_report.txt"
    out.write_text(rapport, encoding="utf-8")
    print(f"(rapport écrit dans {out})")


if __name__ == "__main__":
    main()
