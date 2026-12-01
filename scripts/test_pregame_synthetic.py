"""Validation de `predict_pregame_slate`, sur données synthétiques.

`predict_pregame_slate` existe pour la même raison que `predict_slate`, mais
sans box score du soir : la liste des joueuses vient de l'appelant (ex : la
carte de cotes de l'opérateur), pas du match déjà joué. Questions couvertes :

1. Donnée le roster/matchups RÉELS d'une soirée déjà jouée (triche autorisée
   uniquement pour ce test — en production ils viendraient de l'opérateur ou
   du rapport d'absence), la version pregame reste-t-elle raisonnablement
   proche de la version post-hoc (`predict_slate`) sur cette même soirée ?
   Depuis le 06/08/2026, PAS un test d'égalité au bit près : les fonctions
   `predict_pregame_*` pondèrent par récence sur l'horloge du calendrier
   D'ÉQUIPE (`recency.py`), `predict_slate`/`walk_forward_*` restent sur
   l'ancienne horloge « matchs joués » — mécanismes différents PAR DESIGN
   (cf. `docs/JOURNAL.md`, 2026-08-06), donc un écart modéré est attendu, pas une
   régression.
2. Falsifier tout ce qui suit la date change-t-il la prédiction ? (il ne doit
   pas — les trois fonctions `predict_pregame_*` tronquent `game_date < date`
   avant tout calcul, donc la garantie est quasi structurelle, mais c'est
   justement le genre de garantie qu'il faut vérifier et pas seulement lire).
3. Ajouter une saison FUTURE change-t-il la prédiction ? (il ne doit pas)
4. Une joueuse sans historique retombe-t-elle sur le prior ?
5. L'horloge « matchs d'ÉQUIPE écoulés » vieillit-elle correctement un retour
   d'absence (vérité connue : construite à la main, pas mesurée) ?
6. Une présence récente irrégulière élargit-elle bien `sigma_minutes`, à
   niveau de jeu et variance de résidus égaux par ailleurs (vérité connue) ?
7. Soirée d'ouverture d'une saison dont AUCUN match n'est encore en base : la
   saison visée est-elle bien la nouvelle, et la prédiction le prior de la
   saison précédente (minutes, dispersion, archétype), pas la fin de la
   saison précédente traitée comme « saison en cours » (audit 2026-10, C4) ?
8. La saison d'une date vient du calendrier de la ligue, et une date hors
   `SEASONS` est refusée plutôt que rattachée en silence à la dernière saison.

Les données synthétiques portent des saisons « S1 », « S2 »… sans calendrier :
la saison y est donc toujours passée explicitement (`season=`).

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddvalue import config, pipeline
from ddvalue.analysis import exp0_dependence as exp0
from ddvalue.minutes import rotation
from test_pipeline_synthetic import simuler


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def main() -> None:
    pl, te = simuler()
    dates = sorted(pl.loc[pl["season"] == "S2", "game_date"].unique())
    date = pd.Timestamp(dates[len(dates) // 2])
    print(f"{len(pl)} lignes joueur-match, soirée du {date.date()}")

    roster = pl.loc[pl["game_date"] == date, ["player_id", "team_id"]].drop_duplicates()
    mu = te.loc[te["game_date"] == date, ["game_id", "team_id"]]
    mu = mu.merge(mu, on="game_id")
    mu = mu[mu["team_id_x"] != mu["team_id_y"]]
    matchups = list(zip(mu["team_id_x"], mu["team_id_y"]))

    print("\n### 1. Pregame (roster/matchups réels) vs post-hoc, même soirée")
    post = pipeline.predict_slate(pl, te, date, n_sims=4000)
    pre = pipeline.predict_pregame_slate(pl, te, date, roster, matchups, season="S2",
                                         n_sims=4000)
    check("la liste pregame n'est pas vide", len(pre) > 10)
    check("les probabilités sont dans [0,1]",
          bool((pre.p_dd >= 0).all() and (pre.p_dd <= 1).all()))

    cmp = post.set_index("player_id")[["p_dd", "baseline_minutes"]].join(
        pre.set_index("player_id")[["p_dd", "baseline_minutes"]],
        lsuffix="_post", rsuffix="_pre", how="inner")
    check("au moins les 3/4 des joueuses communes",
          len(cmp) >= 0.75 * len(post))
    ecart_min = float((cmp["baseline_minutes_post"] - cmp["baseline_minutes_pre"]).abs().max())
    print(f"  écart max baseline_minutes (mécanismes différents PAR DESIGN, "
          f"cf. §8) : {ecart_min:.2f} min")
    check("baseline_minutes reste dans un ordre de grandeur raisonnable (< 15 min)",
          ecart_min < 15.0)
    ecart_pdd = float((cmp["p_dd_post"] - cmp["p_dd_pre"]).abs().max()) * 100
    print(f"  écart max P(DD) : {ecart_pdd:.2f} pt")
    check("P(DD) pregame reste dans un ordre de grandeur raisonnable (< 20 pt)",
          ecart_pdd < 20.0)

    print("\n### 2. Falsifier le futur ne change pas la prédiction pregame")
    faux = pl.copy()
    fut = faux["game_date"] > date
    faux.loc[fut, "minutes"] = np.clip(faux.loc[fut, "minutes"] * 0.3, 0, 48)
    for c in config.CATEGORIES:
        faux.loc[fut, c] = faux.loc[fut, c] * 4.0
    te_faux = te.copy()
    futt = te_faux["game_date"] > date
    te_faux.loc[futt, "fga"] = te_faux.loc[futt, "fga"] * 1.6

    pre2 = pipeline.predict_pregame_slate(pl, te, date, roster, matchups, season="S2",
                                          n_sims=4000)
    pre_leak = pipeline.predict_pregame_slate(faux, te_faux, date, roster, matchups,
                                              season="S2", n_sims=4000)
    a = pre2.set_index("player_id")[["p_dd", "minutes_prevues", "sigma"]]
    b = pre_leak.set_index("player_id")[["p_dd", "minutes_prevues", "sigma"]]
    ecart = float((a - b.reindex(a.index)).abs().max().max())
    print(f"  écart maximal : {ecart:.10f}")
    check(f"aucune fuite temporelle ({ecart:.2e})", ecart < 1e-9)

    print("\n### 3. Ajouter une saison future ne change rien")
    ajout = pl[pl["season"] == "S2"].copy()
    ajout["season"] = "S3"
    ajout["game_date"] = ajout["game_date"] + pd.Timedelta(days=400)
    ajout["game_id"] = ajout["game_id"] + "-S3"
    pre3 = pipeline.predict_pregame_slate(pd.concat([pl, ajout]), te, date, roster,
                                          matchups, season="S2", n_sims=4000)
    c3 = pre3.set_index("player_id")[["p_dd"]]
    ecart3 = float((a[["p_dd"]] - c3.reindex(a.index)).abs().max().max())
    print(f"  écart maximal sur P(DD) : {ecart3:.10f}")
    check(f"une saison future n'influence pas la soirée ({ecart3:.2e})", ecart3 < 1e-9)

    print("\n### 4. Une joueuse sans historique cette saison retombe sur le prior")
    fantome = 999999
    roster_f = pd.concat([roster, pd.DataFrame(
        {"player_id": [fantome], "team_id": [roster["team_id"].iloc[0]]})],
        ignore_index=True)
    pre4 = pipeline.predict_pregame_slate(pl, te, date, roster_f, matchups, season="S2",
                                          n_sims=4000)
    check("la joueuse fantôme obtient bien une ligne",
          fantome in set(pre4["player_id"]))
    ligne = pre4.set_index("player_id").loc[fantome]
    check("ses minutes prévues sont finies et dans [0,48]",
          bool(0 <= ligne["minutes_prevues"] <= 48))
    check("son P(DD) est une probabilité licite",
          bool(0 <= ligne["p_dd"] <= 1))

    # -------------------------------------------------------------------
    # 5-6. Scénarios à vérité connue, construits à la main (pas de bruit
    # aléatoire à filtrer) : une équipe, calendrier de 15 matchs déjà joués,
    # trois joueuses avec des historiques différents.
    #
    #   Y (témoin)   : 30 min à chaque match, 0..14, aucune absence.
    #   Z (irrégulière, même niveau) : 30 min, mais ABSENTE aux matchs
    #                  d'équipe 10-13 (revient au match 14 à 30 min).
    #   X (irrégulière ET niveau réduit au retour) : 30 min sur 0..9, ABSENTE
    #                  10-13, revient au match 14 à 8 min (rôle réduit).
    #
    # Cible de prédiction : le 16ᵉ match d'équipe (team_game_idx = 15).
    # -------------------------------------------------------------------
    print("\n### 5. L'horloge « matchs d'équipe écoulés » vieillit un retour d'absence")
    equipe = 900
    saison5 = "S5"
    rows = []
    for g in range(15):
        for pid, mins in (("Y", 30.0), ("Z", 30.0 if g not in (10, 11, 12, 13) else None),
                          ("X", (30.0 if g < 10 else 8.0) if g not in (10, 11, 12, 13) else None)):
            if mins is None:
                continue
            rows.append({"season": saison5, "season_type": "RS", "game_id": f"E{g}",
                        "game_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=g),
                        "player_id": pid, "player_name": pid, "team_id": equipe,
                        "minutes": mins, "pts": 5.0, "reb": 2.0, "ast": 1.0})
    pg5 = pd.DataFrame(rows)
    tg5 = pd.DataFrame([{"season": saison5, "season_type": "RS", "game_id": f"E{g}",
                        "game_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=g),
                        "team_id": equipe, "minutes": 240.0, "fga": 80.0, "fta": 20.0,
                        "tov": 12.0, "oreb": 10.0, "reb": 40.0} for g in range(15)])
    # une saison antérieure minimale, pour que predict_pregame_baseline ait un
    # prior de ligue/joueuse à sa disposition (comme en production).
    prev = pg5.copy()
    prev["season"] = "S4"
    prev["game_date"] = prev["game_date"] - pd.Timedelta(days=400)
    prev["game_id"] = "P" + prev["game_id"]
    pg_all = pd.concat([prev, pg5], ignore_index=True)
    tg_prev = tg5.copy()
    tg_prev["season"] = "S4"
    tg_prev["game_date"] = tg_prev["game_date"] - pd.Timedelta(days=400)
    tg_prev["game_id"] = "P" + tg_prev["game_id"]
    tg_all = pd.concat([tg_prev, tg5], ignore_index=True)

    date5 = pd.Timestamp("2026-01-01") + pd.Timedelta(days=15)  # 16e match, pas encore joué
    roster5 = pd.DataFrame({"player_id": ["X", "Y", "Z"], "team_id": [equipe] * 3})
    base5 = rotation.predict_pregame_baseline(pg_all, tg_all, date5, saison5, roster5)
    b = base5.set_index("player_id")["baseline_minutes"]
    print(f"  baseline_minutes -- X (absente+niveau réduit) : {b['X']:.1f} min | "
          f"Y (témoin) : {b['Y']:.1f} min | Z (absente, même niveau) : {b['Z']:.1f} min")

    # Comparaison à l'ANCIEN mécanisme (matchs joués, sans le calendrier
    # d'équipe) : sur SES SEULS matchs joués, X a joué 30 min x10 puis 8 min
    # x1 -- son dernier match joué (8 min) n'est qu'« 1 match joué » avant
    # l'avant-dernier (30 min), l'ancien mécanisme ne voit pas les 4 matchs
    # d'équipe manqués entre les deux.
    ancien = rotation.baseline_minutes(pg5[pg5["player_id"] == "X"])
    b_ancien_x = float(ancien["baseline_minutes"].iloc[0])
    print(f"  pour mémoire, ancien mécanisme (matchs joués) sur X : {b_ancien_x:.1f} min")

    check("Y (jamais absente) reste proche de 30 min", abs(b["Y"] - 30.0) < 3.0)
    check("Z (absente, mais AUCUN changement de niveau) reste proche de 30 min "
          "-- une pondération par récence d'une série constante ne bouge pas "
          "la moyenne, seul le POIDS total (donc la confiance) baisse",
          abs(b["Z"] - 30.0) < 3.0)
    check("X (retour à 8 min) descend sous son niveau d'avant l'absence -- "
          "un seul match de retour ne renverse pas 10 matchs à 30 min, mais "
          "le signal de récence est réel", b["X"] < 29.0)
    check("le nouveau mécanisme (horloge d'équipe) donne un chiffre plus bas sur X "
          "que l'ancien (matchs joués), qui sous-pondère l'absence -- écart "
          "modeste avec un seul match de retour, direction correcte",
          b["X"] < b_ancien_x)

    print("\n### 6. Présence irrégulière élargit sigma_minutes, à niveau égal")
    base56 = rotation.predict_pregame_baseline(pg_all, tg_all, date5, saison5, roster5)
    sig56 = rotation.predict_pregame_sigma(pg_all, tg_all, date5, saison5, base56)
    s = sig56.set_index("player_id")
    print(f"  taux_presence -- Y : {s.loc['Y','taux_presence']:.2f} | "
          f"Z : {s.loc['Z','taux_presence']:.2f}")
    print(f"  sigma_minutes -- Y : {s.loc['Y','sigma_minutes']:.2f} | "
          f"Z : {s.loc['Z','sigma_minutes']:.2f}")
    check("Y (toujours présente) a un taux de présence de 1,0",
          abs(s.loc["Y", "taux_presence"] - 1.0) < 1e-9)
    check("Z (absente 4 matchs récents, même niveau que Y) a un taux de présence "
          "réduit", s.loc["Z", "taux_presence"] < 0.8)
    check("Z a donc un sigma_minutes plus élevé que Y, à variance de résidus "
          "et niveau de jeu comparables par ailleurs",
          s.loc["Z", "sigma_minutes"] > s.loc["Y", "sigma_minutes"])

    print("\n### 7. Soirée d'ouverture : aucune ligne de la nouvelle saison en base")
    # S3 = S2 décalée d'un an. Fin de S2 : les 4 derniers matchs ramènent à
    # 10 min tout joueur au-delà de 24 (repos d'avril, tanking) -- le piège :
    # une demi-vie courte sur la fin de S2 verrait ces 10 min.
    pl3 = pl.copy()
    dates_s2 = sorted(pl3.loc[pl3["season"] == "S2", "game_date"].unique())
    repos = pl3["game_date"].isin(dates_s2[-4:]) & (pl3["minutes"] > 24)
    pl3.loc[repos, "minutes"] = 10.0
    reposes = set(pl3.loc[repos, "player_id"])
    def decaler(df):
        d = df[df["season"] == "S2"].copy()
        d["season"] = "S3"
        d["game_date"] = d["game_date"] + pd.Timedelta(days=400)
        d["game_id"] = d["game_id"] + "-S3"
        return d
    pl3 = pd.concat([pl3, decaler(pl3)], ignore_index=True)
    te3 = pd.concat([te, decaler(te)], ignore_index=True)
    ouverture = pd.Timestamp(sorted(pl3.loc[pl3["season"] == "S3", "game_date"].unique())[0])
    roster7 = pl3.loc[pl3["game_date"] == ouverture, ["player_id", "team_id"]].drop_duplicates()
    m7 = te3.loc[te3["game_date"] == ouverture, ["game_id", "team_id"]]
    m7 = m7.merge(m7, on="game_id")
    m7 = m7[m7["team_id_x"] != m7["team_id_y"]]
    o = pipeline.predict_pregame_slate(pl3, te3, ouverture, roster7,
                                       list(zip(m7["team_id_x"], m7["team_id_y"])),
                                       season="S3", n_sims=4000).set_index("player_id")
    check("une ligne par joueur du roster", len(o) == roster7["player_id"].nunique())
    check("la saison visée est S3, pas la dernière saison en base",
          bool((o["season"] == "S3").all()))

    # Vérité 1 : sans match S3, la baseline EST le prior -- baseline S2 du
    # joueur (demi-vie MINUTES_HALF_LIFE_GAMES), chacun n'ayant qu'une équipe.
    s2 = pl3[pl3["season"] == "S2"]
    prior = rotation.baseline_minutes(s2).set_index("player_id")["baseline_minutes"]
    e_min = float((o["minutes_prevues"] - prior.reindex(o.index)).abs().max())
    titulaires = [p for p in o.index if p in reposes]
    print(f"  écart max au prior S2 : {e_min:.2e} min | {len(titulaires)} joueurs reposés "
          f"en fin de S2, minutes prévues moyennes "
          f"{o.loc[titulaires, 'minutes_prevues'].mean():.1f} (repos : 10,0)")
    check("minutes prévues = baseline S2 du joueur, au bit près", e_min < 1e-9)
    # Témoin : l'ancien comportement (fin de S2 prise pour la saison en cours),
    # avec une mémoire COURTE fixée ici (celle du piège), pas celle du profil :
    # depuis M1 (04/10/2026) le profil NBA a une mémoire longue, qui masquerait
    # le piège sans que la correction M2 y soit pour rien.
    ancien = rotation.predict_pregame_baseline(pl3, te3, ouverture, "S2", roster7,
                                               half_life_short=2.0, w_short=1.0,
                                               prior_weight_games=3.0)
    ancien = ancien.set_index("player_id").loc[titulaires, "baseline_minutes"].mean()
    print(f"  témoin, S2 traitée comme saison en cours : {ancien:.1f} min")
    check("les joueurs reposés ne sont plus prévus sur leurs minutes de repos",
          o.loc[titulaires, "minutes_prevues"].mean() > ancien + 5.0)

    # Vérité 2 : dispersion = prior de niveau estimé sur S2, sans résidu
    # propre ni élargissement de présence (aucun match d'équipe en S3). La
    # référence passe par l'ancien chemin, où S3 est présente dans les données.
    niv = rotation.dispersion_prior_by_level(pl3, "S3")
    attendu = np.maximum(np.interp(o["minutes_prevues"], niv["mid"], niv["sigma"]),
                         config.MINUTES_SIGMA_FLOOR)
    e_sig = float(np.abs(o["sigma"].to_numpy() - attendu).max())
    check(f"sigma = prior de niveau de S2 ({e_sig:.2e}), pas le plancher partout",
          e_sig < 1e-9 and bool((o["sigma"] > config.MINUTES_SIGMA_FLOOR).any()))

    # Vérité 3 : archétype de la saison précédente (S2), pas de S1.
    fl = s2.assign(**{f"f_{c}": (s2[c] >= config.DD_THRESHOLD).astype(int)
                      for c in config.CATEGORIES})
    fl["f_dd"] = (sum(fl[f"f_{c}"] for c in config.CATEGORIES) >= 2).astype(int)
    arch_s2 = exp0.player_season_summary(fl).set_index("player_id")["archetype"]
    check("archétype = celui de S2",
          bool((o["archetype"] == arch_s2.reindex(o.index)).all()))
    check("P(DD) licite", bool(o["p_dd"].between(0, 1).all()))

    print("\n### 8. Saison d'une date : calendrier de la ligue, refus hors SEASONS")
    attendus = ({"2026-10-21": "2026-27", "2026-04-12": "2025-26", "2026-08-01": "2026-27"}
                if config.LEAGUE == "nba" else
                {"2026-08-05": "2026", "2026-01-10": "2026", "2025-09-30": "2025"})
    for d, s in attendus.items():
        check(f"{config.LEAGUE} : {d} -> {s}", config.saison_de(pd.Timestamp(d)) == s)
    try:
        pipeline.predict_pregame_slate(pl, te, pd.Timestamp("2030-11-01"), roster,
                                       matchups, n_sims=500)
        check("une date hors SEASONS est refusée", False)
    except ValueError as e:
        check(f"une date hors SEASONS est refusée ({e})", "SEASONS" in str(e))

    print("\n### 9. Réallocation pré-match (audit M5, étape 2), interrupteur")
    from ddvalue.minutes import reallocation as RA
    rot_soir = RA.rotation_avant(pl, date, "S2", sorted({t for m in matchups for t in m}))
    eq = sorted(rot_soir)[0]
    base_eq = pre[pre["team_id"] == eq].sort_values("minutes_prevues", ascending=False)
    absent = int(next(p for p in base_eq["player_id"] if p in rot_soir[eq]))
    rapport = pd.DataFrame({"player_id": [absent], "status": ["OUT"],
                            "captured_at": [date + pd.Timedelta(hours=17)]})
    avant = config.PREGAME_REALLOCATION
    try:
        config.PREGAME_REALLOCATION = False
        off = pipeline.predict_pregame_slate(pl, te, date, roster, matchups, season="S2",
                                             n_sims=4000, availability=rapport).set_index("player_id")
        config.PREGAME_REALLOCATION = True
        on = pipeline.predict_pregame_slate(pl, te, date, roster, matchups, season="S2",
                                            n_sims=4000, availability=rapport).set_index("player_id")
        sans = pipeline.predict_pregame_slate(pl, te, date, roster, matchups, season="S2",
                                              n_sims=4000).set_index("player_id")
        faux = pl.copy()
        fut = faux["game_date"] >= date
        faux.loc[fut, "minutes"] = faux.loc[fut, "minutes"] * 0.2
        on_faux = pipeline.predict_pregame_slate(faux, te, date, roster, matchups, season="S2",
                                                 n_sims=4000, availability=rapport).set_index("player_id")
    finally:
        config.PREGAME_REALLOCATION = avant
    coeq = [p for p in off.index if off.loc[p, "team_id"] == eq and p != absent]
    autres = [p for p in off.index if off.loc[p, "team_id"] != eq]
    gain = float((on.loc[coeq, "minutes_prevues"] - off.loc[coeq, "minutes_prevues"]).sum())
    print(f"  équipe {eq}, titulaire {absent} déclaré OUT : +{gain:.2f} min répartis sur "
          f"{len(coeq)} coéquipiers")
    check("allumé + absent déclaré : les coéquipiers gagnent des minutes", gain > 0.5)
    check("les autres équipes ne bougent pas d'un bit",
          float((on.loc[autres, "minutes_prevues"] - off.loc[autres, "minutes_prevues"])
                .abs().max()) == 0.0)
    check("allumé sans rapport : identique à éteint sans rapport, au bit près",
          float((sans["p_dd"] - pre.set_index("player_id")["p_dd"]).abs().max()) == 0.0)
    check("aucune fuite : falsifier le soir et le futur ne change rien",
          float((on_faux["p_dd"] - on["p_dd"]).abs().max()) == 0.0)

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
