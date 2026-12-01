"""Profils de ligue (`DDVALUE_LEAGUE`) : chargement, et neutralisation NBA.

Quatre questions :
1. Les deux profils se chargent-ils, et exposent-ils exactement le même jeu de
   constantes ? Une constante oubliée dans un profil doit casser ici, pas
   tomber en production sur un AttributeError un soir de match.
2. Une ligue inconnue échoue-t-elle bruyamment ?
3. `SHRINKAGE_USAGE_BANDS = None` (profil NBA) reproduit-il AU BIT PRÈS le
   `shrink_marginals` de `DxD_algo` (prior par archétype), recopié ci-dessous ?
4. `RATES_HALF_LIFE_GAMES = None` (profil NBA) reproduit-il au bit près le
   `walk_forward_rates` de `DxD_algo` (somme cumulée brute), recopié ci-dessous ?
   Et une demi-vie explicite garde-t-elle bien la décroissance WNBA ?

Vérité connue par construction : les fonctions de référence sont le code de
`DxD_algo` tel quel. Aucun accès réseau, aucun accès à la base.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from ddvalue import config
from ddvalue.analysis import exp0_dependence as E
from ddvalue.rates import player_rates as R
from test_rates_synthetic import simuler


# --- références : code de DxD_algo à l'identique -----------------------------

def ref_shrink_marginals(summary: pd.DataFrame) -> pd.DataFrame:
    """p_hat par joueur-saison et catégorie, prior estimé par archétype."""
    out = summary.copy()
    priors = []
    for cat in E.CATS:
        col = f"p_{cat}"
        out[col] = np.nan
        for arch, idx in out.groupby("archetype").groups.items():
            sub = out.loc[idx]
            a, b = E._beta_prior(sub[f"k_{cat}"].values, sub["n_games"].values)
            out.loc[idx, col] = (sub[f"k_{cat}"] + a) / (sub["n_games"] + a + b)
            priors.append({"archetype": arch, "cat": cat, "alpha": a, "beta": b,
                           "prior_mean": a / (a + b), "conc": a + b})
    out.attrs["priors"] = pd.DataFrame(priors)
    return out


def ref_walk_forward_rates(games, test_season, prior_par_archetype=None):
    saisons = sorted(games["season"].unique())
    idx = saisons.index(test_season)
    passe = games[games["season"].isin(saisons[:idx])]

    ks = {c: R._k_par_categorie(passe, c) if len(passe) else
          config.RATES_PRIOR_POSS_DEFAUT for c in config.CATEGORIES}

    prior = {}
    if idx > 0:
        prec = games[games["season"] == saisons[idx - 1]]
        g = prec.groupby("player_id").agg(
            p=("poss", "sum"), **{c: (c, "sum") for c in config.CATEGORIES})
        for c in config.CATEGORIES:
            prior[c] = (g[c] / g["p"].clip(lower=1.0)).to_dict()

    moy_ligue = {c: float(passe[c].sum() / max(passe["poss"].sum(), 1.0))
                 if len(passe) else 0.0 for c in config.CATEGORIES}

    cur = games[games["season"] == test_season].sort_values(
        ["player_id", "game_date"]).copy()
    grp = cur.groupby("player_id", sort=False)

    out = cur[["player_id", "team_id", "season", "game_id", "game_date",
               "poss"] + list(config.CATEGORIES)].copy()
    out["poss_cum"] = grp["poss"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)

    for c in config.CATEGORIES:
        cum = grp[c].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
        p_prior = cur["player_id"].map(prior.get(c, {}))
        if prior_par_archetype is not None and "archetype" in cur.columns:
            secours = cur["archetype"].map(
                prior_par_archetype.set_index("archetype")[c].to_dict())
            p_prior = p_prior.fillna(secours)
        p_prior = p_prior.fillna(moy_ligue[c]).to_numpy()

        k = ks[c]
        out[f"taux_{c}"] = ((cum.to_numpy() + p_prior * k)
                            / (out["poss_cum"].to_numpy() + k))
        out[f"prior_{c}"] = p_prior
    out.attrs["K"] = ks
    return out.reset_index(drop=True)


# --- données ------------------------------------------------------------------

def resume_synthetique(seed: int = 909) -> pd.DataFrame:
    """Joueur-saisons dont le taux dépend des MINUTES, archétype tiré à part :
    un prior par archétype et un prior par bande d'usage divergent donc."""
    rng = np.random.default_rng(seed)
    n = 240
    minutes = rng.uniform(5.0, 38.0, n)
    n_games = rng.integers(20, 82, n)
    d = pd.DataFrame({"player_id": np.arange(n), "season": "S1",
                      "archetype": rng.choice(["big", "wing", "playmaker", "hub"], n),
                      "minutes_mean": minutes, "n_games": n_games})
    for cat, base in (("pts", 0.30), ("reb", 0.10), ("ast", 0.05)):
        p = np.clip(base * minutes / 20.0, 0.001, 0.95)
        d[f"k_{cat}"] = rng.binomial(n_games, p)
    return d


def charger(ligue: str) -> subprocess.CompletedProcess:
    code = ("import json, ddvalue.config as c; "
            "print(json.dumps({'LEAGUE': c.LEAGUE, 'LEAGUE_ID': c.LEAGUE_ID, "
            "'DB': str(c.DB_PATH.relative_to(c.ROOT).as_posix()), "
            "'noms': sorted(n for n in dir(c) if n.isupper())}))")
    env = dict(os.environ, DDVALUE_LEAGUE=ligue, PYTHONPATH=str(RACINE / "src"))
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=env)


def main() -> None:
    import json

    # --- 1. Chargement des deux profils -----------------------------------------
    print("1. Chargement des profils")
    vus = {}
    for ligue, lid in (("nba", "00"), ("wnba", "10")):
        r = charger(ligue)
        assert r.returncode == 0, f"profil {ligue} ne se charge pas :\n{r.stderr}"
        info = json.loads(r.stdout)
        print(f"   {ligue} : LEAGUE_ID={info['LEAGUE_ID']}, base {info['DB']}, "
              f"{len(info['noms'])} constantes")
        assert info["LEAGUE"] == ligue and info["LEAGUE_ID"] == lid
        assert info["DB"] == f"data/{ligue}/ddvalue.duckdb"
        vus[ligue] = set(info["noms"])
    assert vus["nba"] == vus["wnba"], f"constantes divergentes : {vus['nba'] ^ vus['wnba']}"

    def assignes(p: Path) -> set:
        return {t.targets[0].id for t in ast.parse(p.read_text(encoding="utf-8")).body
                if isinstance(t, ast.Assign)}
    dossier = RACINE / "src" / "ddvalue" / "leagues"
    a, b = assignes(dossier / "nba.py"), assignes(dossier / "wnba.py")
    assert a == b, f"profils asymétriques : {a ^ b}"
    resolus = {n for n in a if f"{n} = _profil.{n}" in
               (RACINE / "src" / "ddvalue" / "config.py").read_text(encoding="utf-8")}
    assert resolus == a, f"constantes de profil non résolues par config.py : {a - resolus}"
    print(f"   profils symétriques, {len(a)} constantes toutes résolues par config.py")

    # Périmètre gelé : valeurs écrites dans PRE_REGISTRATION_NBA.md §1, en dur
    # ici volontairement (vérité connue). La WNBA l'hérite, faute de
    # pré-enregistrement propre (leagues/wnba.py).
    import importlib
    for ligue in ("nba", "wnba"):
        p = importlib.import_module(f"ddvalue.leagues.{ligue}")
        seg = (p.SEGMENT_ARCHETYPE, p.SEGMENT_MIN_MINUTES, p.SEGMENT_MAX_MINUTES)
        assert seg == ("big", 20.0, 34.0), f"périmètre gelé altéré ({ligue}) : {seg}"
    print("   périmètre gelé (big, 20-34 min) identique au pré-enregistrement")

    # --- 2. Ligue inconnue ---------------------------------------------------------
    r = charger("euroleague")
    print(f"\n2. Ligue inconnue : code de sortie {r.returncode}")
    assert r.returncode != 0, "une ligue inconnue se charge silencieusement."

    # --- 3. shrink_marginals, bandes None == DxD_algo -------------------------
    resume = resume_synthetique()
    config.SHRINKAGE_USAGE_BANDS = None
    obtenu = E.shrink_marginals(resume)
    attendu = ref_shrink_marginals(resume)
    pd.testing.assert_frame_equal(obtenu, attendu, check_exact=True)
    pd.testing.assert_frame_equal(obtenu.attrs["priors"], attendu.attrs["priors"],
                                  check_exact=True)
    config.SHRINKAGE_USAGE_BANDS = 5
    bandes = E.shrink_marginals(resume)
    ecart = float((bandes["p_pts"] - attendu["p_pts"]).abs().max())
    print(f"\n3. shrink_marginals, bandes None : identique au code DxD_algo, bit à bit ; "
          f"bandes=5 s'en écarte de {ecart:.4f} au max")
    assert ecart > 1e-3, "les bandes d'usage ne changent rien : le test ne discrimine pas."

    # --- 4. walk_forward_rates, demi-vie None == DxD_algo ----------------------
    games, _ = simuler()
    config.RATES_HALF_LIFE_GAMES = None
    obtenu = R.walk_forward_rates(games, "S2")
    attendu = ref_walk_forward_rates(games, "S2")
    pd.testing.assert_frame_equal(obtenu, attendu, check_exact=True)
    assert obtenu.attrs["K"] == attendu.attrs["K"]
    decroit = R.walk_forward_rates(games, "S2", half_life_games=15.0)
    ecart = float((decroit["taux_pts"] - attendu["taux_pts"]).abs().max())
    print(f"\n4. walk_forward_rates, demi-vie None : identique au code DxD_algo, bit à "
          f"bit ; demi-vie 15 s'en écarte de {ecart:.5f} au max")
    assert ecart > 1e-4, "la demi-vie explicite ne décroît plus : chemin WNBA cassé."

    import importlib
    for lg in ("nba", "wnba"):
        pr = importlib.import_module(f"ddvalue.leagues.{lg}")
        for n, prm in (pr.REPERAGE_SEUIL or {}).items():
            t = np.asarray(prm["table"], float)
            assert len(t) == 21 and np.all(np.diff(t) >= 0) and t.min() >= 0 and t.max() <= 1, \
                f"{lg} N={n} : table de cote seuil invalide"
            assert prm["sigma"] > 0 and 0 < prm["p_max"] <= 1 and len(prm["minutes"]) == 3, (lg, n)
            assert len(prm["taux"]) == 5 and all(len(c) == 2 for c in prm["taux"]), (lg, n)
    print("\n5. tables de cote seuil : 21 points, croissantes, dans [0, 1] (ou neutralisées)")

    print("\nOK — profils symétriques, neutralisation NBA exacte.")


if __name__ == "__main__":
    main()
