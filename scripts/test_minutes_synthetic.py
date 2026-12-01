"""Validation du module minutes sur données synthétiques à relations de
remplacement CONNUES.

Objectif : vérifier que compute_bumps/primary_rival retrouvent bien les vrais
partenaires de remplacement et le bon ordre de grandeur du bump, avant de
lancer quoi que ce soit sur les vraies données.

Générateur : une équipe de 10 joueurs, 3 paires de rivaux positionnels
désignées (0,1), (2,3), (4,5). Quand l'un des deux est absent, l'autre reçoit
un bump connu de `true_bump` minutes. Les joueurs 6-9 n'ont pas de rival —
sert de groupe de contrôle : aucun bump ne doit leur être détecté à tort.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.minutes import elasticity, rotation

RNG = np.random.default_rng(42)

RIVAL_PAIRS = ((0, 1), (2, 3), (4, 5))
TRUE_BUMP = 8.0
P_ABSENT = 0.15

# Scénario de non-régression du bug 1. Le taux d'absence est volontairement
# élevé pour que chaque paire dispose d'assez de matchs DANS chaque saison :
# ainsi l'IC95% intra-saison est serré autour de zéro, et l'échec éventuel du
# test ne peut venir que de la conflation inter-saisons, pas du bruit.
TURNOVER_P_ABSENT = 0.25
TURNOVER_TREND = 6.0


def simulate_team(team_id: str, n_players: int = 10, n_games: int = 70,
                  seasons=("S1", "S2", "S3")) -> tuple[pd.DataFrame, dict]:
    baselines = RNG.uniform(10, 32, n_players)
    rival_of: dict[int, int] = {}
    for a, b in RIVAL_PAIRS:
        rival_of[a] = b
        rival_of[b] = a

    rows = []
    day = 0
    for season in seasons:
        absent = RNG.random((n_games, n_players)) < P_ABSENT
        for g in range(n_games):
            day += 2
            for p in range(n_players):
                if absent[g, p]:
                    continue  # DNP -> aucune ligne, comme un vrai box score
                mins = baselines[p]
                if p in rival_of and absent[g, rival_of[p]]:
                    mins += TRUE_BUMP
                mins = float(np.clip(mins + RNG.normal(0, 3), 0, 42))
                rows.append({
                    "player_id": f"{team_id}_{p}", "team_id": team_id,
                    "season": season, "game_id": f"{team_id}-{season}-{g}",
                    "game_date": pd.Timestamp("2023-10-01") + pd.Timedelta(days=day),
                    "minutes": mins,
                })
    return pd.DataFrame(rows), rival_of


def simulate_roster_turnover(team_id: str = "T2", n_games: int = 82,
                             seed: int = 1234) -> pd.DataFrame:
    """Scénario de non-régression du bug 1 (conflation inter-saisons).

    Deux saisons sur le MÊME `team_id` — ce qui est le cas réel chez nba_api,
    où l'identifiant d'équipe est stable d'une année sur l'autre alors que le
    roster, lui, ne l'est pas.

    - Saison S1 : joueurs 0-9.
    - Saison S2 : les joueurs 5-9 sont partis, remplacés par 10-14.
    - Aucune relation de remplacement n'est simulée : les minutes de chacun
      sont indépendantes de la présence de n'importe quel coéquipier.
    - En revanche une tendance de saison SANS RAPPORT est injectée : les
      joueurs restants (0-4) gagnent `TURNOVER_TREND` minutes en S2 (montée
      en rôle, nouvel entraîneur, rotation raccourcie).

    Regroupé par `team_id` seul, un joueur parti se lit comme « absent sur
    l'intégralité de S2 » et la tendance se fait passer pour un effet de
    remplacement : bump fantôme d'environ `TURNOVER_TREND` minutes, estimé
    sur ~82 matchs de chaque côté, donc avec un IC95% étroit qui franchit
    allègrement le plancher économique. Scopé par `(team_id, season)`, plus
    aucune paire ne doit ressortir.
    """
    rng = np.random.default_rng(seed)
    rosters = {"S1": list(range(10)), "S2": list(range(5)) + list(range(10, 15))}
    baselines = {p: float(rng.uniform(12, 30)) for p in range(15)}

    rows = []
    day = 0
    for season, roster in rosters.items():
        absent = rng.random((n_games, len(roster))) < TURNOVER_P_ABSENT
        for g in range(n_games):
            day += 2
            for j, p in enumerate(roster):
                if absent[g, j]:
                    continue
                mins = baselines[p]
                if season == "S2" and p < 5:
                    mins += TURNOVER_TREND  # tendance de saison, pas un bump
                rows.append({
                    "player_id": f"{team_id}_{p}", "team_id": team_id,
                    "season": season, "game_id": f"{team_id}-{season}-{g}",
                    "game_date": pd.Timestamp("2023-10-01") + pd.Timedelta(days=day),
                    "minutes": float(np.clip(mins + rng.normal(0, 3), 0, 42)),
                })
    return pd.DataFrame(rows)


def scenario_no_spurious_rival_across_seasons() -> None:
    """Doit produire ZÉRO rival : il n'y a aucune relation de remplacement."""
    df = simulate_roster_turnover()
    bumps = elasticity.compute_bumps(df, min_games=config.MIN_GAMES_FOR_BUMP,
                                     n_boot=300)
    rivals = elasticity.primary_rival(
        bumps, min_bump_ci_lo=config.MIN_BUMP_CI_LO_MINUTES)

    print(f"\n--- Non-régression bug 1 : changement de roster + tendance ---")
    print(f"{len(df)} lignes sur 2 saisons, même team_id, aucun vrai rival")
    print(f"{len(bumps)} paires estimables, {len(rivals)} rivaux retenus")
    if len(rivals):
        print(rivals[["season", "player_b", "player_a", "bump_minutes",
                      "bump_ci_lo", "bump_ci_hi"]].head(10).to_string(index=False)
              if "season" in rivals.columns else
              rivals[["player_b", "player_a", "bump_minutes",
                      "bump_ci_lo", "bump_ci_hi"]].head(10).to_string(index=False))

    assert len(rivals) == 0, (
        f"{len(rivals)} rival(s) fantôme(s) détecté(s) alors que le générateur "
        "n'en contient aucun : les deux rosters de saisons différentes sont "
        "traités comme un roster continu (bug 1)."
    )
    print("OK -- aucun rival fantôme : le regroupement est bien scopé par saison.")


# Scénario de la malédiction du vainqueur.
#
# Les constantes sont CALIBRÉES sur la distribution réellement observée des
# bumps de la saison 2024-25 (5 518 paires estimables), pas choisies à vue :
#
#   moyenne des bumps observés        +0,94 min
#   écart-type des bumps observés      4,10 min
#   largeur médiane de l'IC95%         6,79 min  -> se ~ 1,73 min
#   d'où variance vraie inter-paires   4,10^2 - 1,73^2 ~ 13,8  -> tau ~ 3,7 min
#
# Le point important : dans la réalité, les effets de remplacement varient
# VRAIMENT beaucoup d'une paire à l'autre (une doublure derrière un titulaire
# au même poste a un vrai effet de plusieurs minutes, la plupart des paires
# n'ont presque rien). Un générateur où seules quelques paires ont un effet
# non nul produit une dispersion trop faible et ne déclenche jamais la
# sélection — vérifié : 0,6 % de paires retenues contre 10,8 % en réel.
WEAK_TRUE_BUMP_MEAN = 0.94
WEAK_TRUE_BUMP_SD = 3.7
WEAK_MINUTES_SD = 4.0
WEAK_AVAIL_RANGE = (0.35, 0.95)


def simulate_weak_effects(n_teams: int = 6, n_players: int = 12,
                          n_games: int = 82, seed: int = 99
                          ) -> tuple[pd.DataFrame, dict]:
    """Effets de remplacement hétérogènes et connus, dans un bruit réaliste.

    Chaque paire ordonnée (B, A) reçoit un bump VRAI tiré une fois pour toutes
    dans N(WEAK_TRUE_BUMP_MEAN, WEAK_TRUE_BUMP_SD). Les minutes de B un soir
    donné valent sa baseline plus la somme des bumps vrais des coéquipiers
    absents ce soir-là.

    Les absences étant indépendantes, l'espérance de la différence de moyennes
    estimée par `compute_bumps` pour la paire (B, A) vaut exactement le bump
    vrai de cette paire — les autres coéquipiers contribuent identiquement aux
    deux groupes et s'annulent. La vérité reste donc exacte malgré
    l'additivité.

    Renvoie le dictionnaire de vérité (team, B, A) -> bump vrai, qui permet de
    MESURER le biais de sélection au lieu de le supposer.
    """
    rng = np.random.default_rng(seed)
    rows, truth = [], {}

    for t in range(n_teams):
        team = f"W{t}"
        baselines = rng.uniform(12, 30, n_players)
        avail = rng.uniform(*WEAK_AVAIL_RANGE, n_players)
        true_bump = rng.normal(WEAK_TRUE_BUMP_MEAN, WEAK_TRUE_BUMP_SD,
                               (n_players, n_players))
        np.fill_diagonal(true_bump, 0.0)

        for b in range(n_players):
            for a in range(n_players):
                if a != b:
                    truth[(team, f"{team}_{b}", f"{team}_{a}")] = float(true_bump[b, a])

        # Absences GROUPÉES et dérive de rôle : sans elles, le scénario ne
        # reproduit pas ce qu'on observe en réel. Vérifié — avec des absences
        # indépendantes, le biais de sélection n'est que de +0,7 min, alors
        # que les vraies données montrent +8,20 estimé pour +2,62 réalisé la
        # saison suivante. Le moteur du problème n'est donc PAS le bruit
        # d'échantillonnage, c'est le confond temporel : la période où A est
        # absent est aussi une période où le rôle de B est différent pour des
        # raisons sans rapport.
        absent = _clustered_absences(n_games, n_players, avail, rng)
        drift = rng.normal(0, CLUSTER_DRIFT_SD, n_players)

        for g in range(n_games):
            out = np.flatnonzero(absent[g])
            frac = g / max(1, n_games - 1)
            for p in range(n_players):
                if absent[g, p]:
                    continue
                mins = (baselines[p] + float(true_bump[p, out].sum())
                        + drift[p] * (frac - 0.5) * 2.0)
                rows.append({
                    "player_id": f"{team}_{p}", "team_id": team,
                    "season": "S1", "game_id": f"{team}-{g}",
                    "game_date": pd.Timestamp("2024-10-01") + pd.Timedelta(days=2 * g),
                    "minutes": float(np.clip(
                        mins + rng.normal(0, WEAK_MINUTES_SD), 0, 42)),
                })
    return pd.DataFrame(rows), truth


def _clustered_absences(n_games: int, n_players: int, avail: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    """Matrice d'absences par blocs consécutifs, au taux `avail` par joueur.

    Les absences réelles sont des blessures : elles durent. Mesuré sur
    2024-25, une série dure 9,3 matchs en moyenne contre 3,3 si les absences
    étaient tirées indépendamment.
    """
    absent = np.zeros((n_games, n_players), dtype=bool)
    for p in range(n_players):
        cible = int(round((1.0 - avail[p]) * n_games))
        pose = 0
        while pose < cible:
            length = max(1, int(rng.poisson(CLUSTER_RUN_GAMES)))
            length = min(length, cible - pose)
            start = int(rng.integers(0, max(1, n_games - length)))
            absent[start:start + length, p] = True
            pose += length
    return absent


def _selection_bias(sel: pd.DataFrame, truth: dict, col: str) -> tuple[float, float]:
    """Moyenne de l'estimation retenue, et moyenne de la vérité correspondante."""
    est = sel[col].to_numpy(dtype=float)
    vrai = np.array([truth[(r["team_id"], r["player_b"], r["player_a"])]
                     for _, r in sel.iterrows()])
    return float(est.mean()), float(vrai.mean())


def scenario_shrinkage_corrects_winners_curse() -> None:
    """Ancien pipeline vs nouveau, sur des bumps vrais connus.

    Ancien : IC bootstrap i.i.d., puis argmax parmi les paires dont l'IC
    dépasse le plancher — le filtre est la sélection.
    Nouveau : IC bootstrap par blocs (qui voit la dépendance temporelle), puis
    shrinkage vers la moyenne de population, puis plancher économique.
    """
    df, truth = simulate_weak_effects()

    print("\n--- Biais de sélection : ancien pipeline vs nouveau ---")
    print(f"bumps vrais ~ N({WEAK_TRUE_BUMP_MEAN}, {WEAK_TRUE_BUMP_SD}^2), "
          f"absences groupées, dérive de rôle — calibré sur 2024-25")

    b_old = elasticity.compute_bumps(df, min_games=config.MIN_GAMES_FOR_BUMP,
                                     n_boot=300, block=1)
    sans = elasticity.primary_rival(
        b_old, min_bump_ci_lo=config.MIN_BUMP_CI_LO_MINUTES)

    b_new = elasticity.compute_bumps(df, min_games=config.MIN_GAMES_FOR_BUMP,
                                     n_boot=300,
                                     block=config.MINUTES_BOOT_BLOCK_GAMES)
    sh = elasticity.shrink_bumps(b_new)
    avec = elasticity.primary_rival(
        sh, value_col="bump_shrunk", min_value=config.MIN_BUMP_SHRUNK_MINUTES)

    print(f"{len(b_new)} paires estimables | mu estimé "
          f"{sh.attrs['shrink_mu']:+.2f} min | tau {np.sqrt(sh.attrs['shrink_tau2']):.2f} min")

    assert len(sans) >= 20, (
        f"seulement {len(sans)} paires sélectionnées par l'ancien pipeline : le "
        "générateur n'exerce plus le mécanisme, le test serait vide de sens."
    )

    est_sans, vrai_sans = _selection_bias(sans, truth, "bump_minutes")
    biais_sans = est_sans - vrai_sans
    print(f"\nANCIEN  : {len(sans):3d} rivaux retenus | "
          f"estimé {est_sans:+.2f} min | vrai {vrai_sans:+.2f} min | "
          f"BIAIS {biais_sans:+.2f} min")

    if len(avec):
        est_avec, vrai_avec = _selection_bias(avec, truth, "bump_shrunk")
        biais_avec = est_avec - vrai_avec
        print(f"NOUVEAU : {len(avec):3d} rivaux retenus | "
              f"estimé {est_avec:+.2f} min | vrai {vrai_avec:+.2f} min | "
              f"BIAIS {biais_avec:+.2f} min")
    else:
        biais_avec = 0.0
        print("NOUVEAU :   0 rival retenu — aucun ajustement appliqué, donc "
              "aucun biais introduit.")

    # 1. Le générateur doit bien reproduire le problème, sinon la suite ne
    #    prouve rien.
    assert biais_sans > 2.0, (
        f"biais de sélection de l'ancien pipeline de seulement "
        f"{biais_sans:+.2f} min : le scénario ne reproduit pas ce qui est "
        "observé sur les vraies données (+8,20 estimé pour +2,62 réalisé)."
    )
    # 2. Le nouveau pipeline doit réduire substantiellement ce biais.
    #
    #    Le seuil est à 0,6 et non à zéro : c'est ce que la méthode prétend
    #    faire, pas plus. Calibration contre vérité connue (longueurs de bloc
    #    1 à 30 testées) — le biais résiduel plafonne autour de +1,7 min quelle
    #    que soit la longueur, et le taux de faux positifs de l'IC descend de
    #    9,3 % à 6,1 % sans jamais rejoindre les 2,5 % nominaux.
    #
    #    Ce qui reste tient à deux causes qu'aucun rééchantillonnage ne peut
    #    traiter : (a) la dérive de rôle intra-saison est une tendance
    #    déterministe, pas de la variabilité d'échantillonnage ; (b) l'argmax
    #    de `primary_rival` sélectionne toujours sur la même donnée. Les lever
    #    demande de détendancer les minutes avant l'estimation, et de remplacer
    #    le rival unique par une somme pondérée. Cf. HANDOFF §7.
    assert abs(biais_avec) < 0.6 * biais_sans, (
        f"le nouveau pipeline ne réduit le biais que de {biais_sans:+.2f} à "
        f"{biais_avec:+.2f} min — en dessous de ce qui est attendu."
    )
    # 3. Les deux quantités qui pilotent le shrinkage doivent être retrouvées :
    #    la cible (mu) et la variance vraie inter-paires (tau^2). Une mu ou un
    #    tau^2 faux déplacerait tous les bumps sans qu'on s'en aperçoive.
    assert abs(sh.attrs["shrink_mu"] - WEAK_TRUE_BUMP_MEAN) < 0.6, (
        f"moyenne de population estimée à {sh.attrs['shrink_mu']:+.2f} min "
        f"contre {WEAK_TRUE_BUMP_MEAN} par construction."
    )
    tau_est = np.sqrt(sh.attrs["shrink_tau2"])
    assert abs(tau_est - WEAK_TRUE_BUMP_SD) < 1.2, (
        f"écart-type vrai inter-paires estimé à {tau_est:.2f} min contre "
        f"{WEAK_TRUE_BUMP_SD} par construction — l'estimateur par méthode des "
        "moments est faux."
    )
    print(f"OK -- biais de sélection réduit de {biais_sans:+.2f} à "
          f"{biais_avec:+.2f} min ; il n'est PAS annulé (argmax + dérive).")


# Scénario du bootstrap par blocs. Calibré sur ce qui a été mesuré en 2024-25 :
# une série d'absences dure ~9,3 matchs, et les minutes d'un joueur dérivent de
# ~3,4 min en moyenne entre les deux moitiés de saison.
CLUSTER_RUN_GAMES = 9
CLUSTER_DRIFT_SD = 3.4


def simulate_clustered_absences(n_teams: int = 5, n_players: int = 10,
                                n_games: int = 82, seed: int = 4242
                                ) -> pd.DataFrame:
    """Absences groupées + dérive de rôle, et AUCUN effet de remplacement.

    Le bump vrai de toute paire est exactement zéro. Mais les absences arrivent
    par blocs (blessures) et les minutes de chaque joueur dérivent linéairement
    au fil de la saison. Comparer « matchs où A est absent » à « les autres »
    compare donc deux périodes différentes d'une série qui dérive.

    Un IC honnête doit rester centré sur zéro et couvrir zéro dans ~95 % des
    cas. Un bootstrap qui rééchantillonne les matchs indépendamment ne voit pas
    la dérive et déclare significatif bien trop souvent.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_teams):
        team = f"C{t}"
        baselines = rng.uniform(14, 30, n_players)
        drift = rng.normal(0, CLUSTER_DRIFT_SD, n_players)  # écart début -> fin

        absent = np.zeros((n_games, n_players), dtype=bool)
        for p in range(n_players):
            # séries d'absences: quelques blocs consécutifs par saison
            n_runs = rng.integers(2, 5)
            for _ in range(n_runs):
                length = max(1, int(rng.poisson(CLUSTER_RUN_GAMES)))
                start = int(rng.integers(0, max(1, n_games - length)))
                absent[start:start + length, p] = True

        for g in range(n_games):
            frac = g / max(1, n_games - 1)          # 0 en début, 1 en fin
            for p in range(n_players):
                if absent[g, p]:
                    continue
                mins = baselines[p] + drift[p] * (frac - 0.5) * 2.0
                rows.append({
                    "player_id": f"{team}_{p}", "team_id": team,
                    "season": "S1", "game_id": f"{team}-{g}",
                    "game_date": pd.Timestamp("2024-10-01") + pd.Timedelta(days=2 * g),
                    "minutes": float(np.clip(mins + rng.normal(0, 4.0), 0, 42)),
                })
    return pd.DataFrame(rows)


def scenario_bootstrap_par_blocs() -> None:
    """L'IC i.i.d. doit sur-déclarer, l'IC par blocs doit rester honnête."""
    df = simulate_clustered_absences()

    iid = elasticity.compute_bumps(df, min_games=config.MIN_GAMES_FOR_BUMP,
                                   n_boot=400, block=1)
    blk = elasticity.compute_bumps(df, min_games=config.MIN_GAMES_FOR_BUMP,
                                   n_boot=400,
                                   block=config.MINUTES_BOOT_BLOCK_GAMES)

    # Bump vrai nul partout : un IC95% correct doit exclure zéro par le haut
    # dans ~2,5 % des cas seulement.
    fp_iid = float((iid["bump_ci_lo"] > 0).mean())
    fp_blk = float((blk["bump_ci_lo"] > 0).mean())
    larg_iid = float((iid["bump_ci_hi"] - iid["bump_ci_lo"]).median())
    larg_blk = float((blk["bump_ci_hi"] - blk["bump_ci_lo"]).median())

    print("\n--- Bootstrap par blocs vs i.i.d. (absences groupées, dérive) ---")
    print(f"{len(blk)} paires estimables, bump vrai = 0 partout")
    print(f"  i.i.d.    : IC médian {larg_iid:5.2f} min | "
          f"IC excluant zéro par le haut : {100*fp_iid:5.1f} %  (attendu ~2,5 %)")
    print(f"  par blocs : IC médian {larg_blk:5.2f} min | "
          f"IC excluant zéro par le haut : {100*fp_blk:5.1f} %  (attendu ~2,5 %)")

    assert fp_iid > 0.06, (
        f"le bootstrap i.i.d. ne sur-déclare qu'à {100*fp_iid:.1f} % : le "
        "générateur ne reproduit pas le problème, le test ne prouve rien."
    )
    assert larg_blk > larg_iid, (
        "le bootstrap par blocs devrait produire des IC PLUS LARGES que "
        f"l'i.i.d. ({larg_blk:.2f} vs {larg_iid:.2f})."
    )
    # Seuil à 0,75 et non au nominal 2,5 % : le bootstrap par blocs absorbe la
    # dépendance temporelle des ABSENCES, pas la dérive déterministe du rôle de
    # B au fil de la saison. Aucune longueur de bloc (1 à 30 testées) ne ramène
    # ce taux au nominal. C'est une limite connue et documentée, pas un réglage
    # à pousser : la traiter demande de détendancer les minutes en amont.
    assert fp_blk < 0.75 * fp_iid, (
        f"le bootstrap par blocs ramène le taux de faux positifs de "
        f"{100*fp_iid:.1f} % à seulement {100*fp_blk:.1f} % — insuffisant."
    )
    print("OK -- l'IC par blocs élargit et réduit la sur-déclaration ; "
          "un résidu subsiste, imputable à la dérive de rôle.")


def simulate_carrieres(n_games: int = 82, seed: int = 77) -> pd.DataFrame:
    """Quatre trajectoires aux réponses connues, sur deux saisons.

    - STABLE     : 25 min en S1 comme en S2. La baseline doit rester ~25.
    - PROMU      : 15 min en S1, puis 30 min à partir du match 20 de S2.
                   La baseline doit RATTRAPER la promotion.
    - ROOKIE     : absent de S1, 22 min en S2. Doit être couvert dès le
                   premier match (prior de ligue) puis converger vers 22.
    - TRANSFERE  : 28 min en S1 chez TA, 28 min en S2 chez TB. Sa baseline au
                   premier match chez TB doit valoir ~28, pas la moyenne de
                   ligue : c'est tout l'intérêt d'un prior par joueur et non
                   par (joueur, équipe).
    """
    rng = np.random.default_rng(seed)
    rows = []

    def add(pid, team, season, g, mins):
        rows.append({
            "player_id": pid, "team_id": team, "season": season,
            "game_id": f"{team}-{season}-{g}",
            "game_date": (pd.Timestamp("2024-10-01")
                          + pd.Timedelta(days=2 * g)
                          + pd.Timedelta(days=400 if season == "S2" else 0)),
            "minutes": float(np.clip(mins + rng.normal(0, 2.5), 0, 42)),
        })

    for g in range(n_games):
        add("STABLE", "TA", "S1", g, 25.0)
        add("PROMU", "TA", "S1", g, 15.0)
        add("TRANSFERE", "TA", "S1", g, 28.0)
        add("FIGURANT", "TA", "S1", g, 8.0)   # tire le prior de ligue vers le bas
    for g in range(n_games):
        add("STABLE", "TA", "S2", g, 25.0)
        add("PROMU", "TA", "S2", g, 15.0 if g < 20 else 30.0)
        add("ROOKIE", "TA", "S2", g, 22.0)
        add("TRANSFERE", "TB", "S2", g, 28.0)
        add("FIGURANT", "TA", "S2", g, 8.0)
    return pd.DataFrame(rows)


def scenario_walk_forward_sans_fuite() -> None:
    """La baseline glissante couvre tout le monde ET n'utilise aucun futur."""
    df = simulate_carrieres()
    wf = rotation.walk_forward_baseline(df, "S2")

    joues = df[(df["season"] == "S2") & (df["minutes"] > 0)]
    print("\n--- Baseline glissante : couverture et absence de fuite ---")
    print(f"{len(joues)} matchs joués en S2, {len(wf)} avec une baseline "
          f"({100*len(wf)/len(joues):.0f} % de couverture)")

    assert len(wf) == len(joues), (
        f"{len(joues) - len(wf)} matchs sans baseline : la couverture doit "
        "être totale, c'est la raison d'être de la baseline glissante."
    )

    # --- Test de fuite : on falsifie tout le futur -------------------------
    coupure = df[df["season"] == "S2"]["game_date"].quantile(0.5)
    falsifie = df.copy()
    futur = falsifie["game_date"] > coupure
    falsifie.loc[futur, "minutes"] = np.clip(
        falsifie.loc[futur, "minutes"] * 3.0, 0, 42)
    wf2 = rotation.walk_forward_baseline(falsifie, "S2")

    k = ["player_id", "team_id", "game_id"]
    av = wf[wf["game_date"] <= coupure].set_index(k)["baseline_minutes"]
    av2 = wf2[wf2["game_date"] <= coupure].set_index(k)["baseline_minutes"]
    ecart = float((av - av2.reindex(av.index)).abs().max())
    print(f"écart max sur les prédictions ANTÉRIEURES à la coupure après "
          f"falsification de tout le futur : {ecart:.10f} min")
    assert ecart < 1e-9, (
        f"les prédictions passées bougent de {ecart:.4f} min quand on modifie "
        "le futur : il y a une fuite temporelle."
    )

    # --- Les trajectoires connues sont-elles retrouvées ? ------------------
    def fin(pid, n=15):
        s = wf[wf["player_id"] == pid].sort_values("game_date")
        return float(s["baseline_minutes"].tail(n).mean())

    def debut(pid):
        s = wf[wf["player_id"] == pid].sort_values("game_date")
        return float(s["baseline_minutes"].iloc[0])

    print(f"  STABLE    : début {debut('STABLE'):5.1f} | fin {fin('STABLE'):5.1f}  (vrai 25)")
    print(f"  PROMU     : début {debut('PROMU'):5.1f} | fin {fin('PROMU'):5.1f}  "
          f"(vrai 15 puis 30)")
    print(f"  ROOKIE    : début {debut('ROOKIE'):5.1f} | fin {fin('ROOKIE'):5.1f}  (vrai 22)")
    print(f"  TRANSFERE : début {debut('TRANSFERE'):5.1f} | fin {fin('TRANSFERE'):5.1f}  (vrai 28)")

    assert abs(fin("STABLE") - 25.0) < 2.0, "baseline d'un joueur stable dérive."
    assert fin("PROMU") > 26.0, (
        f"la promotion n'est pas rattrapée : baseline de fin {fin('PROMU'):.1f} "
        "pour 30 min réelles depuis le match 20."
    )
    assert abs(fin("ROOKIE") - 22.0) < 3.0, "le rookie ne converge pas."
    # Le transféré doit démarrer près de 28, pas près de la moyenne de ligue
    # (qui vaut ~19 ici, tirée vers le bas par FIGURANT).
    assert abs(debut("TRANSFERE") - 28.0) < 3.0, (
        f"baseline du transféré à son 1er match chez TB = "
        f"{debut('TRANSFERE'):.1f} min : le prior n'a pas suivi le joueur "
        "d'une équipe à l'autre."
    )
    print("OK -- couverture totale, aucune fuite, trajectoires retrouvées.")


def simulate_dispersions(n_games: int = 82, seed: int = 505) -> tuple[pd.DataFrame, dict]:
    """Des joueurs de même niveau mais de régularité TRÈS différente.

    Tous tournent autour de 26 minutes, mais l'un joue ses 26 minutes comme un
    métronome (sigma 2,5) et l'autre oscille énormément (sigma 10). Un modèle
    qui ne sort qu'une moyenne les traite identiquement, alors que leur
    probabilité de double-double n'a rien à voir : la courbe P(DD) étant en S,
    c'est la largeur de la distribution qui remplit les queues.
    """
    vrais = {"METRONOME": 2.5, "MOYEN": 6.0, "IRREGULIER": 10.0}
    rng = np.random.default_rng(seed)
    rows = []
    for season in ("S1", "S2"):
        for g in range(n_games):
            for pid, sd in vrais.items():
                rows.append({
                    "player_id": pid, "team_id": "TD", "season": season,
                    "game_id": f"TD-{season}-{g}",
                    "game_date": (pd.Timestamp("2024-10-01")
                                  + pd.Timedelta(days=2 * g)
                                  + pd.Timedelta(days=400 if season == "S2" else 0)),
                    "minutes": float(np.clip(26.0 + rng.normal(0, sd), 0, 48)),
                })
    return pd.DataFrame(rows), vrais


def scenario_dispersion_calibree() -> None:
    """Sigma doit distinguer les joueurs ET être calibré (couverture nominale)."""
    df, vrais = simulate_dispersions()
    wf = rotation.walk_forward_baseline(df, "S2")
    prior = rotation.dispersion_prior_by_level(df, "S2")
    disp = rotation.walk_forward_dispersion(wf, prior)

    print("\n--- Dispersion : séparation des joueurs et calibration ---")
    print(f"{'joueur':<12}{'sigma vrai':>11}{'sigma estimé':>14}")
    est = {}
    for pid, sd in vrais.items():
        s = disp[disp["player_id"] == pid].sort_values("game_date")
        est[pid] = float(s["sigma_minutes"].tail(30).mean())
        print(f"{pid:<12}{sd:11.1f}{est[pid]:14.1f}")

    assert est["IRREGULIER"] > est["MOYEN"] > est["METRONOME"], (
        "sigma ne classe pas correctement les joueurs par régularité : "
        f"{est}"
    )
    assert abs(est["METRONOME"] - 2.5) < 2.0, (
        f"sigma du métronome estimé à {est['METRONOME']:.1f} pour 2,5 réel.")
    assert abs(est["IRREGULIER"] - 10.0) < 3.0, (
        f"sigma de l'irrégulier estimé à {est['IRREGULIER']:.1f} pour 10 réel.")

    # --- Calibration : couverture des intervalles -------------------------
    mur = disp[disp["n_res"] >= 20]        # une fois le sigma stabilisé
    z = disp["residu"].abs() / disp["sigma_minutes"]
    zm = mur["residu"].abs() / mur["sigma_minutes"]
    print("\n  intervalle | couverture (tous) | couverture (n>=20)")
    for q, zq in [(0.50, 0.6745), (0.80, 1.2816), (0.95, 1.9600)]:
        c_all, c_mur = float((z <= zq).mean()), float((zm <= zq).mean())
        print(f"     {100*q:5.0f} %  |       {100*c_all:5.1f} %     |     {100*c_mur:5.1f} %")
        assert abs(c_mur - q) < 0.08, (
            f"intervalle {100*q:.0f} % couvre {100*c_mur:.1f} % des cas — "
            "la dispersion n'est pas calibrée."
        )

    # --- Aucune fuite -----------------------------------------------------
    coupure = df[df["season"] == "S2"]["game_date"].quantile(0.5)
    falsifie = df.copy()
    fut = falsifie["game_date"] > coupure
    falsifie.loc[fut, "minutes"] = np.clip(falsifie.loc[fut, "minutes"] * 0.2, 0, 48)
    wf2 = rotation.walk_forward_baseline(falsifie, "S2")
    d2 = rotation.walk_forward_dispersion(
        wf2, rotation.dispersion_prior_by_level(falsifie, "S2"))
    k = ["player_id", "game_id"]
    a = disp[disp["game_date"] <= coupure].set_index(k)["sigma_minutes"]
    b = d2[d2["game_date"] <= coupure].set_index(k)["sigma_minutes"]
    ecart = float((a - b.reindex(a.index)).abs().max())
    print(f"\n  écart max sur sigma AVANT coupure après falsification du "
          f"futur : {ecart:.10f} min")
    assert ecart < 1e-9, f"fuite temporelle dans sigma : {ecart:.4f} min."
    print("OK -- sigma sépare les profils, est calibré, et n'utilise aucun futur.")


def scenario_rival_hors_effectif_est_ecarte() -> None:
    """Un rival parti de l'effectif ne doit plus déclencher d'ajustement."""
    df = simulate_roster_turnover(team_id="T3")
    s1 = df[df["season"] == "S1"]
    bumps = elasticity.compute_bumps(s1, min_games=config.MIN_GAMES_FOR_BUMP,
                                     n_boot=200)
    # Sans filtre, pour garantir qu'il y a bien des rivaux à écarter.
    rivals = elasticity.primary_rival(bumps, min_bump_ci_lo=-99.0)
    restreint = elasticity.restrict_to_roster(rivals, df, "S2")

    partis = {r["player_a"] for _, r in rivals.iterrows()
              if int(r["player_a"].split("_")[1]) >= 5}
    print("\n--- Bug 3 : rival hors effectif la saison d'application ---")
    print(f"{len(rivals)} rivaux appris sur S1, dont {len(partis)} joueurs "
          f"partis avant S2")
    print(f"{len(restreint)} rivaux conservés après restriction à l'effectif S2")

    assert len(rivals) > len(restreint), (
        "aucun rival écarté alors que les joueurs 5-9 ont quitté l'effectif : "
        "restrict_to_roster ne filtre rien."
    )
    encore_la = df[df["season"] == "S2"].groupby("team_id")["player_id"].apply(set)
    for _, r in restreint.iterrows():
        assert r["player_a"] in encore_la[r["team_id"]], (
            f"{r['player_a']} conservé alors qu'il n'est pas dans l'effectif S2."
        )
    print("OK -- seuls les rivaux encore présents sont conservés.")


def main() -> None:
    df, rival_of = simulate_team("T1")
    # Une seule saison d'entraînement, la dernière avant le test — même
    # discipline que run_minutes_backtest.py (config.MINUTES_FIT_SEASON).
    # Entraîner sur S1+S2 poolées produirait deux lignes de rival par joueur
    # et une clé de lookup ambiguë : c'était le bug 2.
    train = df[df["season"] == "S2"].copy()
    test = df[df["season"] == "S3"].copy()

    print(f"train: {len(train)} lignes, test: {len(test)} lignes")

    # --- 1. Détection des rivaux -------------------------------------------
    bumps = elasticity.compute_bumps(train, min_games=5, n_boot=300)
    rivals = elasticity.primary_rival(bumps, min_bump_ci_lo=config.MIN_BUMP_CI_LO_MINUTES)
    print(f"\n{len(bumps)} paires estimables, {len(rivals)} rivaux principaux "
          f"retenus (IC95% du bump excluant zéro)")

    detected_players = set(int(p.split("_")[1]) for p in rivals["player_b"])
    true_rival_players = set(rival_of.keys())
    control_players = set(range(10)) - true_rival_players

    print("\nJoueur | vrai rival | détecté | bump [IC95%]         | verdict")
    n_ok = 0
    for p in sorted(true_rival_players):
        row = rivals[rivals["player_b"] == f"T1_{p}"]
        true_rival = rival_of[p]
        if row.empty:
            print(f"  {p:2d}    |     {true_rival}      |   —     |  (aucun retenu)      | MANQUÉ")
            continue
        r = row.iloc[0]
        detected = int(r["player_a"].split("_")[1])
        ok = detected == true_rival
        n_ok += ok
        print(f"  {p:2d}    |     {true_rival}      |   {detected:2d}    "
              f"|  {r['bump_minutes']:+5.1f} [{r['bump_ci_lo']:+4.1f},{r['bump_ci_hi']:+4.1f}]  "
              f"| {'OK' if ok else 'FAUX'}")

    print("\nJoueurs de contrôle (aucun vrai rival) :")
    n_false_positive = 0
    for p in sorted(control_players):
        row = rivals[rivals["player_b"] == f"T1_{p}"]
        if row.empty:
            print(f"  {p:2d}    |     —      |   —     |  correctement rejeté  | OK")
        else:
            r = row.iloc[0]
            n_false_positive += 1
            print(f"  {p:2d}    |     —      |   {r['player_a']}  "
                  f"|  {r['bump_minutes']:+5.1f} [{r['bump_ci_lo']:+4.1f},{r['bump_ci_hi']:+4.1f}]  "
                  f"| FAUX POSITIF")

    print(f"\nRappel sur rivaux connus : {n_ok}/{len(true_rival_players)}")
    print(f"Faux positifs sur contrôles : {n_false_positive}/{len(control_players)}")
    assert n_ok == len(true_rival_players), "Un rival connu n'a pas été retrouvé."
    assert n_false_positive == 0, "Un joueur de contrôle a reçu un rival fantôme."

    # --- 2. Backtest : élastique vs naïf, sur le test tenu à l'écart -------
    base = rotation.baseline_minutes(train)
    base_lookup = base.set_index(["player_id", "team_id"])["baseline_minutes"].to_dict()
    rival_lookup = rivals.set_index(["team_id", "player_b"])[["player_a", "bump_minutes"]]
    assert rival_lookup.index.is_unique, (
        "clé (team_id, player_b) dupliquée : l'entraînement porte sur "
        "plusieurs saisons (bug 2). Sur un index dupliqué, .loc renvoie un "
        "DataFrame et l'ajustement ne s'applique jamais — en silence."
    )
    pres_all = elasticity._presence_matrix(df)  # présence connue sur train+test

    recs = []
    for _, r in test[test["minutes"] > 0].iterrows():
        key = (r["player_id"], r["team_id"])
        if key not in base_lookup:
            continue
        baseline = base_lookup[key]
        pred_naive = baseline
        pred_elastic = baseline
        rival_out = False

        rkey = (r["team_id"], r["player_id"])
        if rkey in rival_lookup.index:
            a, bump = rival_lookup.loc[rkey, ["player_a", "bump_minutes"]]
            if r["game_id"] in pres_all.index and a in pres_all.columns:
                if pres_all.loc[r["game_id"], a] == 0:
                    pred_elastic = baseline + bump
                    rival_out = True

        recs.append({"minutes_reel": r["minutes"], "pred_naive": pred_naive,
                    "pred_elastic": pred_elastic, "rival_out": rival_out})

    ev = pd.DataFrame(recs)

    def rmse(y, p):
        return float(np.sqrt(np.mean((y - p) ** 2)))

    print(f"\n--- Backtest (n={len(ev)}, dont rival absent={ev['rival_out'].sum()}) ---")
    print(f"Ensemble du test   : naïf RMSE={rmse(ev.minutes_reel, ev.pred_naive):.2f}"
          f"   élastique RMSE={rmse(ev.minutes_reel, ev.pred_elastic):.2f}")
    sub = ev[ev["rival_out"]]
    rmse_naive_sub = rmse(sub.minutes_reel, sub.pred_naive)
    rmse_elastic_sub = rmse(sub.minutes_reel, sub.pred_elastic)
    print(f"Rival absent (n={len(sub)}) : naïf RMSE={rmse_naive_sub:.2f}"
          f"   élastique RMSE={rmse_elastic_sub:.2f}")

    assert rmse_elastic_sub < rmse_naive_sub, (
        "L'ajustement d'élasticité ne bat pas le naïf sur les matchs à rival "
        "absent -- ne devrait pas arriver avec un bump vrai de 8 minutes."
    )
    print("\nOK -- le mécanisme retrouve la vérité connue et améliore la prédiction "
          "spécifiquement là où elle doit le faire.")

    # --- 3. Non-régression : pas de rival fabriqué par un changement de roster
    scenario_no_spurious_rival_across_seasons()

    # --- 4. Le shrinkage corrige-t-il la malédiction du vainqueur ? ---------
    scenario_shrinkage_corrects_winners_curse()

    # --- 5. L'IC tient-il compte de la dépendance temporelle ? -------------
    scenario_bootstrap_par_blocs()

    # --- 6. Bug 3 : rival parti de l'effectif ------------------------------
    scenario_rival_hors_effectif_est_ecarte()

    # --- 7. Baseline glissante : couverture totale, zéro fuite temporelle --
    scenario_walk_forward_sans_fuite()

    # --- 8. Dispersion : séparation, calibration, absence de fuite ---------
    scenario_dispersion_calibree()


if __name__ == "__main__":
    main()
