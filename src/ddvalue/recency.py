"""Pondération de forme récente, sur l'horloge du calendrier D'ÉQUIPE.

Mécanisme partagé par `minutes.rotation` et `rates.player_rates`, ajouté le
06/08/2026 à la demande de l'auteur : les deux modules pondéraient déjà par
récence, mais sur la séquence des matchs JOUÉS par la joueuse — une absence
de 3 matchs n'y laisse aucune trace, le dernier match réel est traité comme
s'il datait d'hier. Toute pondération ici se fait sur l'écart en MATCHS
D'ÉQUIPE écoulés (`possessions.pace.team_game_index`), joués ou non par la
joueuse, pour qu'un retour d'absence soit correctement vieilli.

Noyau à deux paliers : `w(e) = w_court * rho_court**e + (1 - w_court) *
rho_long**e`, somme de deux exponentielles plutôt qu'une seule — dégénère en
noyau simple à un seul palier si `w_court = 1.0` ou `half_life_long is None`.
C'est un choix parmi deux lectures possibles de « deux paliers » : un mélange
UNIQUE de poids (retenu ici, compatible avec la formule Gamma-Poisson des
taux qui a besoin d'une somme pondérée unique numérateur/dénominateur), pas
deux niveaux calculés séparément puis mélangés. `config.py` documente le
choix retenu après balayage empirique.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def kernel_weights(elapsed: np.ndarray, half_life_short: float,
                   half_life_long: float | None = None,
                   w_short: float = 1.0) -> np.ndarray:
    """Poids de récence pour un vecteur d'écarts (en matchs d'équipe)."""
    rho_s = 0.5 ** (1.0 / max(half_life_short, 1e-9))
    w = rho_s ** elapsed
    if half_life_long is not None and w_short < 1.0:
        rho_l = 0.5 ** (1.0 / max(half_life_long, 1e-9))
        w = w_short * w + (1.0 - w_short) * (rho_l ** elapsed)
    return w


def weighted_sums(df: pd.DataFrame, value_cols: list[str], idx_col: str,
                  group_col: str, half_life_short: float,
                  half_life_long: float | None = None,
                  w_short: float = 1.0) -> dict[str, np.ndarray]:
    """Sommes pondérées par récence des `value_cols`, sur les lignes
    STRICTEMENT antérieures du même `group_col` (au sens de `idx_col`).

    Retourne un dict de tableaux alignés sur `df` (index remis à plat) :
    une clé par colonne de `value_cols`, plus `"_w"` (somme des poids —
    l'équivalent d'un effectif pondéré) et `"_n"` (nombre de lignes
    antérieures, non pondéré, pour diagnostic).

    Une boucle par groupe (joueuse-équipe-saison, quelques dizaines de
    lignes chacun) : les tailles en jeu (une saison WNBA, quelques centaines
    de joueuses) rendent une vectorisation plus poussée inutile.
    """
    d = df.reset_index(drop=True)
    out = {c: np.zeros(len(d)) for c in value_cols}
    out["_w"] = np.zeros(len(d))
    out["_n"] = np.zeros(len(d))

    for _, g in d.groupby(group_col, sort=False):
        order = np.argsort(g[idx_col].to_numpy())
        loc = g.index.to_numpy()[order]
        idx = g[idx_col].to_numpy(dtype=float)[order]
        vals = {c: g[c].to_numpy(dtype=float)[order] for c in value_cols}
        n = len(loc)
        for i in range(1, n):
            elapsed = idx[i] - idx[:i]
            w = kernel_weights(elapsed, half_life_short, half_life_long, w_short)
            wsum = float(w.sum())
            if wsum <= 0:
                continue
            for c in value_cols:
                out[c][loc[i]] = float(np.dot(w, vals[c][:i]))
            out["_w"][loc[i]] = wsum
            out["_n"][loc[i]] = i
    return out


def presence_rate(team_sched_idx: np.ndarray, player_played_idx: np.ndarray,
                  target_idx: float, window: int) -> tuple[float, int]:
    """Fraction des `window` derniers matchs D'ÉQUIPE (strictement avant
    `target_idx`) où la joueuse a une ligne jouée.

    Pas pondéré par récence — une fenêtre stricte, volontairement simple : le
    signal cherché est « a-t-elle été présente récemment », pas une moyenne
    lissée. `n_team` (nombre de matchs d'équipe réellement disponibles dans
    la fenêtre) est renvoyé pour ne pas pénaliser un début de saison où la
    fenêtre n'est pas encore pleine.
    """
    fenetre = team_sched_idx[(team_sched_idx >= target_idx - window)
                             & (team_sched_idx < target_idx)]
    n_team = len(fenetre)
    if n_team == 0:
        return 1.0, 0
    n_joues = int(np.isin(fenetre, player_played_idx).sum())
    return n_joues / n_team, n_team
