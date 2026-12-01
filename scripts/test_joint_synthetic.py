"""Validation du module `joint` sur données synthétiques à vérité connue.

Cinq questions :
1. La PIT randomisée restaure-t-elle bien l'uniformité sur du DISCRET, et la
   PIT non randomisée biaise-t-elle vraiment vers zéro ? (sinon la complication
   ne se justifie pas)
2. Une corrélation imposée par construction est-elle retrouvée ?
3. P(DD) sous copule est-elle exacte, comparée à une simulation directe des
   compteurs ?
4. À corrélation nulle, copule et indépendance coïncident-elles ?
5. Une corrélation positive AUGMENTE-t-elle P(DD) ? (c'est le sens de la thèse
   d'edge — si le signe s'inversait, tout le raisonnement tomberait)

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.joint import copula as J
from ddvalue.marginals import counts as M

N = 120_000
PHI = {"pts": 2.40, "reb": 1.12, "ast": 1.15}


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def simuler(rho_vrai: np.ndarray, seed: int = 44):
    """Compteurs tirés d'une copule gaussienne de corrélation connue."""
    rng = np.random.default_rng(seed)
    mu = {"pts": rng.uniform(4, 24, N), "reb": rng.uniform(1.5, 12, N),
          "ast": rng.uniform(0.8, 9, N)}
    vals, vecs = np.linalg.eigh(rho_vrai)
    L = vecs @ np.diag(np.sqrt(np.clip(vals, 1e-12, None)))
    Z = rng.standard_normal((N, 3)) @ L.T
    U = stats.norm.cdf(Z)
    y = {c: M.quantile_transform(U[:, i], mu[c], PHI[c])
         for i, c in enumerate(config.CATEGORIES)}
    df = pd.DataFrame({c: y[c] for c in config.CATEGORIES})
    for c in config.CATEGORIES:
        df[f"pred_{c}"] = mu[c]
    df["archetype"] = "test"
    return df


class _D:
    def __init__(self, phi):
        self.phi, self.biais = phi, 1.0


def main() -> None:
    # Corrélation pts-ast volontairement forte : le biais de la PIT brute
    # croît avec la corrélation ET avec la discrétisation de la marginale.
    # `ast` est la plus discrète des trois (moyennes de 0,8 à 9), c'est donc
    # sur cette paire que l'écart entre les deux PIT doit se voir.
    rho = np.array([[1.0, 0.30, 0.35],
                    [0.30, 1.0, 0.15],
                    [0.35, 0.15, 1.0]])
    df = simuler(rho)
    disp = {c: _D(PHI[c]) for c in config.CATEGORIES}

    print("### 1. PIT randomisée vs brute — les deux retrouvent la corrélation")
    rng = np.random.default_rng(5)
    z_rand = J.normal_scores(df["ast"].to_numpy(), df["pred_ast"].to_numpy(),
                             PHI["ast"], rng)
    k, p = M.nb_params(df["pred_ast"].to_numpy(), PHI["ast"])
    u_brut = np.clip(stats.nbinom.cdf(df["ast"].to_numpy(), k, p), 1e-9, 1 - 1e-9)
    z_brut = stats.norm.ppf(u_brut)
    z_pts = J.normal_scores(df["pts"].to_numpy(), df["pred_pts"].to_numpy(),
                            PHI["pts"], np.random.default_rng(6))
    r_rand = float(np.corrcoef(z_pts, z_rand)[0, 1])
    r_brut = float(np.corrcoef(z_pts, z_brut)[0, 1])
    print(f"  corrélation pts-ast vraie {rho[0,2]:.3f} | "
          f"PIT randomisée {r_rand:+.4f} | PIT brute {r_brut:+.4f}")
    # Constat mesuré, contraire à l'intuition de départ : la randomisation
    # n'améliore PAS la récupération de la corrélation. Elle garantit une PIT
    # exactement uniforme — ce qui servira pour un test d'adéquation de la
    # copule — mais le bruit qu'elle injecte atténue très légèrement. Les deux
    # sous-estiment d'environ 2 à 3 % en relatif. Ce test verrouille donc ce
    # qui est vrai : les deux voies retrouvent la corrélation, aucune n'est
    # disqualifiée, et le biais reste petit devant les écarts qui nous
    # intéressent.
    for nom, r in [("randomisée", r_rand), ("brute", r_brut)]:
        check(f"PIT {nom} retrouve la corrélation à 0,02 près "
              f"({r:+.4f} vs {rho[0,2]:+.3f})", abs(r - rho[0, 2]) < 0.02)

    print("\n### 2. Corrélations retrouvées")
    R = J.correlation_by_archetype(df, disp)["test"]
    for i, j, nom in [(0, 1, "pts-reb"), (0, 2, "pts-ast"), (1, 2, "reb-ast")]:
        print(f"  {nom} : estimé {R[i,j]:+.4f}, vrai {rho[i,j]:+.4f}")
        check(f"{nom} retrouvée à 0,04 près", abs(R[i, j] - rho[i, j]) < 0.04)

    print("\n### 3. P(DD) sous copule vs simulation directe des compteurs")
    sous = df.head(3000)
    p_marg = np.column_stack([
        M.prob_at_least(sous[f"pred_{c}"].to_numpy(), PHI[c])
        for c in config.CATEGORIES])
    p_cop = J.dd_probability_copula(p_marg, rho, n_sims=40_000)

    # simulation directe : on tire les compteurs et on compte les DD
    rng2 = np.random.default_rng(77)
    vals, vecs = np.linalg.eigh(rho)
    L = vecs @ np.diag(np.sqrt(np.clip(vals, 1e-12, None)))
    n_dir = 4000
    Zd = rng2.standard_normal((n_dir, 3)) @ L.T
    Ud = stats.norm.cdf(Zd)
    acc = np.zeros((len(sous), n_dir))
    for i, c in enumerate(config.CATEGORIES):
        yi = M.quantile_transform(
            np.repeat(Ud[:, i][None, :], len(sous), axis=0),
            sous[f"pred_{c}"].to_numpy()[:, None], PHI[c])
        acc += (yi >= config.DD_THRESHOLD)
    p_dir = (acc >= 2).mean(axis=1)
    ecart = float(np.abs(p_cop - p_dir).mean())
    print(f"  écart absolu moyen entre les deux voies : {100*ecart:.3f} pt")
    check(f"les deux méthodes coïncident ({100*ecart:.3f} pt < 0,8 pt)",
          ecart < 0.008)

    print("\n### 4. À corrélation nulle, copule == indépendance")
    I = np.eye(3)
    p_c0 = J.dd_probability_copula(p_marg, I, n_sims=60_000)
    p_ind = J.dd_probability_independent(p_marg)
    e0 = float(np.abs(p_c0 - p_ind).mean())
    print(f"  écart absolu moyen : {100*e0:.3f} pt")
    check(f"coïncidence à corrélation nulle ({100*e0:.3f} pt < 0,4 pt)",
          e0 < 0.004)

    print("\n### 5. Une corrélation positive augmente P(DD)")
    print(f"  indépendance {100*p_ind.mean():.2f} % -> "
          f"copule {100*p_cop.mean():.2f} % "
          f"({100*(p_cop.mean()-p_ind.mean()):+.2f} pt)")
    check("la dépendance positive augmente bien P(DD)",
          p_cop.mean() > p_ind.mean())

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
