"""Validation du module `marginals` sur données synthétiques à vérité connue.

Cinq questions :
1. `phi` et le facteur de biais sont-ils retrouvés quand on les impose ?
2. La paramétrisation k = mu/(phi-1) donne-t-elle bien Var = phi × mu ?
3. P(compteur >= 10) est-elle calibrée sur des données NB simulées ?
4. La transformation quantile reproduit-elle la bonne marginale — condition
   nécessaire pour que la copule du module `joint` soit correcte ?
5. Un k FIXE échoue-t-il là où le k proportionnel réussit ? (sinon le module
   ne sert à rien)

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue import config
from ddvalue.marginals import counts as M

PHI_VRAI = 2.40
BIAIS_VRAI = 1.05
N = 200_000


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def simuler(mu: np.ndarray, phi: float, seed: int = 808) -> np.ndarray:
    """Tire des comptages de moyenne `mu` et variance `phi × mu`."""
    rng = np.random.default_rng(seed)
    k, p = M.nb_params(mu, phi)
    return rng.negative_binomial(k, p)


def main() -> None:
    rng = np.random.default_rng(11)
    # Niveaux très étalés : c'est justement là qu'un k fixe se casse.
    mu = rng.uniform(1.5, 26.0, N)

    print("### 1. phi et biais retrouvés")
    y = simuler(mu * BIAIS_VRAI, PHI_VRAI)
    d = M.estimate_dispersion(y, mu)
    print(f"  phi estimé {d.phi:.3f} (vrai ~{PHI_VRAI * BIAIS_VRAI:.2f} "
          f"avec le biais), biais estimé {d.biais:.4f} (vrai {BIAIS_VRAI})")
    check(f"biais retrouvé à 1 % près", abs(d.biais - BIAIS_VRAI) < 0.01)

    y0 = simuler(mu, PHI_VRAI, seed=909)
    d0 = M.estimate_dispersion(y0, mu)
    check(f"phi retrouvé sans biais : {d0.phi:.3f} vs {PHI_VRAI}",
          abs(d0.phi - PHI_VRAI) < 0.05)
    check(f"biais neutre détecté : {d0.biais:.4f}", abs(d0.biais - 1.0) < 0.01)

    print("\n### 2. Var = phi × mu par construction")
    for m in (3.0, 10.0, 25.0):
        k, p = M.nb_params(np.array([m]), PHI_VRAI)
        var = float(stats.nbinom.var(k, p)[0])
        check(f"mu={m:5.1f} -> var={var:6.2f}, attendu {PHI_VRAI*m:6.2f}",
              abs(var - PHI_VRAI * m) < 1e-6)

    print("\n### 3. P(>=10) calibrée sur données simulées")
    p10 = M.prob_at_least(mu, PHI_VRAI, 10)
    reel = (y0 >= 10).astype(float)
    ecart = abs(float(p10.mean()) - float(reel.mean()))
    print(f"  prédit {100*p10.mean():.2f} %, observé {100*reel.mean():.2f} %")
    check(f"écart agrégé {100*ecart:.3f} pt < 0,3 pt", ecart < 0.003)

    # Comparaison par bande, jugée en ÉCARTS-TYPES et non en points absolus.
    # Une bande peu peuplée a une erreur-type de plusieurs points : y exiger
    # 1 pt d'écart serait exiger mieux que ce que le bruit permet de mesurer.
    b = np.clip((p10 * 10).astype(int), 0, 9)
    pire_sigma, pire_bande = 0.0, None
    for i in range(10):
        s = b == i
        n = int(s.sum())
        if n < 100:
            continue
        att, obs = float(p10[s].mean()), float(reel[s].mean())
        se = np.sqrt(max(att * (1 - att), 1e-12) / n)
        z = abs(obs - att) / max(se, 1e-12)
        if z > pire_sigma:
            pire_sigma, pire_bande = z, (i, n, att, obs)
    i, n, att, obs = pire_bande
    print(f"  pire bande : [{i/10:.1f},{(i+1)/10:.1f}) n={n}, "
          f"attendu {100*att:.2f} %, observé {100*obs:.2f} % "
          f"-> {pire_sigma:.1f} sigma")
    check(f"aucune bande ne dévie de plus de 4 sigma ({pire_sigma:.1f})",
          pire_sigma < 4.0)

    print("\n### 4. La transformation quantile reproduit la marginale")
    u = rng.uniform(0, 1, N)
    ech = M.quantile_transform(u, mu, PHI_VRAI)
    print(f"  moyenne {ech.mean():.3f} (attendue {mu.mean():.3f}), "
          f"P(>=10) {100*(ech>=10).mean():.2f} % "
          f"(attendue {100*p10.mean():.2f} %)")
    check("moyenne conservée", abs(ech.mean() - mu.mean()) < 0.1)
    check("P(>=10) conservée",
          abs((ech >= 10).mean() - p10.mean()) < 0.005)

    print("\n### 5. Un k FIXE échoue là où le k proportionnel réussit")
    # k fixe calibré globalement, comme le faisait la version initiale
    k_fixe = mu.mean() ** 2 / max(float(np.mean((y0 - mu) ** 2)) - mu.mean(), 1e-6)
    p_fixe = stats.nbinom.sf(9, k_fixe, k_fixe / (k_fixe + mu))

    def ece(p):
        bb = np.clip((p * 10).astype(int), 0, 9)
        t = 0.0
        for i in range(10):
            s = bb == i
            if s.sum():
                t += s.mean() * abs(p[s].mean() - reel[s].mean())
        return 100 * t

    e_fixe, e_prop = ece(p_fixe), ece(p10)
    print(f"  ECE k fixe (k={k_fixe:.1f}) : {e_fixe:.2f} pt")
    print(f"  ECE k proportionnel        : {e_prop:.2f} pt")
    check(f"le k proportionnel fait mieux ({e_prop:.2f} < {e_fixe:.2f})",
          e_prop < e_fixe)

    print("\n### 6. Calibration par archétype")
    # Deux populations de dispersion très différente, mélangées. Une
    # calibration globale donnerait un phi intermédiaire, faux pour les deux.
    mu_a = rng.uniform(2, 20, 40_000)
    mu_b = rng.uniform(2, 20, 40_000)
    ya = simuler(mu_a, 1.30, seed=1)
    yb2 = simuler(mu_b, 3.20, seed=2)
    import pandas as pd
    df = pd.DataFrame({
        "archetype": ["calme"] * len(mu_a) + ["agite"] * len(mu_b),
        **{c: np.concatenate([ya, yb2]) for c in config.CATEGORIES},
        **{f"pred_{c}": np.concatenate([mu_a, mu_b])
           for c in config.CATEGORIES},
    })
    par = M.fit_by_archetype(df)
    g = par["_global"]["pts"].phi
    print(f"  phi global {g:.2f} | calme {par['calme']['pts'].phi:.2f} "
          f"(vrai 1,30) | agité {par['agite']['pts'].phi:.2f} (vrai 3,20)")
    check("phi 'calme' retrouvé", abs(par["calme"]["pts"].phi - 1.30) < 0.12)
    check("phi 'agité' retrouvé", abs(par["agite"]["pts"].phi - 3.20) < 0.20)
    check("le phi global est bien intermédiaire, donc faux pour les deux",
          par["calme"]["pts"].phi < g < par["agite"]["pts"].phi)

    petit = df.head(50).copy()
    petit["archetype"] = "rare"
    check("un archétype trop peu peuplé ne crée pas d'entrée",
          "rare" not in M.fit_by_archetype(petit))

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
