"""Validation du test de calibration lui-même.

Ce test protège contre l'erreur qui a été commise le 26 juillet 2026 : lire une
ECE comme si sa valeur de référence était zéro.

Quatre questions :
1. Sur un modèle PARFAITEMENT calibré, l'ECE observée est-elle strictement
   positive, et le test la déclare-t-il non suspecte ?
2. L'ECE de référence grandit-elle bien quand l'échantillon rétrécit ?
3. Un modèle réellement biaisé est-il détecté ?
4. La p-value est-elle bien uniforme sous l'hypothèse nulle ? (sinon le test
   ment sur son propre taux d'erreur)

Aucun accès réseau, aucun accès à la base.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ddvalue.analysis import calibration as C


def check(label, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    assert cond, label


def main() -> None:
    rng = np.random.default_rng(2024)

    print("### 1. Un modèle parfaitement calibré affiche une ECE > 0")
    p = rng.uniform(0.05, 0.60, 2000)
    y = (rng.uniform(size=len(p)) < p).astype(float)
    t = C.calibration_test(p, y, seed=1)
    print(f"  n=2000 : ECE observée {t.ece:.2f} pt | référence "
          f"{t.ece_null_mean:.2f} ± {t.ece_null_sd:.2f} | p={t.p_value:.3f}")
    check("l'ECE d'un modèle parfait est strictement positive",
          t.ece_null_mean > 0.5)
    check("un modèle parfait n'est pas déclaré suspect", not t.suspect)

    print("\n### 2. La référence grandit quand l'échantillon rétrécit")
    refs = []
    for n in (20_000, 5_000, 1_000, 300):
        pn = rng.uniform(0.05, 0.60, n)
        yn = (rng.uniform(size=n) < pn).astype(float)
        tn = C.calibration_test(pn, yn, n_sims=200, seed=2)
        refs.append(tn.ece_null_mean)
        print(f"  n={n:6d} : ECE de référence {tn.ece_null_mean:.2f} pt")
    # `refs` est rangée par n DÉCROISSANT, donc elle doit être croissante.
    check("la référence croît quand l'échantillon rétrécit",
          all(a < b for a, b in zip(refs, refs[1:])))

    print("\n### 3. Un vrai biais est détecté")
    # mêmes probabilités affichées, mais réalité décalée de 4 points
    p3 = rng.uniform(0.10, 0.60, 2000)
    y3 = (rng.uniform(size=len(p3)) < np.clip(p3 + 0.04, 0, 1)).astype(float)
    t3 = C.calibration_test(p3, y3, seed=3)
    print(f"  biais de +4 pt : ECE {t3.ece:.2f} vs référence "
          f"{t3.ece_null_mean:.2f} | p={t3.p_value:.3f}")
    check("un biais de 4 points est détecté", t3.suspect)

    # un biais de 1 point sur 2000 lignes ne doit PAS être détectable : c'est
    # la limite de résolution, et il faut qu'elle soit connue.
    y4 = (rng.uniform(size=len(p3)) < np.clip(p3 + 0.01, 0, 1)).astype(float)
    t4 = C.calibration_test(p3, y4, seed=4)
    print(f"  biais de +1 pt : ECE {t4.ece:.2f} vs référence "
          f"{t4.ece_null_mean:.2f} | p={t4.p_value:.3f}  "
          f"-> {'détecté' if t4.suspect else 'NON détecté (limite de résolution)'}")

    print("\n### 4. La p-value est uniforme sous l'hypothèse nulle")
    pvals = []
    for i in range(120):
        pp = rng.uniform(0.05, 0.60, 1500)
        yy = (rng.uniform(size=len(pp)) < pp).astype(float)
        pvals.append(C.calibration_test(pp, yy, n_sims=120, seed=i).p_value)
    pvals = np.array(pvals)
    taux = float((pvals < 0.05).mean())
    print(f"  taux de faux positifs à 5 % : {100*taux:.1f} % (attendu ~5 %)")
    print(f"  médiane des p-values : {np.median(pvals):.3f} (attendue ~0,5)")
    check(f"le taux de faux positifs reste raisonnable ({100*taux:.1f} %)",
          taux < 0.12)
    check("la médiane des p-values est proche de 0,5",
          abs(np.median(pvals) - 0.5) < 0.15)

    print("\n### Règle d'arrêt amendée (03/10/2026) : ECE OU z ≤ −1,96")
    rng2 = np.random.default_rng(31)
    p = rng2.uniform(0.25, 0.55, 1500)
    y_sur = (rng2.uniform(size=1500) < p - 0.12).astype(float)   # modèle trop haut de 12 pt
    r = C.test_arret(p, y_sur)
    print(f"  surestimation de 12 pt, n = 1500 : z = {r['z']:+.2f}, rejet = {r['rejet']}")
    check("une surestimation franche est rejetée", r["rejet"] and r["z"] <= -1.96)
    rejets = []
    for _ in range(300):
        pp = rng2.uniform(0.25, 0.55, 200)
        rejets.append(C.test_arret(pp, (rng2.uniform(size=200) < pp).astype(float))["rejet"])
    taux_arret = float(np.mean(rejets))
    print(f"  calibration parfaite, n = 200 : rejet {100*taux_arret:.1f} % (au plus ~7,5 % attendu)")
    check("taux de faux rejets compatible avec 5 % + 2,5 %", taux_arret < 0.12)

    print("\nTous les tests sont passés.")


if __name__ == "__main__":
    main()
