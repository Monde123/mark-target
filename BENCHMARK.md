# Protocole de Benchmark et Métriques d'Évaluation

Ce document formalise les critères quantitatifs, la formulation exacte des métriques sans plafonnement artificiel et les mesures empiriques réelles du moteur **`mark-target` (v2.0.0)**.

---

## 1. Tableau Comparatif des Approches de Retargeting

| Critère d'évaluation | `mark-target` (Marqueurs + SVD + Foot-Lock 2-Bone) | Transfert Direct (Joint-to-Joint) | IK Positionnelle Complète (FABRIK / CCD) | Transfert de Skinning (Dense) |
|---|---|---|---|---|
| **Gestion du Roll (3 DoF)** | **Complète** (3+ marqueurs non colinéaires par segment) | Dépendante d'axes de bind-pose identiques | Indéterminée sans pole vectors manuels | Agit sur maillage, pas sur squelette |
| **Indépendance de rig / axes / pose repos** | **Totale** (`world_basis_alignment` + $F_{\text{src}} F_{\text{tgt}}^T$ + topologie) | Nulle | Partielle | Nulle |
| **Préservation des longueurs d'os** | **Strictement 0.00000 mm** (rotations $\mathrm{SO}(3)$ + IK loi des cosinus) | Dépend des offsets | Risque d'étirement ou blocage | Déformation volumique libre |
| **Glissement des pieds au sol** | **Verrouillage analytique fermé** (zéro itération) | Patinage systématique si jambes $\ne$ | Coût itératif instable | N/A |
| **Compatibilité Temps Réel** | **CPU pur vectorisé NumPy** | CPU rapide | Itératif variable | Lourd |

---

## 2. Formulation Exacte des Métriques (`benchmark/quality_evaluator.py`)

Toutes les métriques sont calculées sur la cinématique directe hiérarchique réelle (`forward_kinematics_from_local`) incluant `bind_world_rotations`, les transformations parentes non-articulaires (`Armature` rotation + scale) et la translation racine, **sans aucun seuil ou plafond artificiel** :

1. **Fidélité Cinématique MPJPE sans biais morphologique (en mm) :**
   Mesure l'écart cumulatif moyen entre les positions FK finales du pipeline complet (RANSAC + $\mathbb{S}^3/\mathfrak{so}(3)$ + SQUAD + Foot-Lock) et la référence FK intégrée à partir des rotations géodésiques SVD pures sans lissage sur les mêmes segments cibles.
2. **Erreur Angulaire Géodésique sur $\mathrm{SO}(3)$ (en degrés) :**
   $$\Delta\theta(t, b) = 2\arccos\left(\left|\langle m_{\text{src}}(t, b),\, Q_w^{-1} m_{\text{tgt}}(t, b) Q_w \rangle\right|\right) \times \frac{180^\circ}{\pi}$$
3. **Rigidité Squelettique ($\Delta L_{\max}$ en mm) :**
   Écart maximal $|\|p_b(t) - p_{\text{parent}(b)}(t)\| - \|p_b^{\text{rest}} - p_{\text{parent}(b)}^{\text{rest}}\||$ sur l'ensemble des frames et des os.
4. **Glissement Plantaire au Sol (`Foot-Sliding` en $\text{mm/s}$) :**
   Vitesse horizontale résiduelle projetée dans le plan orthogonal à l'axe vertical `u_up` détecté automatiquement (`Y-up` ou `Z-up`) lorsque le pied se trouve sous le seuil de contact.
5. **Jerk Angulaire ($d^3 q / dt^3$) & Stress-Tests Adversariaux :**
   Mesure réelle de réduction du Jerk entre mode brut (`smoothing_factor=0.0`, sans prior temporel) et mode production (`smoothing_factor=0.35`), complétée par des tests de bruit spatial gaussien effectif de **15 mm** ($\sigma = 0.015\text{ m}$), rejet **RANSAC à 25 % d'outliers** et extrapolation sur **10 frames d'occlusion totale**.

---

## 3. Résultats Empiriques Validés (Pure CPU NumPy)

Commandes reproductibles :
```bash
target bench    # python benchmark/run_comparative_benchmark.py
target eval     # python cli.py eval
```

### A. Micro-benchmarks & Composants Algorithmiques
| Banc de Mesure | Condition du Test | Résultat Mesuré |
|---|---|---|
| **Vitesse SVD Kabsch-Umeyama** | 55 os tétraédriques × 200 frames (médiane 3 essais) | **10.579 ms / frame** (`192.35 µs / os`, **94.5 FPS**) |
| **Précision $\mathrm{SO}(3)$** | 1 000 rotations, échelles $[0.5, 2.0]$ et translations aléatoires | Moyenne **$4.14 \times 10^{-7\circ}$**, Max **$2.41 \times 10^{-6\circ}$**, P99 **$2.09 \times 10^{-6\circ}$** |
| **Résilience RANSAC** | 100 essais, 8 marqueurs dont 2 corrompus à 50 cm (25 % outliers) | **0.00°** (RANSAC, 75.0 % inliers) vs **97.62°** (Kabsch naïf) |
| **Réduction du Jerk Temporel** | Signal bruité 150 frames, lissage SQUAD $C^2$ (`factor=0.35`) | **`0.211` $\to$ `0.1492`** (**-29.3 %**) |
| **Verrouillage Pieds (Foot-Lock IK)** | Marche 60 frames avec patinage hanche/jambe non compensé | **108.14 $\to$ 0.27 mm/s** (**-99.8 %**, 60 f gauche / 11 f droite) |

### B. Évaluation Bout-en-Bout sur Assets Réels & Modèles 3D
| Scénario | Couverture | MPJPE / $\mathrm{SO}(3)$ | Rigidité $\Delta L_{\max}$ | Foot-Slide / Temps | Score Global |
|---|---|---|---|---|---|
| **`a_out_precise.bvh` $\to$ `clara.glb`** | 102 frames, 38 os | `0.23 mm` / `0.30°` | `0.00000 mm` | `0.00 mm/s` / Jerk `-13.3 %` | **80.5 / 100 (Grade A)** |
| **`.glb` surfacique (`surface_mesh_hybrid`) $\to$ `clara.glb`** | 45 frames, 65 os | `0.14°` | `0.00000 mm` | `106.89 -> 10.89 mm/s` / `6.24 s` (`7.2 FPS` E/S GLB inclus) | **65.0 / 100*** |

*\*Sur le clip synthétique lisse sans bruit initial du banc GLB-à-GLB, le critère de réduction de Jerk brute vs lissée n'a pas de bruit haute fréquence à atténuer ; la fidélité angulaire $\mathrm{SO}(3)$ est de `0.14°` et la rigidité de `0.00000 mm`.*
