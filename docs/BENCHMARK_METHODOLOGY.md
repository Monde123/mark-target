# 📐 Protocole Méthodologique d'Analyse de Performance (Benchmark v2.0)

Ce guide définit le protocole scientifique et industriel utilisé par **`mark-target` (v2.0.0)** pour mesurer ses performances sans biais ni plafonnement artificiel dans [benchmark/quality_evaluator.py](file:///D:/dev/mark_target/benchmark/quality_evaluator.py) et [benchmark/run_comparative_benchmark.py](file:///D:/dev/mark_target/benchmark/run_comparative_benchmark.py).

---

## 1. Les 5 Piliers Métriques Objectifs

### Pilier 1 : Précision Géométrique ($\mathrm{SO}(3)$ & MPJPE sans biais morphologique)
* **MPJAE (Erreur Angulaire Géodésique sur $\mathrm{SO}(3)$) :**
  $$\theta_{\text{err}}(b, t) = 2 \arccos\left(\left|\langle m_{\text{src}}(b,t),\, Q_w^{-1} m_{\text{tgt}}(b,t) Q_w \rangle\right|\right) \times \frac{180^\circ}{\pi}$$
  avec $m(b,t) = Q_{\text{world}}(b,t) \otimes Q_{\text{world}}(b,0)^{-1}$ comparant le mouvement pur indépendant de l'alignement constant $R_{\text{offset}}$.
* **MPJPE cinématique normalisé aux segments cibles :** écart euclidien cumulatif (en mm) entre la FK réelle complète du pipeline (`RANSAC` + $\mathbb{S}^3/\mathfrak{so}(3)$ + `SQUAD` + `Foot-Lock`) et l'intégration FK idéale des rotations géodésiques SVD pures sans lissage sur les mêmes longueurs cibles.

### Pilier 2 : Vitesse & Empreinte CPU
* **Noyau SVD Pur :** médiane sur plusieurs essais sur 55 os $\times$ 200 frames (**`10.58 ms/frame`**, **`192.35 µs/os`**, **`94.5 FPS`** sur CPU pur NumPy).
* **Débit Bout-en-Bout Modèle 3D `.glb` $\to$ `clara.glb` :** inclut parsing binaire glTF, segmentation sous-maillages, FPS surfacique, LBS, SVD, SQUAD, Foot-Lock 2-Bone IK et sauvegarde GLB (**`6.24 s`** pour 45 frames / 65 os, soit **`7.2 FPS`** E/S disque comprise).

### Pilier 3 : Stabilité Temporelle (Réduction du Jerk $d^3 q / dt^3$)
* Comparaison réelle entre résolution brute (`smoothing_factor=0.0`, sans prior temporel) et résolution production (`smoothing_factor=0.35`, SQUAD $C^2$). Mesurée à **-29.3 %** sur trajectoire synthétique bruitée et **-13.3 %** sur actif réel `a_out_precise.bvh`.

### Pilier 4 : Rigidité Squelettique & Foot-Sliding (Axe `u_up` Dynamique)
* **Rigidité osseuse $\Delta L_{\max}$ :** **`0.00000 mm`** vérifiés sur l'intégralité des os et frames FK.
* **Foot-Sliding (en $\text{mm/s}$) :** vitesse horizontale calculée dans le plan orthogonal à `u_up` détecté automatiquement (`Y-up` ou `Z-up`). L'IK analytique 2-os réduit ce glissement de **`108.14 -> 0.27 mm/s` (-99.8 %)** sur banc synthétique et **`106.89 -> 10.89 mm/s`** sur marche GLB $\to$ `clara.glb`.

### Pilier 5 : Résilience Adversariale (Tests Réels)
* **Bruit spatial gaussien effectif de 15 mm** ($\sigma = 0.015\text{ m}$ sur cage 25 cm, moyenne de 10 tirages).
* **RANSAC 25 % outliers :** **`0.00°`** d'erreur moyenne vs **`97.62°`** en Kabsch naïf (75.0 % d'inliers retenus).
* **Occlusion 10 frames :** extrapolation $\mathfrak{so}(3)$ sans saut ni `NaN`.

---

## 2. Synthèse Mesurée v2.0.0 (`Pure CPU NumPy`)

| Métrique | Valeur Mesurée (`mark-target v2.0.0`) | Note Méthodologique |
|---|---|---|
| **Scorecard Global (`a_out_precise.bvh` $\to$ `clara.glb`)** | **80.5 / 100 (Mention A)** | Zéro cap artificiel (`MPJPE: 0.23 mm`, `SO(3): 0.30°`) |
| **Fidélité $\mathrm{SO}(3)$ (`.glb` surfacique $\to$ `clara.glb`)** | **0.14°** | 65 os appariés, `source_kind: surface_mesh_hybrid` |
| **Conservation des longueurs d'os** | **0.00000 mm** | Invariant strict $\mathrm{SO}(3)$ + Loi des cosinus |
| **Noyau SVD Pur (55 os)** | **94.5 FPS (`10.58 ms/f`)** | CPU pur sans GPU |
| **Foot-Lock IK (banc marche 60 f)** | **-99.8 % (`0.27 mm/s`)** | Forme fermée analytique 0 itération |
