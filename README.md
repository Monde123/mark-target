# mark-target (v2.1.0) : Moteur Universel de Retargeting Cinématique 3D par Marqueurs

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-79%20tests-brightgreen.svg)]()
[![Platform](https://img.shields.io/badge/platform-CPU%20pure%20(NumPy%20%2B%20SVD)-orange.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()

Moteur géométrique et algébrique de retargeting d'animation **3D-vers-3D** 100 % CPU, déterministe et **indépendant du rig source, de sa pose de repos, de ses axes de coordonnées (`Y-up`/`Z-up`) et de sa structure de rotations locales (bone rolls)**.

---

## 🎯 Principe Mathématique & Avantage Compétitif

Au lieu de copier fragiles des angles d'Euler ou quaternions locaux entre squelettes incompatibles, **`mark-target`** attache à chaque segment osseux un **nuage de marqueurs 3D rigides de rang 3 plein** :
- **Sur maillages skinnés (`.glb`, `.gltf`, `.vrm`) :** extraction automatique de marqueurs surfaciques par **Farthest Point Sampling (FPS)** pondérés par pureté de skinning **LBS** (`markers/surface_sampling.py` & `markers/tracker.py`).
- **Sur squelettes nus (`.bvh`, `.pk`) ou os fins :** génération de **cages tétraédriques virtuelles 4-points** (incl. estimation multi-enfants de **Wahba SVD** aux bifurcations).
- **Résolution fermée sur $\mathrm{SO}(3)$ :** décomposition **Kabsch / Kabsch-Umeyama SVD** verrouillant les **3 DoF** (incluant la torsion axiale *roll/twist* impossible à résoudre avec un simple vecteur d'aiming), protégée par :
  - **RANSAC déterministe avec contrôle rapide de consensus intégral** (0.0° d'erreur avec 25 % d'outliers),
  - **Tenseur de déformation intrinsèque de Green-Lagrange** dans le sous-espace tangent de rang $r$,
  - **Alignement exact de repère global & de pose de repos 3D ($A\text{-Pose} \leftrightarrow T\text{-Pose}$)** via trièdre anatomique orthonormé $(e_{\text{bone}}, e_{\text{flex}}, e_{\text{norm}})$,
  - **Mémoire d'état $\mathbb{S}^3 / \mathfrak{so}(3)$** + lissage spline sphérique **SQUAD $C^2$**,
  - **Verrouillage analytique des pieds au sol (Foot-Plant 2-Bone IK loi des cosinus)** et **limites biomécaniques Swing-Twist** optionnelles.

---

## ⚡ Démarrage Rapide : CLI `target` & API Python

```bash
# Installation en mode éditable (active `target`, `mark-target` et `import mark_target`)
pip install -e .
```

### 1. API Python unifiée (`Retargeter`)
```python
from mark_target import Retargeter, RetargetConfig

engine = Retargeter(RetargetConfig(
    smoothing_factor=0.35,
    use_surface_markers=True,
    use_foot_lock=True,
    use_joint_limits=False,
))
report = engine.retarget("source_motion.glb", "target_avatar.glb", "result.glb")
print(report.to_dict())
```

### 2. Commandes CLI en 1 Ligne (`target` ou `python -m mark_target`)
```bash
# Transfert universel (.bvh/.glb/.gltf/.vrm/.pk -> .glb/.gltf/.vrm/.bvh)
target a_out_precise.bvh clara.glb
target dance.glb avatar_zup.glb -o synced.glb --joint-limits

# Traitement par lot d'un dossier complet vers un modèle cible
target batch animations_dir/ clara.glb -o out_batch/ --summary-json batch_report.json

# Évaluation qualité (/100 pts), Benchmark CPU, Visualiseur 3D WebGL, Tests
target eval
target bench
target view --serve
target test
python examples/quickstart.py
```

---

## 📊 Performances & Qualité Mesurées (100 % Calculées sans Plafonnement)

Mesures obtenues sur processeur CPU pur (`NumPy SVD`, scripts [benchmark/run_comparative_benchmark.py](file:///D:/dev/mark_target/src/mark_target/benchmark/run_comparative_benchmark.py) et [benchmark/quality_evaluator.py](file:///D:/dev/mark_target/src/mark_target/benchmark/quality_evaluator.py)) :

| Banc de Mesure | Métrique Mesurée | Résultat Réel |
|---|---|---|
| **Noyau SVD Pur (55 os × 200 frames)** | Latence & Débit | **10.58 ms/frame** (`192.35 µs/os`, **94.5 FPS**) |
| **Précision $\mathrm{SO}(3)$ (1 000 tirages)** | Erreur géodésique moyenne | **$4.14 \times 10^{-7\circ}$** (`max: 2.41e-6°`) |
| **Robustesse RANSAC (25 % outliers)** | Erreur moyenne résiduelle | **0.00°** (vs **97.62°** Kabsch naïf) |
| **Foot-Plant 2-Bone IK (marche)** | Réduction du glissement | **108.14 $\to$ 0.27 mm/s** (**-99.8 %**) |
| **Assets Réels (`a_out_precise.bvh` $\to$ `clara.glb`)** | Scorecard /100 (`102 frames`, `38 os`) | **80.5 / 100 — Mention A** (`MPJPE FK: 0.23 mm`, `SO(3): 0.30°`, `ΔL: 0.00000 mm`) |
| **Modèle 3D Maillé $\to$ `clara.glb` (`.glb` $\to$ `.glb`)** | `surface_mesh_hybrid` (`65 os`) | **`SO(3): 0.14°`**, **`ΔL: 0.00000 mm`**, Foot-Slide **106.89 $\to$ 10.89 mm/s**, **`7.2 FPS`** (E/S GLB incluse) |

---

## 📁 Architecture Modulaire (`src/` layout)

```text
mark_target/
├── src/
│   └── mark_target/
│       ├── core/                       # Algèbre géométrique fermée SO(3) / S³ / Kabsch-Umeyama SVD
│       │   ├── geometry.py             # Rodrigues, Swing-Twist, trièdres orthonormés, exp/log maps
│       │   └── kabsch.py               # SVD Kabsch & Kabsch-Umeyama pondérée / coplanaire
│       ├── markers/                    # Marqueurs 3D de surface, cages rigides & filtrage robuste
│       │   ├── surface_sampling.py     # Farthest Point Sampling (FPS) & sous-maillages rigides
│       │   ├── tracker.py              # Extraction géométrique & poids de stabilité LBS
│       │   ├── virtual_cage.py         # Cages tétraédriques 4-points + rotation Wahba aux bifurcations
│       │   ├── ransac_filter.py        # Consensus RANSAC avec fast-path intégral + Green-Lagrange
│       │   └── observer.py             # Analyseur cinématique & export JSON observateur WebGL 3D
│       ├── mappings/                   # Correspondance sémantique + topologique aveugle aux noms
│       │   ├── standard_humanoid.py    # Nomenclature & hiérarchie pivot 55 os humanoïdes
│       │   ├── buffer_armature.py      # Ossature Tampon Canonique en T-Pose métrique
│       │   ├── auto_mapper.py          # Auto-Identifier + BufferRigMapper (SMPL-X, Mixamo, Rigify, VRM)
│       │   ├── topological_mapper.py   # Analyseur graphe + axes rig (Y-up/Z-up, T-pose large)
│       │   ├── part_mapper.py          # Mapping déclaratif JSON par groupes anatomiques
│       │   └── registry.py             # Registre multi-formats extensible + profils JSON
│       ├── retargeting/                # Solveurs cinématiques, temporels, contraintes & Foot-Lock
│       │   ├── pipeline.py             # Moteur unifié Retargeter / RetargetConfig / RetargetReport
│       │   ├── kinematics.py           # world_deltas_to_local_bind_pose & FK (échelles/parents Armature)
│       │   ├── foot_lock.py            # Verrouillage analytique 2-os loi des cosinus
│       │   ├── constraints.py          # Limites biomécaniques sur cône elliptique Swing-Twist
│       │   ├── smoothing.py            # Splines sphériques SQUAD C² & Savitzky-Golay
│       │   ├── temporal_state.py       # Mémoire récursive S³ / so(3) anti-pop & anti-flip
│       │   ├── solver.py               # Solveur bas niveau MarkerRetargetSolver
│       │   └── joint_markers.py        # Repli mono-marqueur 2 DoF si cages désactivées
│       ├── adapters/                   # Entrées/sorties universelles multi-formats (Source & Cible)
│       │   ├── gltf_utils.py           # Noyau glTF 2.0/GLB/VRM binaire (multi-skins, sparse, matrix)
│       │   ├── gltf_mixamo_adapter.py  # Adaptateur bidirectionnel .glb / .gltf
│       │   ├── vrm_adapter.py          # Adaptateur bidirectionnel VRoid .vrm 0.x & 1.0
│       │   ├── bvh_adapter.py          # Adaptateur bidirectionnel MoCap .bvh (+ bvh_parse.py)
│       │   └── hybrik_pk_adapter.py    # Chargeur sécurisé HybrIK/SMPL-X/WiLoR .pk
│       ├── benchmark/                  # Évaluation scientifique & générateur procédural Mixamo
│       │   ├── quality_evaluator.py    # RetargetQualityEvaluator & Scorecard /100
│       │   ├── run_comparative_benchmark.py
│       │   └── procedural_character_generator.py
│       ├── visualizer/marker_viewer.html
│       ├── cli.py / __init__.py / __main__.py
├── tools/
│   ├── run_dataset_evaluation.py       # Matrice réelle 15 transferts (GLB, VRM, BVH, PK -> VRM, GLB, BVH)
│   ├── render_comparison.py            # Rendu planches PNG comparatives Blender 5.1 (Face & 3/4)
│   ├── run_marker_retarget.py
│   └── procedural_character_generator.py
├── examples/
│   ├── quickstart.py
│   ├── minimal_usage.py
│   ├── run_bvh_example.py
│   └── sample_walk.bvh
├── datasets/
│   └── manifest.json                   # Inventaire structuré du jeu d'évaluation (cibles & sources)
├── docs/                               # Documentation technique, roadmap & rapports d'audit
├── tests/                              # Suite complète de 79 tests unitaires et modèle-à-modèle 3D
├── archive/verify_phase_a/             # Oracles historiques d'indépendance & non-régression Phase A
├── .github/workflows/ci.yml
├── pyproject.toml / setup.py / requirements.txt
└── README.md
```

---

## 🧪 Suite de Validation (Tests Mathématiques & Modèle-à-Modèle 3D)

```bash
target test
# ou : pytest tests/ -v
```

La suite inclut notamment dans [tests/test_3d_model_motion_retargeting.py](file:///D:/dev/mark_target/tests/test_3d_model_motion_retargeting.py) et [tests/test_foot_lock_and_constraints.py](file:///D:/dev/mark_target/tests/test_foot_lock_and_constraints.py) :
- Transfert réel `.glb` skinné animé (marqueurs surfaciques FPS+LBS) $\to$ `clara.glb` (avec `Armature +90°X` et facteur d'échelle `0.01`), rechargement du `.glb` exporté et validation FK complète.
- Preuve d'indépendance extrême : source Y-up T-Pose $\to$ cible **100 % anonyme (`Joint_00..Joint_21`)** en coordonnées **Z-up**, échelle $\times 2.0$, pose de repos **A-Pose (`-45°`)** et axes de roulis locaux arbitraires.
- Marche 3D `.glb` ($1.76\text{ m} \to 2.30\text{ m}$) prouvant l'élimination du patinage par **Foot-Lock IK** avec préservation exacte des longueurs d'os.

> Les gros actifs binaires (`.glb`, `.vrm`, `.bvh`, `.pk`) sont exclus du suivi Git via `.gitignore` ; les tests s'appuyant sur `clara.glb` ou `a_out_precise.bvh` utilisent `skipTest` s'ils sont absents.
