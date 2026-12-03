# Guide d'utilisation de `mark-target`

Ce document explique comment installer, intégrer en Python et utiliser en ligne de commande le moteur de retargeting cinématique 3D par marqueurs `mark-target`.

---

## 1. Installation & Dépendances

Le cœur mathématique de `mark-target` repose sur du Python et NumPy purs (aucune dépendance GPU/PyTorch) :

```bash
# Dépendance obligatoire (algèbre SO(3), SVD Kabsch-Umeyama, SQUAD, Foot-Lock IK)
pip install numpy

# Dépendance pour l'import/export glTF 2.0 (.glb / .gltf) et VRM (.vrm)
pip install pygltflib

# Installation en mode éditable (active la commande CLI `target` et `import mark_target`)
pip install -e .
```

---

## 2. Intégration en Python (API Haut Niveau & Bas Niveau)

### A. API Unifiée de Production (`Retargeter`)

Pour transférer une animation `.glb`, `.gltf`, `.vrm`, `.bvh` ou `.pk` vers n'importe quel avatar `.glb`, `.gltf`, `.vrm` ou `.bvh` :

```python
from mark_target import Retargeter, RetargetConfig

config = RetargetConfig(
    auto_map=True,              # Détection sémantique + topologique aveugle aux noms
    use_surface_markers=True,   # Extraction FPS + poids LBS si la source est un .glb/.vrm skinné
    use_virtual_cages=True,     # Complément automatique par cages tétraédriques rang 3
    use_ransac=True,            # Rejet déterministe d'outliers
    use_temporal_prior=True,    # Continuité hémisphère S3 + prédiction so(3)
    smoothing_factor=0.35,      # Lissage spline sphérique SQUAD C2
    use_foot_lock=True,         # Verrouillage analytique 2-os des pieds en phase d'appui
    use_joint_limits=False,     # Limites biomécaniques Swing-Twist (optionnel)
)

engine = Retargeter(config=config)
report = engine.retarget(
    source_path="source_motion.glb",
    target_path="target_avatar.glb",
    output_path="target_animated.glb",
)

print(f"{report.matched_bones_count} os appariés | {report.n_frames} frames | {report.solve_fps:.1f} FPS")
```

### B. Solveur Bas Niveau (`MarkerRetargetSolver` & `world_deltas_to_local_bind_pose`)

```python
import numpy as np
from retargeting import MarkerRetargetSolver, world_deltas_to_local_bind_pose
from core import quat_identity

parents = {"Hips": None, "LeftArm": "Hips", "LeftForeArm": "LeftArm"}
rest_rotations = {b: quat_identity() for b in parents}

solver = MarkerRetargetSolver(
    rest_rotations=rest_rotations,
    parents=parents,
    min_points_kabsch=3,
    min_rank_ratio=1e-3,
    max_rms_ratio=0.25,
)

positions_rest = {
    "LeftArm": np.array([[0.2, 1.4, 0.0], [0.4, 1.4, 0.0], [0.3, 1.5, 0.05], [0.3, 1.3, -0.05]]),
    "LeftForeArm": np.array([[0.5, 1.4, 0.0], [0.7, 1.4, 0.0], [0.6, 1.45, 0.04], [0.6, 1.35, -0.04]]),
}
positions_t = {
    k: v + np.array([0.0, 0.1, -0.05]) for k, v in positions_rest.items()
}

delta_world_t, diagnostics = solver.solve_frame_multi_kabsch(
    positions_t=positions_t,
    positions_rest=positions_rest,
)
Q_local_t, Q_world_t = world_deltas_to_local_bind_pose(delta_world_t, parents, bind_world_rotations=rest_rotations)
```

---

## 3. Utilisation en Ligne de Commande (CLI `target`)

### Retargeting direct (1 seule ligne, détection automatique des formats)
```bash
target a_out_precise.bvh clara.glb
target motion.glb another_rig.glb -o result.glb --joint-limits
```

### Traitement par lot d'un dossier d'animations
```bash
target batch animations_dir/ clara.glb -o exported_batch/ --summary-json summary.json
```

### Évaluation qualité, benchmarks CPU, visualiseur WebGL et tests
```bash
target eval                     # Génère RETARGET_QUALITY_REPORT.md (/100 pts)
target bench                    # Mesure débit CPU SVD, SO(3), RANSAC, SQUAD, Foot-Lock et E2E
target view --serve             # Visualiseur WebGL 3D avec serveur local anti-CORS
target test                     # Exécute pytest tests/ -v
```

*(Note : `python -m mark_target ...` et `python cli.py ...` acceptent exactement les mêmes sous-commandes.)*

---

## 4. Paramètres & Architecture de Découplage

| Paramètre (`RetargetConfig`) | Valeur par défaut | Rôle et impact mathématique |
|---|---|---|
| `use_surface_markers` | `True` | Échantillonne automatiquement par **Farthest Point Sampling (FPS)** des nuages multi-points pondérés **LBS** sur les sous-maillages `.glb`/`.vrm`. |
| `use_virtual_cages` | `True` | Complète tout os dépourvu de peau rigide suffisante par un tétraèdre direct de rang 3 plein (inclut Wahba multi-enfants aux bifurcations). |
| `use_ransac` | `True` | Consensus RANSAC avec contrôle rapide Kabsch intégral : rejette les marqueurs corrompus sans perte de vitesse sur frames propres. |
| `use_temporal_prior` | `True` | Alignement antipodal sur $\mathbb{S}^3$ et prédiction inertielle sur $\mathfrak{so}(3)$ en cas d'occlusion totale d'un os. |
| `smoothing_factor` | `0.35` | Intensité du lissage spline sphérique **SQUAD $C^2$** (+ Savitzky-Golay adaptatif sur la translation racine). |
| `use_foot_lock` | `True` | Solveur analytique **2-os loi des cosinus** verrouillant les appuis plantaires au sol selon l'axe vertical `u_up`. |
| `use_joint_limits` | `False` | Clamp biomécanique **Swing-Twist** sur cône elliptique asymétrique dans le repère anatomique local. |

### Architecture des sous-packages

1. [core/](file:///D:/dev/mark_target/core/) : Algèbre quaternionique $[w, x, y, z]$ (Rodrigues, Swing-Twist, exponentielle/logarithme $\mathfrak{so}(3)$) et SVD Kabsch / Kabsch-Umeyama.
2. [markers/](file:///D:/dev/mark_target/markers/) : FPS surfacique, stabilité LBS, cages virtuelles tétraédriques, filtre RANSAC / Green-Lagrange et `MarkerObserver`.
3. [mappings/](file:///D:/dev/mark_target/mappings/) : Identificateur sémantique + topologique 3D aveugle à la nomenclature (`Y-up`/`Z-up`, `A-Pose`/`T-Pose`, `scale`), profils JSON et `BufferRigMapper`.
4. [retargeting/](file:///D:/dev/mark_target/retargeting/) : Pipeline unifié `Retargeter`, cinématique `world_deltas_to_local_bind_pose`, SQUAD $C^2$, mémoire temporelle, contraintes Swing-Twist et Foot-Lock 2-os.
5. [adapters/](file:///D:/dev/mark_target/adapters/) : Chargeurs/exportateurs unifiés `.bvh`, `.glb`/`.gltf` 2.0 (échelles/rotations `Armature`, `LINEAR`/`STEP`/`CUBICSPLINE`), `.vrm` et `.pk`.
