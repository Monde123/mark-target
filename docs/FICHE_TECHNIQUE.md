# FICHE TECHNIQUE — `mark-target` (v2.0.0)
**Moteur Universel de Retargeting Cinématique 3D par Marqueurs de Surface & Cages Rigides**

---

## 1. IDENTIFICATION GÉNÉRALE

| Paramètre | Spécification |
| :--- | :--- |
| **Nom officiel** | `mark-target` (`import mark_target`, CLI `target`) |
| **Version actuelle** | `2.0.0` (Moteur unifié surfacique + IK analytique Foot-Lock + Topologie aveugle) |
| **Type de composant** | Moteur de transfert d'animation 3D-vers-3D indépendant du rig et de la structure de rotation |
| **Paradigme central** | **Marqueurs 3D + SVD Kabsch-Umeyama + Foot-Plant 2-Bone IK analytique** |
| **Langage / Runtime** | Python 3.9+ pur vectorisé `NumPy` (zéro dépendance PyTorch, CUDA ou compilation C++) |
| **Dépendances** | `numpy>=1.20.0`, `pygltflib>=1.15.0` |
| **Licence** | MIT |

---

## 2. SPÉCIFICATIONS FONCTIONNELLES & FORMATS

### 2.1 Formats supportés
* **Sources d'animation :**
  * `.glb` / `.gltf` 2.0 : extraction hybride de **marqueurs surfaciques FPS + poids LBS** (avec repli automatique en cages tétraédriques 4-points), support complet des animations `STEP`, `LINEAR`, `CUBICSPLINE` et des hiérarchies `Armature` (rotation + échelle).
  * `.vrm` : avatars VRoid humanoïdes.
  * `.bvh` : MoCap Biovision / CMU (extraction neutre par `_zero_motion`).
  * `.pk` : sorties cinématiques HybrIK / SMPL-X.
* **Cibles & Exports :** `.glb` / `.gltf` 2.0, `.vrm`, `.bvh`.

### 2.2 Indépendance de rig et d'orientation
* **Tier 1 (Sémantique normalisée) :** Mixamo, Humanoid VRM, Blender Rigify `DEF-`, UE5 Mannequin, CMU/Biovision, SMPL-X ; correction exacte de l'identification des phalanges (`Thumb` CMC/MCP/IP, `MCP`/`PIP`/`DIP`).
* **Tier 2 (Topologique & Géométrique 3D aveugle aux noms) :** Détection des axes canoniques $(u_{\text{up}}, u_{\text{lat}}, u_{\text{fwd}})$ invariante à l'échelle, à l'axe vertical (`Y-up` / `Z-up`) et aux T-Poses larges ; appariement d'os 100 % anonymes (`Joint_00..Joint_21`) par topologie de graphe et symétrie sagittale.
* **Alignement exact de repère et de pose 3D :** Transfert $\Delta Q_{\text{tgt}} = (Q_w \, \Delta Q_{\text{src}} \, Q_w^{-1}) \, R_{\text{offset}}$ où $R_{\text{offset}} = R_w F_{\text{src}} F_{\text{tgt}}^T$ aligne rigoureusement la pose de repos ($A\text{-Pose} \leftrightarrow T\text{-Pose}$) et le roulis intrinsèque des os.

---

## 3. ARCHITECTURE ALGORITHMIQUE

```
[Source .glb/.vrm/.bvh/.pk]
           │
           ▼
[Extraction Hybride] ──► FPS surfacique + poids LBS (.glb/.vrm) ou Cages Tétraédriques 3-DoF + Wahba
           │
           ▼
[Alignement Global & Pose] ──► BufferRigMapper (Q_world_align + trièdres F_src/F_tgt)
           │
           ▼
[Solveur Robuste SVD] ──► Kabsch-Umeyama + RANSAC (fast-path intégral) + Green-Lagrange
           │
           ▼
[Régularisation & Contraintes] ──► État S3/so(3) -> SQUAD C2 -> Swing-Twist -> Foot-Lock 2-Bone IK
           │
           ▼
[Cinématique Bind-Pose] ──► world_deltas_to_local_bind_pose (rotation + échelle parent Armature)
           │
           ▼
[Export glTF / VRM / BVH] + [MarkerObserver WebGL JSON]
```

---

## 4. MÉTRIQUES DE PERFORMANCE MESURÉES (CPU PURE)

*Mesures dynamiques exécutées sans aucun plafonnement artificiel ([benchmark/run_comparative_benchmark.py](file:///D:/dev/mark_target/benchmark/run_comparative_benchmark.py) & [RETARGET_QUALITY_REPORT.md](file:///D:/dev/mark_target/RETARGET_QUALITY_REPORT.md)).*

| Banc / Condition | Métrique | Valeur Mesurée |
| :--- | :--- | :--- |
| **Noyau SVD Kabsch-Umeyama (55 os)** | Latence & Débit CPU | **10.58 ms / frame** (`192.35 µs / os`, **94.5 FPS**) |
| **Précision $\mathrm{SO}(3)$ (1 000 tirages)** | Erreur géodésique moyenne | **$4.14 \times 10^{-7\circ}$** (`max : 2.41e-6°`) |
| **RANSAC (25 % outliers)** | Erreur moyenne résiduelle | **0.00°** (vs **97.62°** Kabsch naïf) |
| **Foot-Plant 2-Bone IK (marche)** | Glissement horizontal | **108.14 $\to$ 0.27 mm/s** (**-99.8 %**) |
| **`a_out_precise.bvh` $\to$ `clara.glb` (102 f, 38 os)** | Score Qualité (`target eval`) | **80.5 / 100 — Mention A** (`MPJPE FK: 0.23 mm`, `SO(3): 0.30°`, `ΔL: 0.00000 mm`) |
| **`.glb` surfacique $\to$ `clara.glb` (45 f, 65 os)** | Transfert modèle-à-modèle | **`SO(3): 0.14°`**, **`ΔL: 0.00000 mm`**, Foot-Slide **106.89 $\to$ 10.89 mm/s**, **`7.2 FPS`** (E/S GLB incluse) |

---

## 5. INTÉGRATION PYTHON & CLI

### CLI Universelle
```bash
target source.glb target.glb -o out.glb
target batch anims/ target.glb -o batch_out/
target eval
target bench
target test
```

### API Python (`mark_target` v2.0.0)
```python
from mark_target import Retargeter, RetargetConfig

config = RetargetConfig(
    use_surface_markers=True,
    use_foot_lock=True,
    use_joint_limits=False,
    smoothing_factor=0.35,
)
report = Retargeter(config).retarget(
    source_path="motion.glb",
    target_path="character.glb",
    output_path="result.glb",
)
print(report.to_dict())
```
