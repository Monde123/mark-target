# 📈 JOURNAL DE PROGRESSION & ÉTAT DU PROJET (`PROGRESS.md`)

> **Dernière mise à jour :** Décembre 2026  
> **Branche active :** `dev`  
> **Version :** `2.1.0` (`src/mark_target`, `pyproject.toml`, `setup.py`, `import mark_target`)  
> **Suite de tests collectée :** `79 tests` (unitaires, mathématiques, robustesse et transfert réel modèle-à-modèle 3D)  
> **Score Qualité Retargeting (`target eval`) :** 🏆 **80.5 / 100 — Mention A (Excellente Qualité)**
> **Validation Visuelle Multi-Formats (Blender 5.1) :** **15 / 15** transferts croisés validés (`GLB`, `VRM 0.x/1.0`, `BVH`, `PK` $\leftrightarrow$ `GLB`, `VRM`, `BVH`)

---

## 📌 1. Synthèse Exécutive : Transformation v2.0.0

Le projet **`mark-target`** a franchi le cap entre moteur prototype BVH/Kabsch et **solution commerciale 3D-vers-3D universelle**, dotée de preuves expérimentales sur modèles 3D réels et de garanties mathématiques rigoureuses sans aucun plafonnement artificiel des métriques.

### Ce qui a été architecturalement conçu, corrigé et validé (v2.0.0 $\to$ v2.1.0) :
1. **Pipeline Unifié `Retargeter` ([retargeting/pipeline.py](file:///D:/dev/mark_target/src/mark_target/retargeting/pipeline.py)) & Architecture `src/` :** API Python de production (`from mark_target import Retargeter, RetargetConfig`), séparation propre `src/mark_target/`, `tools/`, `examples/`, `datasets/`, `docs/`, `tests/`, `archive/verify_phase_a/`.
2. **Indépendance Bidirectionnelle Multi-Formats (`.glb` / `.gltf` / `.vrm` / `.bvh` / `.pk` $\leftrightarrow$ `.glb` / `.vrm` / `.bvh`) :**
   - Lecture/écriture binaire transparente `.vrm` (`VRMAdapter`), extraction hybride multi-maillages et multi-skins (`Seed-san.vrm`, `clara.glb`, `rain_animated.glb`), décomposition `node.matrix`, prise en charge `bufferView=None`/`sparse`, et FK détachée (`detached_world_positions`) pour rigs Blender Rigify `DEF-*`.
   - Export `.bvh` conforme (sans commentaires `#` avant `HIERARCHY` et rotations BVH exprimées depuis l'identité repos sans double multiplication `bone_rest`), démultiplexage SMPL-X (`left_collar` + `left_shoulder`, `left_hip`, `left_ankle` + `left_foot`), direction axiale de tête (`Head`) et chargement sécurisé `_SafeNumpyUnpickler` pour `.pk`.
   - Validation réelle sur 15 paires croisées (`tools/run_dataset_evaluation.py`) et inspection visuelle par images Blender 5.1 (`tools/render_comparison.py`).
3. **Correction Cinématique Critique (`world_deltas_to_local_bind_pose` dans [retargeting/kinematics.py](file:///D:/dev/mark_target/src/mark_target/retargeting/kinematics.py)) :**
   - Résolution rigoureuse $Q_{\text{world}}(b) = \Delta Q_W(b) \, Q_{\text{bind},W}(b)$, propagation des deltas aux enfants non mappés, élimination du bug historique de double-rotation des enfants et respect exact de la rotation parente `Armature`.
4. **Indépendance Totale de Rig, d'Axes et de Pose de Repos ([mappings/topological_mapper.py](file:///D:/dev/mark_target/src/mark_target/mappings/topological_mapper.py), [mappings/auto_mapper.py](file:///D:/dev/mark_target/src/mark_target/mappings/auto_mapper.py)) :**
   - Détection d'axes `detect_rig_axes()` invariante à l'échelle, à la verticale (`Y-up`/`Z-up`) et aux T-Poses dont l'envergure dépasse la hauteur.
   - Correction du mapping des phalanges (`LEFT_HAND_THUMB_MCP` et `LEFT_HAND_MIDDLE_FINGER_DIP` ne collisionnent plus avec `Head` ou `PIP`), garde sur le repli topologique Tier-2.
   - Transfert exact de repère global + pose 3D ($A\text{-Pose} \leftrightarrow T\text{-Pose}$ et *bone rolls* arbitraires) via $R_{\text{offset}} = (R_w F_{\text{src}}) F_{\text{tgt}}^T$.
5. **Foot-Plant 2-Bone IK Analytique & Contraintes Swing-Twist :**
   - Verrouillage des pieds au sol en forme fermée par la loi des cosinus ([retargeting/foot_lock.py](file:///D:/dev/mark_target/src/mark_target/retargeting/foot_lock.py)) réduisant le glissement de **-99.8 %** (`108.14 -> 0.27 mm/s`) sur banc de marche.
   - Limites biomécaniques optionnelles sur cône elliptique asymétrique Swing-Twist ([retargeting/constraints.py](file:///D:/dev/mark_target/src/mark_target/retargeting/constraints.py)).
6. **RANSAC Fast-Path Exact & Évaluation Scientifique sans Plafonds ([markers/ransac_filter.py](file:///D:/dev/mark_target/src/mark_target/markers/ransac_filter.py), [benchmark/quality_evaluator.py](file:///D:/dev/mark_target/src/mark_target/benchmark/quality_evaluator.py)) :**
   - Contrôle rapide de consensus intégral Kabsch (évitant jusqu'à $40\times$ d'itérations inutiles sur frames propres tout en conservant `0.00°` d'erreur sous 25 % d'outliers).
   - Suppression de tous les caps artificiels (`min(..., 22.0)`, `min(..., 150.0)`), stress-test de bruit gaussien effectif porté à **15 mm** (`0.015 m`) et ajout du banc **GLB surfacique $\to$ GLB** dans [benchmark/run_comparative_benchmark.py](file:///D:/dev/mark_target/src/mark_target/benchmark/run_comparative_benchmark.py).

---

## 📊 2. Matrice d'Intégrité des Composants (v2.0.0)

| Composant | Fichiers Clés | État | Validation |
|---|---|:---:|---|
| **Algèbre $\mathrm{SO}(3)$ / SVD** | `core/geometry.py`, `core/kabsch.py` | 🟢 | Rodrigues, Swing-Twist, trièdres orthonormés, Kabsch-Umeyama |
| **Marqueurs & Cages** | `markers/surface_sampling.py`, `tracker.py`, `virtual_cage.py` | 🟢 | FPS + LBS sur `.glb`/`.vrm`, cages 4-pts + Wahba aux bifurcations |
| **RANSAC & Green-Lagrange** | `markers/ransac_filter.py`, `observer.py` | 🟢 | Fast-path consensus, breakdown 25 %, déformation tangentielle |
| **Mappings & Axes 3D** | `mappings/auto_mapper.py`, `topological_mapper.py`, `part_mapper.py` | 🟢 | `Y-up`/`Z-up`, rigs 100 % anonymes, `F_src -> F_tgt` exact |
| **Moteur Unifié & IK** | `retargeting/pipeline.py`, `kinematics.py`, `foot_lock.py`, `constraints.py` | 🟢 | `Retargeter`, Bind-Pose parent `Armature`, 2-Bone IK, Swing-Twist |
| **Adaptateurs glTF / BVH** | `adapters/gltf_utils.py`, `gltf_mixamo_adapter.py`, `vrm_adapter.py`, `bvh_adapter.py` | 🟢 | Sources & Cibles bidirectionnelles + scale hiérarchique + splines |
| **Benchmarks & Éval** | `benchmark/quality_evaluator.py`, `run_comparative_benchmark.py` | 🟢 | Scorecard **80.5/100** sans caps + banc `.glb -> .glb` + SVD `94.5 FPS` |
| **CLI, Package & Viewer** | `cli.py`, `setup.py`, `pyproject.toml`, `visualizer/marker_viewer.html` | 🟢 | `pip install -e .`, `target batch`, `target view --serve`, marqueurs $\ge 3$ |

---

## 🚀 3. Feuille de Route Commerciale (Horizons Suivants)

Les chantiers fondamentaux du noyau (topologie aveugle, extraction surfacique GLB/VRM, Foot-Lock 2-Bone IK, Swing-Twist, serveur local anti-CORS WebGL, packaging Python v2.0 et tests 3D modèle-à-modèle) étant livrés et vérifiés :
1. **Extension Blender officielle (`mark-target-blender`) :** Panneau natif dans Blender exposant `Retargeter` sur armatures hétérogènes avec import/export keyframes 1-clic.
2. **Ponts FBX / OpenUSD :** Export natif pour Unreal Engine 5, Unity HDRP et pipelines Maya/Houdini.
3. **Accélération Optionnelle Rust / Cython sur E/S & LBS :** Option native pour monter l'E/S complète GLB+LBS multi-milliers de sommets au-delà de `100+ FPS` sur lots studio massifs.
