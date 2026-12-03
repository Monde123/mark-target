# 📐 ANALYSE ARCHITECTURALE & FORENSIC DU CODE (v2.0.0)

> **Avertissement de méthode :** Ce document reflète l'état vérifié du code source actuel de **`mark-target` v2.0.0** ([retargeting/pipeline.py](file:///D:/dev/mark_target/retargeting/pipeline.py), [adapters/gltf_utils.py](file:///D:/dev/mark_target/adapters/gltf_utils.py), [mappings/topological_mapper.py](file:///D:/dev/mark_target/mappings/topological_mapper.py), [mappings/auto_mapper.py](file:///D:/dev/mark_target/mappings/auto_mapper.py), [retargeting/kinematics.py](file:///D:/dev/mark_target/retargeting/kinematics.py)).

---

## 1. Extraction de la Pose de Repos & des Marqueurs selon le Format Source

### A. Format MoCap BVH (`.bvh` — [adapters/bvh_parse.py](file:///D:/dev/mark_target/adapters/bvh_parse.py))
- La pose de repos n'est **pas** la frame 0 : `_zero_motion()` met tous les canaux Euler à `0.0` et `_forward()` cumule les vecteurs `OFFSET` le long de l'arbre.
- Pour les articulations à 1 seul point, `VirtualBoneCageGenerator` ([markers/virtual_cage.py](file:///D:/dev/mark_target/markers/virtual_cage.py)) génère une cage tétraédrique 4-points de rang 3 plein (et résout l'orientation initiale aux articulations à bifurcations multiples par le **problème de Wahba SVD** lorsque `joint_rotations` est absent).

### B. Format Vision 3D / HybrIK (`.pk` — [adapters/hybrik_pk_adapter.py](file:///D:/dev/mark_target/adapters/hybrik_pk_adapter.py))
- Extrait `pred_xyz_jts` (avec `CanonicalBufferArmature` en repli si seuls les quaternions sont fournis).

### C. Modèles 3D glTF / GLB / VRM (`.glb`, `.gltf`, `.vrm` — [adapters/gltf_utils.py](file:///D:/dev/mark_target/adapters/gltf_utils.py))
Contrairement aux anciennes versions qui bloquaient `.glb`/`.vrm` comme sources d'animation, `GLTFMixamoAdapter` et `VRMAdapter` implémentent désormais **`SourceAdapter` et `TargetAdapter`** :
1. **`compute_scene_world_transforms()`** : résout les matrices $4 \times 4$ complètes de toute la scène en intégrant rotation, translation **et échelle hiérarchique** des nœuds parents non articulaires (ex. `Armature` à $+90^\circ X$ et échelle `0.01` dans `clara.glb`).
2. **`load_gltf_animation_sequence()`** :
   - Échantillonne les canaux `STEP`, `LINEAR` et `CUBICSPLINE`.
   - Extrait le maillage skinné (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`) et sélectionne jusqu'à 6 sommets rigides par os via **Farthest Point Sampling (FPS)** + poids de pureté LBS (`markers/surface_sampling.py` & `markers/tracker.py`).
   - Évalue directement le **Linear Blend Skinning (LBS)** vectorisé sur ces sommets de surface et bascule automatiquement en **cage rigide virtuelle** pour les os dépourvus de sous-maillage suffisant (`source_kind="surface_mesh_hybrid"`).

---

## 2. Indépendance de Nomenclature & Alignement Exact de Repère / Pose 3D

L'identification fonctionne désormais sur **deux niveaux complémentaires** ([mappings/auto_mapper.py](file:///D:/dev/mark_target/mappings/auto_mapper.py) & [mappings/topological_mapper.py](file:///D:/dev/mark_target/mappings/topological_mapper.py)) :
1. **Tier 1 (Sémantique normalisée) :** regex spécialisées avec désambiguïsation exacte des phalanges (`Thumb` CMC/MCP/IP, non-pouces MCP/PIP/DIP sans collision `"middle"`).
2. **Tier 2 (Topologie & Géométrie 3D 100 % aveugle aux noms) :** si le Tier 1 couvre trop peu d'os (`< 4` ou `< 25 %`), `TopologicalGeometricIdentifier` identifie la racine, le thorax, la tête, les membres et les doigts (ordonnés du pouce à l'auriculaire par `u_fwd`) **uniquement via le graphe et la géométrie 3D**, sans écraser les os déjà validés.
3. **Alignement de Base Globale & de Trièdres 3D (`Y-up`/`Z-up`, `A-Pose`/`T-Pose`, *bone rolls*) :**
   - `detect_rig_axes()` calcule $(u_{\text{up}}, u_{\text{lat}}, u_{\text{fwd}})$ indépendamment de l'échelle, de l'axe vertical et d'une envergure en T-Pose supérieure à la hauteur.
   - `BufferRigMapper.world_basis_alignment` ($Q_w$) passe du repère mondial source au repère mondial cible.
   - `get_rest_pose_offset_quaternion()` construit les trièdres anatomiques orthonormés complets $F_{\text{src}}$ et $F_{\text{tgt}}$ :
     $$\Delta Q_{\text{tgt}}(t) = \left(Q_w \, \Delta Q_{\text{src}}(t) \, Q_w^{-1}\right) \otimes \left(R_w F_{\text{src}} F_{\text{tgt}}^T\right)$$
     absorbant exactement à la fois la différence de pose de repos ($A\text{-Pose} \leftrightarrow T\text{-Pose}$) et les orientations arbitraires d'os locaux (*bone rolls*).

---

## 3. Résolution Cinématique Bind-Pose sans Double-Rotation ([retargeting/kinematics.py](file:///D:/dev/mark_target/retargeting/kinematics.py))

`world_deltas_to_local_bind_pose()` remplace l'ancien assemblage naïf de deltas globaux qui couchait `Hips` de $90^\circ$ sous `Armature` et composait deux fois les rotations des enfants :
- Ordre topologique strict parent $\to$ enfant.
- Les enfants non mappés héritent de $\Delta Q_W(\text{parent})$ afin de conserver leur orientation relative au parent animé.
- L'orientation parente effective des racines intègre `non_joint_parent_rotations` (`Armature`), garantissant un bassin droit (`Y-up`) et une translation racine exactement projetée dans l'espace local glTF lors de l'export.
