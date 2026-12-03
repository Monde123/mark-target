# 🦴 Ossature Tampon Canonique & Moteur d'Auto-Mapping

> **Modules :** `mappings/buffer_armature.py`, `mappings/auto_mapper.py`  
> **Intégration :** `mappings/__init__.py`, `run_marker_retarget.py`  
> **Statut :** Livré & Validé par tests unitaires (`tests/test_auto_mapper.py`)

---

## 1. Pourquoi une Ossature Tampon Canonique ?

Lorsque l'on transfère une animation entre deux personnages 3D arbitraires (ex: une capture MoCap BVH vers un avatar Blender Rigify ou VRoid VRM), la mise en correspondance directe présente deux écueils majeurs :
1. **L'explosion combinatoire :** Établir des passerelles directes $A \to B$ exige $N \times M$ dictionnaires de correspondance manuelle.
2. **Les disparités de poses de repos (A-Pose vs T-Pose) :** Si la source a les bras à 45° vers le bas (A-Pose) et que la cible a les bras horizontaux à 90° (T-Pose), un retargeting naïf applique les rotations relatives sur un repère décalé, provoquant des bras tordus ou encastrés dans le corps.

### Le Principe du Pivot Canonique
L'**Ossature Tampon Canonique (`CanonicalBufferArmature`)** standardise un squelette universel de **55 os** dans une **T-Pose géométrique métrique absolue** :
- Bras rigoureusement horizontaux le long de l'axe $\pm X$.
- Colonne vertébrale et tête dressées le long de $+Y$.
- Regard orienté vers $+Z$.
- Jambes rigoureusement verticales le long de $-Y$.

```mermaid
flowchart LR
    Source["Rig Source (A-Pose / Mixamo / BVH)"] --> AutoMapIn["Auto-Mapper Sémantique + Pré-rotation ΔR_src"]
    AutoMapIn --> Buffer["Ossature Tampon Canonique (T-Pose Absolue)"]
    Buffer --> AutoMapOut["Auto-Mapper Cible + Pré-rotation ΔR_tgt"]
    AutoMapOut --> Target["Rig Cible (Blender Rigify / VRM / GLB)"]
```

---

## 2. L'Auto-Identifier Sémantique & Topologique

L'un des défis les plus redoutables du retargeting réside dans l'hétérogénéité des conventions de nommage :

| Os Standard Pivot | Convention Mixamo | Convention Rigify | Convention VRoid / VRM | Convention BVH CMU |
| :--- | :--- | :--- | :--- | :--- |
| **`Hips`** | `mixamorig:Hips` | `DEF-spine` / `root` | `J_Bip_C_Hips` | `Hips` |
| **`LeftArm`** | `mixamorig:LeftArm` | `DEF-upper_arm.L` | `J_Bip_L_UpperArm` | `LeftArm` |
| **`LeftForeArm`** | `mixamorig:LeftForeArm` | `DEF-forearm.L` | `J_Bip_L_LowerArm` | `LeftLowArm` |
| **`LeftShoulder`** | `mixamorig:LeftShoulder` | `DEF-shoulder.L` | `J_Bip_L_Shoulder` | `LeftCollar` |
| **`LeftUpLeg`** | `mixamorig:LeftUpLeg` | `DEF-thigh.L` | `J_Bip_L_UpperLeg` | `LeftUpLeg` |
| **`LeftLeg`** | `mixamorig:LeftLeg` | `DEF-shin.L` | `J_Bip_L_LowerLeg` | `LeftLowLeg` |

La classe `AutoBoneIdentifier` analyse n'importe quel ensemble de noms d'os :
1. **Nettoyage automatique des préfixes :** `mixamorig:`, `DEF-`, `J_Bip_`, `bip01_`, `b_`, etc.
2. **Détection du côté :** Analyse insensible à la casse des préfixes et suffixes (`Left`, `Right`, `_L`, `.R`, etc.).
3. **Appariement lexical par ordre de spécificité :** Analyse des motifs composés (`forearm` avant `arm`, `lowerleg` avant `leg`, `toebase` avant `toe`) pour éliminer toute collision de sous-chaînes.
4. **Filtrage des os auxiliaires :** Élimination automatique des os de physique, vêtements (`cloth`, `skirt`), cheveux (`hair`), os de torsion (`*twist*`) ou armes (`weapon`).

---

## 3. Alignement de Base Globale & Trièdres Anatomiques 3D ($R_{\text{offset}}$)

Pour convertir automatiquement une pose quelconque (ex. `A-Pose` $\leftrightarrow$ `T-Pose`, `Y-up` $\leftrightarrow$ `Z-up` ou *bone rolls* locaux hétérogènes), `BufferRigMapper` construit les trièdres orthonormés complets $(e_{\text{bone}}, e_{\text{orth}}, e_{\text{flex}})$ au repos côté source ($F_{\text{src}}$) et côté cible ($F_{\text{tgt}}$), ainsi que le changement de base mondial $Q_w$ issu de `TopologicalGeometricIdentifier.detect_rig_axes()` :

$$R_{\text{offset}} = \left(R_w F_{\text{src}}\right) F_{\text{tgt}}^T, \qquad \Delta Q_{\text{tgt}}(t) = \left(Q_w \, \Delta Q_{\text{src}}(t) \, Q_w^{-1}\right) \otimes Q_{\text{offset}}$$

En l'absence de nommage lisible (ex. rig anonyme `Joint_00..Joint_21`), le repli Tier-2 (`TopologicalGeometricIdentifier`) identifie automatiquement les os par la topologie du graphe et la symétrie sagittale.

---

## 4. Mode d'Emploi en Ligne de Commande

En ligne de commande via l'API unifiée `target` (ou `run_marker_retarget.py`) :

```bash
target animation.bvh rig_personnage.glb -o resultat_retarget.glb
```
Le système détecte les os (sémantique ou topologique), aligne les repères et trièdres 3D, stabilise les rotations par l'état temporel $t-1 \to t$, applique SQUAD $C^2$ + Foot-Lock 2-Bone IK et produit le fichier final animé.
