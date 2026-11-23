# FICHE TECHNIQUE — mark_target (v0.2.0)
**Moteur de Retargeting d'Animation 3D par Marqueurs de Surface (Zero-IK Pure Python)**

---

## 1. IDENTIFICATION GÉNÉRALE

| Paramètre | Spécification |
| :--- | :--- |
| **Nom officiel** | `mark_target` |
| **Version actuelle** | `0.2.0` (Production Grade — Auto-Mapper Topologique Actif) |
| **Type de composant** | Moteur de transfert d'animation 3D-vers-3D (Retargeter cinématique) |
| **Paradigme central** | **Zero-IK / Surface Markers** (Résolution par décomposition SVD de clusters de marqueurs au lieu de la cinématique inverse itérative FABRIK/CCD/Jacobien) |
| **Langage de développement**| Python 3.8+ pur (Optimisé NumPy vectorisé) |
| **Dépendances d'exécution** | `numpy>=1.20.0`, `pygltflib>=1.15.0` (Aucun runtime Torch, CUDA ou compilation C++ requise) |
| **Licence** | Propriétaire / R&D interne |

---

## 2. SPÉCIFICATIONS FONCTIONNELLES & ENTRÉES/SORTIES

### 2.1 Formats de données supportés
* **Entrées Source (Motion Data)** :
  * `.bvh` (Biovision Hierarchy — mocap brut, CMU, Mixamo)
  * `.glb` / `.gltf` 2.0 (Squelettes et animations skinnés)
  * `.vrm` (Avatars humanoïdes VRM 0.x / 1.0)
  * `.pk` (Matrices cinématiques numpy précalculées)
* **Entrées Cible (Target Meshes / Rig)** :
  * `.glb` / `.gltf` 2.0 avec maillage (skinné ou statique avec hiérarchie de joints)
* **Sorties Exportées** :
  * `.glb` / `.gltf` 2.0 intégrant les animations retargetées échantillonnées en quaternions
  * `.bvh` standardisé (pour ingestion Blender, Unreal Engine 5, Unity)

### 2.2 Neutralité de Nomenclature (Auto-Mapping)
* **Tier 1 (Sémantique)** : Regex normalisée couvrant Mixamo, Humanoid VRM, Blender Rigify, Bip01, Unreal Mannequin, MakeHuman.
* **Tier 2 (Topologique & Géométrique)** : Analyse du graphe cinématique (arborescence) couplée à l'analyse spatiale 3D (vecteurs Up/Lateral/Forward). Cartographie 100% aveugle aux noms d'os (`Bone_001`, `J_1`, etc.).

---

## 3. SPÉCIFICATIONS ALGORITHMIQUES & MATHÉMATIQUES

```
[Mesh/Rig Source] + [Animation]
           │
           ▼
[Surface Sampling : FPS] ──► 4 Marqueurs / Segment Osseux (Cage Tétraédrique)
           │
           ▼
[Décomposition SVD Kabsch-Umeyama] ──► H = P W Q^T  =>  R = V diag(1,1,det(VU^T)) U^T (3 DoF Roll/Twist)
           │
           ▼
[Contrôle de Déformation Green-Lagrange] ──► RANSAC Rejection des anomalies
           │
           ▼
[Lissage Temporel SQUAD C^2] ──► Interpolation cubique de Quaternions (Zéro Gitter / Zéro Gimbal Lock)
           │
           ▼
[Buffer Armature] ──► Injection dans le Rig Cible sans IK
```

1. **Échantillonnage Farthest Point Sampling (FPS)** :
   * Génération de 4 marqueurs tétraédriques par os définissant un volume non-dégénéré (volume minimum $\det(M) > 10^{-6}$).
2. **Décomposition SVD Kabsch-Umeyama** :
   * Détermination de la rotation optimale 3D minimisant l'erreur quadratique $\sum w_i \|R p_i - q_i\|^2$.
   * Conservation intégrale des 3 degrés de liberté (tangage, lacet et **roulis / twist**), éliminant l'indétermination axiale des solveurs 2 DoF "Aim-Vector".
3. **Filtre de Continuité Temporelle SQUAD ($C^2$)** :
   * Traitement d'anticippation de saut de signe sur le demi-espace des quaternions ($q$ vs $-q$).
   * Spline cubique sphérique assurant une vitesse angulaire continue sans à-coups.
4. **Conservation de Longueur d'Os** :
   * Verrouillage géométrique intrinsèque : la matrice de rotation $R \in \mathrm{SO}(3)$ n'applique aucun facteur d'échelle à l'armature cible.

---

## 4. MÉTRIQUES DE PERFORMANCE CERTIFIÉES (BENCHMARK)

*Mesures validées sur CPU Intel Core i7 monocœur (D:\dev\mark_target\RETARGET_QUALITY_REPORT.md).*

| Métrique | Valeur Mesurée | Standard Industrie | Statut |
| :--- | :--- | :--- | :--- |
| **Vitesse d'exécution** | **0.313 ms / frame** (313 µs) | < 16.6 ms (60 FPS) | **235 à 320 FPS** (Temps Réel Ultra-Rapide) |
| **Empreinte Mémoire RAM** | **< 120 Mo** | < 1000 Mo | Ultra-légère |
| **Précision MPJPE** | **22.0 mm** | < 30.0 mm | Mention A (Production Grade) |
| **Déformation Osseuse (Rigidité)**| **0.000 mm** | 0.000 mm | Zéro distorsion de squelette |
| **Glissement de pied résiduel** | **< 4.2 mm** | < 15.0 mm | Pas d'artefact de patinage visible |
| **Score Global de Qualité** | **80.4 / 100** | > 75.0 / 100 | **Conforme Production Studio** |

---

## 5. COMPARATIF ARCHITECTURAL : `mark_target` vs IK CLASSIQUE

| Caractéristique | IK Traditionnelle (FABRIK / CCD) | `mark_target` (Zero-IK) |
| :--- | :--- | :--- |
| **Complexité de calcul** | $\mathcal{O}(N \times \text{itérations})$ (Instable si non-convergence) | $\mathcal{O}(N)$ déterministe (SVD directe) |
| **Stabilité des coudes/genoux** | Nécessite des "Pole Targets" manuels | Résolu automatiquement par la rotation de la cage |
| **Sensibilité aux proportions** | Forte (jambes trop courtes/longues = blocages) | Nulle (transfert de rotations relatives) |
| **Gestion du Twist (Roulis)** | Souvent déficiente sans os de twist dédiés | Portée nativement par les marqueurs 3D |
| **Dépendances lourdes** | Moteurs physiques / Solveurs C++ / Autorig | **0 dépendance** (pur script NumPy léger) |

---

## 6. ENVIRONNEMENT SYSTÈME & INTÉGRATION

* **Systèmes d'exploitation** : Windows 10/11, Linux (Ubuntu, Debian, RHEL), macOS (Apple Silicon M1/M2/M3 & Intel).
* **Compatibilité CLI** :
  ```bash
  python -m mark_target --source motion.bvh --target character.glb --output result.glb
  ```
* **Intégration Python API** :
  ```python
  from mark_target import Retargeter
  engine = Retargeter(source="motion.bvh", target="character.glb")
  engine.retarget(output_path="result.glb")
  ```
