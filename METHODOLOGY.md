# Méthodologie et Fondements Théoriques : Retargeting par Marqueurs 3D

Ce document expose les principes scientifiques, mathématiques et algorithmiques complets du moteur **`mark-target` (v2.0.0)** : extraction de marqueurs surfaciques, solveur SVD $\mathrm{SO}(3)$, alignement topologique et de pose 3D, conversion bind-pose exacte, lissage $\mathbb{S}^3 / \mathfrak{so}(3)$, verrouillage analytique 2-os et projection Swing-Twist.

---

## 1. Problématique Fondamentale du Retargeting

Transférer un mouvement d'un modèle source vers un modèle cible arbitraire échoue avec les approches classiques pour trois raisons mathématiques :
1. **Transfert direct de rotations locales (Joint-to-joint) :** suppose que les repères locaux au repos (*bind pose* et *bone rolls*) sont identiques entre les deux squelettes. Un écart de $90^\circ$ sur le nœud `Armature`, une différence `Y-up` / `Z-up`, ou un bras en `A-Pose` vs `T-Pose` corrompt toute la chaîne cinématique.
2. **Cinématique Inverse pure (Position IK) :** dépend fortement des longueurs relatives des membres et ne fixe pas naturellement la torsion axiale (*roll/twist*).
3. **Mono-marqueur par articulation (Aim Vector) :** un vecteur unitaire $\vec{u} \in \mathbb{S}^2$ ne contraint que **2 degrés de liberté**, laissant le roulis axial indéterminé.

---

## 2. Marqueurs Multiples, SVD Kabsch-Umeyama et Stabilité

En associant à chaque segment osseux **au moins 3 marqueurs non-colinéaires** dans $\mathbb{R}^3$, le segment définit un corps rigide de rang $\ge 2$ dont la rotation propre optimale dans $\mathrm{SO}(3)$ est unique :

### A. Échantillonnage Surfacique (`markers/surface_sampling.py` & `tracker.py`)
Sur les sources `.glb` / `.gltf` / `.vrm` dotées d'un maillage skinné :
1. **Segmentation de sous-maillage :** isole les sommets contrôlés majoritairement par chaque os.
2. **Farthest Point Sampling (FPS) :** sélectionne jusqu'à $K$ marqueurs maximisant l'enveloppe spatiale autour du pivot et vérifie le conditionnement non-colinéaire via valeurs singulières.
3. **Pondération LBS de rigidité :** pénalise les sommets mixtes aux plis articulaires :
   $$w_i = \max(0, W_{i,\text{propre}})^2 \times \max(0, W_{i,\text{propre}} - W_{i,\text{second}})$$
4. **Repli Hybride & Cages Tétraédriques (`markers/virtual_cage.py`) :** les os sans sous-maillage suffisant (ou les sources squelettiques `.bvh` / `.pk`) reçoivent automatiquement un tétraèdre rigide de rang 3 plein ; aux articulations à bifurcations multiples (`Hips`, `Spine2`) sans rotations explicites, l'orientation de la cage est résolue par le **problème de Wahba** sur l'ensemble des vecteurs enfants.

### B. SVD Kabsch-Umeyama & Contrôle RANSAC (`core/kabsch.py`, `markers/ransac_filter.py`)
Étant donnés $\mathbf{P}^{\text{rest}} = \{\mathbf{p}_i\}$ et $\mathbf{P}^{t} = \{\mathbf{q}_i\}$ centrés ($\tilde{\mathbf{p}}_i, \tilde{\mathbf{q}}_i$) avec poids $w_i$ :
$$\mathbf{H} = \sum_{i=1}^N w_i \tilde{\mathbf{p}}_i \tilde{\mathbf{q}}_i^T = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T, \qquad \mathbf{R} = \mathbf{V}\operatorname{diag}\!\left(1, 1, \operatorname{sign}(\det(\mathbf{V}\mathbf{U}^T))\right)\mathbf{U}^T \in \mathrm{SO}(3)$$
* **Fast-path RANSAC exact :** si un premier appel Kabsch global satisfait déjà $\max_i \|\mathbf{R}_{\text{global}}\tilde{\mathbf{p}}_i + \bar{\mathbf{q}} - \mathbf{q}_i\| < \tau$, l'optimum global à $100\,\%$ d'inliers est déjà atteint mathématiquement sans itération aléatoire. Dans le cas contraire (occlusions ou glissements), RANSAC sélectionne le sous-ensemble minimal sain et Green-Lagrange $\mathbf{E} = \frac{1}{2}(\mathbf{F}_{\text{sub}}^T \mathbf{F}_{\text{sub}} - \mathbf{I}_r)$ détecte les déformations plastiques excessives.

---

## 3. Indépendance de Repère, de Pose de Repos et Cinématique Bind-Pose

### A. Changement de Base Global & Alignement de Trièdres 3D (`mappings/topological_mapper.py`, `auto_mapper.py`)
1. `detect_rig_axes()` détermine automatiquement le repère canonique du rig $(u_{\text{up}}, u_{\text{lat}}, u_{\text{fwd}})$ indépendamment de l'échelle, de la verticale (`Y-up` / `Z-up`) et d'une envergure $T\text{-Pose}$ supérieure à la hauteur.
2. Entre source et cible, la rotation de changement de base global $Q_w$ aligne les deux trièdres mondiaux :
   $$R_w = [u_{\text{up}}^{\text{tgt}},\, u_{\text{lat}}^{\text{tgt}},\, u_{\text{fwd}}^{\text{tgt}}] \cdot [u_{\text{up}}^{\text{src}},\, u_{\text{lat}}^{\text{src}},\, u_{\text{fwd}}^{\text{src}}]^T$$
3. Pour chaque paire d'os mappés, on construit le trièdre anatomique complet $(e_{\text{bone}}, e_{\text{orth}}, e_{\text{flex}})$ au repos côté source ($F_{\text{src}}$) et côté cible ($F_{\text{tgt}}$). L'offset exact de pose de repos (absorbant $A\text{-Pose} \leftrightarrow T\text{-Pose}$ **et** la torsion locale de l'os) vaut :
   $$R_{\text{offset}} = (R_w F_{\text{src}}) F_{\text{tgt}}^T, \qquad \Delta Q_{\text{tgt}}(t) = \left(Q_w \, \Delta Q_{\text{src}}(t) \, Q_w^{-1}\right) \otimes Q_{\text{offset}}$$

### B. Conversion Exacte en Rotations Locales Bind-Pose (`retargeting/kinematics.py`)
Contrairement à l'affectation naïve de rotations mondiales ou à la re-rotation en cascade des enfants, `world_deltas_to_local_bind_pose` propage en ordre topologique :
$$Q_{\text{world}}(b) = \Delta Q_W(b) \otimes Q_{\text{bind}, W}(b)$$
où tout enfant non mappé hérite rigoureusement du delta $\Delta Q_W(\text{parent})$ de son ancêtre, et où l'os racine factorise la rotation hiérarchique d'éventuels nœuds parents techniques non articulaires (ex. `Armature` à $+90^\circ X$ et échelle $0.01$) :
$$Q_{\text{local}}(b) = \left(Q_{\text{world}}(\text{parent}(b))\right)^{-1} \otimes Q_{\text{world}}(b)$$

---

## 4. Régularisation Temporelle, Verrouillage au Sol et Limites Anatomiques

1. **Mémoire $\mathbb{S}^3 / \mathfrak{so}(3)$ & Spline SQUAD $C^2$ (`retargeting/temporal_state.py`, `smoothing.py`) :** alignement antipodal $\langle q_t, q_{t-1} \rangle \ge 0$, extrapolation par vitesse angulaire $\vec{\omega} = \operatorname{Log}(q_{t-1} q_{t-2}^{-1})/\Delta t$ en cas d'occlusion, puis lissage cubique sphérique SQUAD.
2. **Foot-Plant 2-Bone IK Analytique (`retargeting/foot_lock.py`) :** sur détecteur d'appui (hauteur normalisée + vitesse horizontale selon `u_up`), résout en forme fermée par la **loi des cosinus** l'angle hanche-genou maintenant exactement $L_1, L_2$ avec transition cubique $C^1$ et compensation minimale de hauteur du bassin.
3. **Limites Biomécaniques Swing-Twist (`retargeting/constraints.py`) :** décomposition $\Delta q = q_{\text{swing}} q_{\text{twist}}$ dans le repère anatomique local et projection sur un cône elliptique convexe asymétrique protégeant contre l'hyperextension.
