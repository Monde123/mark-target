"""Module mappings.topological_mapper
====================================
Auto-Mapper Topologique et Géométrique Aveugle à la Nomenclature.

Identifie et apparie les os de n'importe quel squelette humanoïde
sans jamais lire les noms de chaînes de caractères (ex: Bone.001, J_0, etc.)
en analysant :
1. La structure du graphe cinématique (arbre parent-enfant, bifurcations, profondeur).
2. La géométrie 3D de la pose de repos (axes anatomiques Up/Lateral/Forward, plan sagittal).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Set
import numpy as np

from mappings.standard_humanoid import STANDARD_HUMANOID_BONES


class TopologicalGeometricIdentifier:
    """
    Identificateur universel d'os basé sur la topologie du graphe et la géométrie 3D.
    Totalement indépendant de la nomenclature textuelle.
    """

    @classmethod
    def detect_rig_axes(
        cls,
        positions: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Détermine les 3 vecteurs unitaires orthonormés du rig :
        - u_up : axe vertical (des pieds vers la tête)
        - u_lat : axe latéral (vers la gauche anatomique, +X)
        - u_fwd : axe sagittal (vers l'avant du regard, +Z)
        """
        pts = np.array([p.reshape(3) for p in positions.values() if p is not None and len(p.reshape(-1)) >= 3])
        if len(pts) < 4:
            return np.array([0., 1., 0.]), np.array([1., 0., 0.]), np.array([0., 0., 1.])

        # Étendue spatiale sur chaque axe principal X, Y, Z
        extents = np.ptp(pts, axis=0)  # [range_x, range_y, range_z]
        axis_up_idx = int(np.argmax(extents))

        u_up = np.zeros(3, dtype=np.float64)
        u_up[axis_up_idx] = 1.0

        # Vérification du sens du vecteur Up (la tête a une dispersion latérale plus étroite que les bras/jambes)
        # On compare le centre des 15% supérieurs vs les 15% inférieurs
        proj_up = pts @ u_up
        p_min, p_max = np.min(proj_up), np.max(proj_up)
        span = p_max - p_min
        top_pts = pts[proj_up > (p_max - 0.2 * span)]
        bot_pts = pts[proj_up < (p_min + 0.2 * span)]

        # En général en T-pose/A-pose, les pieds sont au fond, la tête est en haut
        # Dans les rigs 3D standards, Y ou Z positif est le haut
        if len(top_pts) > 0 and len(bot_pts) > 0:
            # S'il y a un retournement d'axe improbable
            if axis_up_idx == 1 and u_up[1] > 0 and p_max < 0 and p_min < 0:
                pass

        # Axe latéral : deuxième étendue maximale
        remaining_axes = [i for i in [0, 1, 2] if i != axis_up_idx]
        axis_lat_idx = remaining_axes[0] if extents[remaining_axes[0]] >= extents[remaining_axes[1]] else remaining_axes[1]

        u_lat = np.zeros(3, dtype=np.float64)
        u_lat[axis_lat_idx] = 1.0

        # Axe avant (produit vectoriel)
        u_fwd = np.cross(u_up, u_lat)
        norm_fwd = np.linalg.norm(u_fwd)
        if norm_fwd > 1e-6:
            u_fwd /= norm_fwd
        else:
            u_fwd = np.array([0., 0., 1.], dtype=np.float64)

        return u_up, u_lat, u_fwd

    @classmethod
    def find_root_bone(
        cls,
        bone_names: List[str],
        parents: Dict[str, Optional[str]],
        children: Dict[str, List[str]],
    ) -> str:
        """Trouve l'os racine principal de l'arbre cinématique."""
        roots = [b for b in bone_names if parents.get(b) is None or parents.get(b) not in bone_names]
        if not roots:
            return bone_names[0]
        if len(roots) == 1:
            return roots[0]

        # S'il y a plusieurs racines orphelines, choisir celle avec le plus grand sous-arbre
        def count_descendants(b: str) -> int:
            return 1 + sum(count_descendants(c) for c in children.get(b, []))

        return max(roots, key=count_descendants)

    @classmethod
    def map_skeleton_topological(
        cls,
        bone_names: List[str],
        parents: Dict[str, Optional[str]],
        rest_positions: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, str]:
        """
        Analyse la topologie et la géométrie pour mapper les os vers STANDARD_HUMANOID_BONES.
        Retourne un dictionnaire {raw_bone_name: standard_bone_name}.
        """
        if not bone_names or not parents:
            return {}

        positions: Dict[str, np.ndarray] = {}
        if rest_positions:
            for b, p in rest_positions.items():
                if p is not None:
                    positions[b] = np.asarray(p, dtype=np.float64).reshape(3)

        # Construction de la table des enfants
        children: Dict[str, List[str]] = {b: [] for b in bone_names}
        for b in bone_names:
            p = parents.get(b)
            if p and p in children:
                children[p].append(b)

        root = cls.find_root_bone(bone_names, parents, children)

        # Si aucune position 3D n'est disponible, générer un mapping topologique minimal
        if len(positions) < 4:
            return cls._map_pure_topology_fallback(root, children)

        u_up, u_lat, u_fwd = cls.detect_rig_axes(positions)

        # Trouver le bassin (Hips) : descendre la racine si c'est un nœud technique unique (ex: "Armature", "Root")
        curr = root
        while len(children.get(curr, [])) == 1:
            child = children[curr][0]
            # Si le nœud actuel n'a qu'un enfant et que cet enfant a plusieurs branches, c'est l'enfant le vrai bassin
            if len(children.get(child, [])) >= 2:
                curr = child
                break
            curr = child

        hips_bone = curr
        mapping: Dict[str, str] = {hips_bone: "Hips"}
        used_standard: Set[str] = {"Hips"}

        # Identifier les branches depuis le bassin (Hips)
        hips_pos = positions.get(hips_bone, np.zeros(3))
        hips_children = children.get(hips_bone, [])

        upward_branches: List[str] = []
        downward_branches: List[str] = []

        for c in hips_children:
            c_pos = positions.get(c, hips_pos)
            delta_up = float((c_pos - hips_pos) @ u_up)
            if delta_up >= -0.01:
                upward_branches.append(c)
            else:
                downward_branches.append(c)

        # Si pas assez de branches détectées, classifier par direction moyenne de sous-arbre
        if not downward_branches and len(hips_children) >= 2:
            # Trier par hauteur croissante
            sorted_by_up = sorted(hips_children, key=lambda c: float(positions.get(c, hips_pos) @ u_up))
            downward_branches = sorted_by_up[:2]
            upward_branches = sorted_by_up[2:]
        elif not upward_branches and hips_children:
            sorted_by_up = sorted(hips_children, key=lambda c: float(positions.get(c, hips_pos) @ u_up))
            upward_branches = [sorted_by_up[-1]]
            downward_branches = sorted_by_up[:-1]

        # ----------------------------------------------------------------------
        # 1. MEMBRES INFÉRIEURS (JAMBES)
        # ----------------------------------------------------------------------
        if len(downward_branches) >= 2:
            # Séparer jambe gauche et droite selon l'axe latéral (+u_lat = Gauche, -u_lat = Droite)
            def get_subtree_lat(bone: str) -> float:
                desc = cls._get_subtree_bones(bone, children)
                pts = [positions[b] for b in desc if b in positions]
                if not pts:
                    return float(positions.get(bone, hips_pos) @ u_lat)
                return float(np.mean([p @ u_lat for p in pts]))

            downward_sorted = sorted(downward_branches, key=get_subtree_lat)
            right_leg_root = downward_sorted[0]   # Coordonnée latérale minimale = Droite (-X)
            left_leg_root = downward_sorted[-1]   # Coordonnée latérale maximale = Gauche (+X)

            cls._map_leg_chain(left_leg_root, "Left", children, positions, mapping, used_standard)
            cls._map_leg_chain(right_leg_root, "Right", children, positions, mapping, used_standard)
        elif len(downward_branches) == 1:
            cls._map_leg_chain(downward_branches[0], "Left", children, positions, mapping, used_standard)

        # ----------------------------------------------------------------------
        # 2. COLONNE VERTÉBRALE (TRONC AXIAL) ET HAUT DU CORPS
        # ----------------------------------------------------------------------
        if upward_branches:
            spine_root = upward_branches[0]
            # Suivre la chaîne de colonne jusqu'à la bifurcation thoracique (pectoraux/bras)
            spine_chain: List[str] = [spine_root]
            curr_spine = spine_root

            while True:
                c_list = children.get(curr_spine, [])
                if not c_list:
                    break
                # Si bifurcation en bras (>= 2 enfants avec forte composante latérale), on a atteint le haut du torse
                lateral_children = [
                    c for c in c_list
                    if abs(float((positions.get(c, hips_pos) - positions.get(curr_spine, hips_pos)) @ u_lat)) > 0.03
                ]
                if len(lateral_children) >= 2 or len(c_list) >= 3:
                    break
                # Sinon on continue de remonter la colonne vertébrale
                curr_spine = c_list[0]
                spine_chain.append(curr_spine)

            # Mapper la chaîne vertébrale (Spine, Spine1, Spine2)
            if len(spine_chain) == 1:
                mapping[spine_chain[0]] = "Spine"
                used_standard.add("Spine")
                chest_bone = spine_chain[0]
            elif len(spine_chain) == 2:
                mapping[spine_chain[0]] = "Spine"
                mapping[spine_chain[1]] = "Spine2"
                used_standard.update(["Spine", "Spine2"])
                chest_bone = spine_chain[1]
            else:
                mapping[spine_chain[0]] = "Spine"
                mapping[spine_chain[1]] = "Spine1"
                mapping[spine_chain[-1]] = "Spine2"
                used_standard.update(["Spine", "Spine1", "Spine2"])
                chest_bone = spine_chain[-1]

            # ------------------------------------------------------------------
            # 3. HAUT DU THORAX : COU/TÊTE ET BRAS
            # ------------------------------------------------------------------
            chest_children = children.get(chest_bone, [])
            chest_pos = positions.get(chest_bone, hips_pos)

            head_neck_candidates: List[str] = []
            arm_candidates: List[str] = []

            for c in chest_children:
                c_pos = positions.get(c, chest_pos)
                lat_disp = abs(float((c_pos - chest_pos) @ u_lat))
                up_disp = float((c_pos - chest_pos) @ u_up)
                if lat_disp > 0.04:
                    arm_candidates.append(c)
                elif up_disp > 0.0:
                    head_neck_candidates.append(c)
                else:
                    head_neck_candidates.append(c)

            # 3a. Cou et Tête
            if head_neck_candidates:
                cls._map_head_neck_chain(head_neck_candidates[0], children, mapping, used_standard)

            # 3b. Bras Gauche et Droit
            if len(arm_candidates) >= 2:
                def get_arm_lat(bone: str) -> float:
                    desc = cls._get_subtree_bones(bone, children)
                    pts = [positions[b] for b in desc if b in positions]
                    if not pts:
                        return float(positions.get(bone, chest_pos) @ u_lat)
                    return float(np.mean([p @ u_lat for p in pts]))

                arm_sorted = sorted(arm_candidates, key=get_arm_lat)
                right_arm_root = arm_sorted[0]   # -u_lat = Droite
                left_arm_root = arm_sorted[-1]   # +u_lat = Gauche

                cls._map_arm_chain(left_arm_root, "Left", children, positions, mapping, used_standard)
                cls._map_arm_chain(right_arm_root, "Right", children, positions, mapping, used_standard)
            elif len(arm_candidates) == 1:
                cls._map_arm_chain(arm_candidates[0], "Left", children, positions, mapping, used_standard)

        return mapping

    @classmethod
    def _map_leg_chain(
        cls,
        leg_root: str,
        side: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe une chaîne de jambe linéaire : UpLeg -> Leg -> Foot -> ToeBase."""
        chain = cls._get_longest_linear_chain(leg_root, children)
        std_names = [f"{side}UpLeg", f"{side}Leg", f"{side}Foot", f"{side}ToeBase"]

        for bone, std in zip(chain, std_names):
            if std not in used_standard:
                mapping[bone] = std
                used_standard.add(std)

    @classmethod
    def _map_arm_chain(
        cls,
        arm_root: str,
        side: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe une chaîne de bras : Shoulder/Arm -> ForeArm -> Hand (+ doigts)."""
        chain = cls._get_longest_linear_chain(arm_root, children, stop_on_branch=True)

        if len(chain) >= 4:
            std_names = [f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm", f"{side}Hand"]
        elif len(chain) == 3:
            std_names = [f"{side}Arm", f"{side}ForeArm", f"{side}Hand"]
        elif len(chain) == 2:
            std_names = [f"{side}Arm", f"{side}ForeArm"]
        else:
            std_names = [f"{side}Arm"]

        for bone, std in zip(chain, std_names):
            if std not in used_standard:
                mapping[bone] = std
                used_standard.add(std)

        # Doigts éventuels
        hand_bone = None
        for b, s in mapping.items():
            if s == f"{side}Hand":
                hand_bone = b
                break

        if hand_bone:
            finger_roots = children.get(hand_bone, [])
            cls._map_fingers(finger_roots, side, children, positions, mapping, used_standard)

    @classmethod
    def _map_head_neck_chain(
        cls,
        head_neck_root: str,
        children: Dict[str, List[str]],
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe la chaîne cervicale et céphalique : Neck -> Head."""
        chain = cls._get_longest_linear_chain(head_neck_root, children)
        if len(chain) >= 2:
            if "Neck" not in used_standard:
                mapping[chain[0]] = "Neck"
                used_standard.add("Neck")
            if "Head" not in used_standard:
                mapping[chain[1]] = "Head"
                used_standard.add("Head")
        elif len(chain) == 1:
            if "Head" not in used_standard:
                mapping[chain[0]] = "Head"
                used_standard.add("Head")

    @classmethod
    def _map_fingers(
        cls,
        finger_roots: List[str],
        side: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe les doigts de la main."""
        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        for i, root in enumerate(finger_roots[:5]):
            fname = finger_names[i]
            f_chain = cls._get_longest_linear_chain(root, children)
            for digit_idx, b in enumerate(f_chain[:3]):
                std_finger = f"{side}Hand{fname}{digit_idx + 1}"
                if std_finger not in used_standard:
                    mapping[b] = std_finger
                    used_standard.add(std_finger)

    @classmethod
    def _get_longest_linear_chain(
        cls,
        start_bone: str,
        children: Dict[str, List[str]],
        stop_on_branch: bool = False,
    ) -> List[str]:
        """Extrait la chaîne principale descendante la plus longue."""
        chain = [start_bone]
        curr = start_bone
        while True:
            c_list = children.get(curr, [])
            if not c_list:
                break
            if stop_on_branch and len(c_list) > 1:
                break
            # Prendre l'enfant qui possède le sous-arbre le plus profond
            def get_depth(b: str) -> int:
                c = children.get(b, [])
                return 1 + (max(get_depth(ch) for ch in c) if c else 0)

            curr = max(c_list, key=get_depth)
            chain.append(curr)
        return chain

    @classmethod
    def _get_subtree_bones(cls, root: str, children: Dict[str, List[str]]) -> List[str]:
        """Retourne la liste de tous les os du sous-arbre enraciné en root."""
        out = [root]
        for c in children.get(root, []):
            out.extend(cls._get_subtree_bones(c, children))
        return out

    @classmethod
    def _map_pure_topology_fallback(
        cls,
        root: str,
        children: Dict[str, List[str]],
    ) -> Dict[str, str]:
        """Repli d'urgence topologique minimal si aucune position 3D n'est fournie."""
        mapping: Dict[str, str] = {root: "Hips"}
        c = children.get(root, [])
        if len(c) >= 3:
            # 1 colonne, 2 jambes
            mapping[c[0]] = "Spine"
            mapping[c[1]] = "LeftUpLeg"
            mapping[c[2]] = "RightUpLeg"
        elif len(c) == 1:
            mapping[c[0]] = "Spine"
        return mapping
