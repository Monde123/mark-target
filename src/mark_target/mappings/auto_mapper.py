"""Module mappings.auto_mapper
===========================
Moteur d'Auto-Identification et d'Alignement par Ossature Tampon.
Identifie automatiquement les os de rigs hétérogènes (Mixamo, Blender Rigify,
Unreal Engine, VRoid/VRM, CMU/Biovision BVH, SMPL-X) avec repli topologique 3D
aveugle à la nomenclature, et calcule les transformations rigides d'alignement
de repère global (Z-up/Y-up) et de pose de repos (A-Pose <-> T-Pose <-> quelconque).
"""

from __future__ import annotations
import re
from typing import Dict, List, Optional, Tuple, Set
import numpy as np

from mark_target.core.geometry import (
    quat_identity,
    quat_normalize,
    quat_mul,
    quat_inv,
    quat_from_two_vectors,
    matrix_to_quaternion,
    orthonormal_frame_from_vectors,
)
from mark_target.mappings.standard_humanoid import (
    STANDARD_HUMANOID_BONES,
    STANDARD_HUMANOID_PARENTS,
)
from mark_target.mappings.buffer_armature import CanonicalBufferArmature
from mark_target.mappings.topological_mapper import TopologicalGeometricIdentifier


class AutoBoneIdentifier:
    """
    Identificateur automatique sémantique d'os.
    Reconnaît les segments anatomiques maîtres et ignore intelligemment les os auxiliaires.
    """

    AUXILIARY_SUBSTRINGS = (
        "twist", "cloth", "hair", "skirt", "prop", "weapon",
        "ik", "pole", "top_end", "_end", "nub", "_tip", "tip",
        "ctr-", "ctr_", "def-cor-", "-cor-", "_cor_", "mch-", "mch_",
        "org-", "org_", "properties_", "stretch", "root_ear",
        "ear_", "teeth", "tongue", "cheek", "lip", "nose", "laugh",
        "jawline", "facering", "eyelid", "brow", "forehead", "chin_",
        "temple", "squint", "crease", "eyedot", "head_top", "scarf",
        "ponytail", "ltc-", "mstr-", "j_sec_", "j_adj_", "bust",
        "bagpack", "wire", "ribbon",
    )

    LEFT_PATTERNS = [
        re.compile(r"left", re.IGNORECASE),
        re.compile(r"(?:^|[_\.\-:])l(?:[_\.\-:]|$)", re.IGNORECASE),
        re.compile(r"^l[A-Z]"),
        re.compile(r"[\._\-]l$", re.IGNORECASE),
    ]
    RIGHT_PATTERNS = [
        re.compile(r"right", re.IGNORECASE),
        re.compile(r"(?:^|[_\.\-:])r(?:[_\.\-:]|$)", re.IGNORECASE),
        re.compile(r"^r[A-Z]"),
        re.compile(r"[\._\-]r$", re.IGNORECASE),
    ]

    PREFIXES = [
        "mixamorig:", "mixamorig_", "mixamorig",
        "def-", "org-", "mch-", "j_bip_c_", "j_bip_l_", "j_bip_r_", "j_bip_",
        "bip01_", "bip01", "b_", "valvebiped_", "armature_", "root_"
    ]

    BODY_PATTERNS: List[Tuple[str, List[str]]] = [
        ("Hips", ["hips", "pelvis", "hip", "root_motion"]),
        ("Spine2", ["spine2", "upperchest", "upper_chest", "chest2", "mid_shoulder", "midshoulder"]),
        ("Spine1", ["spine1", "chest", "thorax"]),
        ("Spine", ["spine0", "spine", "abdomen", "torso"]),
        ("Neck", ["neck"]),
        ("Head", ["head"]),
        ("Jaw", ["jaw", "chin"]),
        ("LeftEye", ["lefteye", "eye_l", "eye.l"]),
        ("RightEye", ["righteye", "eye_r", "eye.r"]),
    ]

    LIMB_PATTERNS: List[Tuple[str, List[str]]] = [
        ("Shoulder", ["shoulder", "clavicle", "collar"]),
        ("ForeArm", ["forearm", "lowerarm", "lower_arm", "fore_arm", "ulna", "elbow"]),
        ("Arm", ["upperarm", "upper_arm", "up_arm", "bicep", "shldr", "arm"]),
        ("Hand", ["hand", "wrist", "palm"]),
        ("Leg", ["lowerleg", "lower_leg", "lowleg", "low_leg", "calf", "shin", "knee"]),
        ("UpLeg", ["upleg", "upperleg", "upper_leg", "up_leg", "thigh", "hip"]),
        ("Leg", ["leg"]),
        ("ToeBase", ["toebase", "toe_base", "ball", "toes"]),
        ("Foot", ["foot", "ankle"]),
        ("ToeBase", ["toe"]),
    ]

    FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

    @classmethod
    def _strip_name(cls, raw_name: str) -> str:
        """Nettoie les préfixes et suffixes de nommage."""
        cleaned = raw_name.strip()
        lower = cleaned.lower()
        for p in cls.PREFIXES:
            if lower.startswith(p):
                cleaned = cleaned[len(p):]
                lower = cleaned.lower()
                break
        return cleaned

    @classmethod
    def _detect_side(cls, name: str) -> Optional[str]:
        """Détecte si un nom d'os appartient au côté 'Left' ou 'Right'."""
        for pat in cls.LEFT_PATTERNS:
            if pat.search(name):
                return "Left"
        for pat in cls.RIGHT_PATTERNS:
            if pat.search(name):
                return "Right"
        return None

    @classmethod
    def identify_bone(cls, raw_name: str) -> Optional[str]:
        """
        Associe un nom d'os arbitraire au nom standard pivot (55 os).
        Retourne None si l'os est un auxiliaire non standard (twist, contrôleur, facial, vêtement).
        """
        lower = raw_name.lower()
        if any(ign in lower for ign in cls.AUXILIARY_SUBSTRINGS):
            return None
        if re.search(r"(?:^|[_\.\-])top$", lower):
            return None

        side = cls._detect_side(raw_name)

        # 1. Vérification des doigts si un côté est présent
        if side:
            tokens = set(re.split(r"[_\.\-:\s]+", lower))
            for finger in cls.FINGER_NAMES:
                if finger.lower() in lower:
                    if "4" in lower or "tip" in tokens:
                        return None
                    digit = None
                    for d in ["1", "2", "3"]:
                        if d in lower:
                            digit = d
                            break
                    if not digit:
                        if finger == "Thumb":
                            if "cmc" in tokens or "metacarpal" in tokens:
                                digit = "1"
                            elif "mcp" in tokens or "proximal" in tokens:
                                digit = "2"
                            elif "ip" in tokens or "distal" in tokens:
                                digit = "3"
                            else:
                                digit = "1"
                        else:
                            if tokens & {"proximal", "meta", "metacarpal", "mcp", "cmc"}:
                                digit = "1"
                            elif tokens & {"intermediate", "pip"}:
                                digit = "2"
                            elif tokens & {"distal", "dip"}:
                                digit = "3"
                            else:
                                digit = "1"
                    return f"{side}Hand{finger}{digit}"

        # 2. Vérification des membres (bras / jambes) si un côté est présent
        if side:
            for std_limb, aliases in cls.LIMB_PATTERNS:
                for alias in aliases:
                    if alias in lower:
                        return f"{side}{std_limb}"

        # 3. Vérification des os du corps axial
        for std_name, aliases in cls.BODY_PATTERNS:
            for alias in aliases:
                if alias in lower:
                    if "eye" in alias and side:
                        return f"{side}Eye"
                    if "eyedot" in lower:
                        return None
                    return std_name

        return None

    @classmethod
    def map_skeleton(cls, bone_names: List[str]) -> Dict[str, str]:
        """
        Analyse une liste de noms d'os et retourne le mapping {raw_bone_name: standard_bone_name}.
        """
        candidates: List[Tuple[str, str]] = []
        raw_lowers = [b.lower() for b in bone_names]
        has_spine3 = any("spine3" in rl or "spine_3" in rl or "spine.003" in rl for rl in raw_lowers)
        has_bare_spine = any(
            re.search(r"(?:^|[_\.\-:])spine(?:0)?(?:$|[_\.\-:])", rl) for rl in raw_lowers
        )

        for raw in bone_names:
            std = cls.identify_bone(raw)
            if not std:
                continue
            rl = raw.lower()
            if has_spine3 and not has_bare_spine:
                if "spine3" in rl or "spine_3" in rl or "spine.003" in rl:
                    std = "Spine2"
                elif std == "Spine2" and ("spine2" in rl or "spine_2" in rl or "spine.002" in rl):
                    std = "Spine1"
                elif std == "Spine1" and ("spine1" in rl or "spine_1" in rl or "spine.001" in rl):
                    std = "Spine"
            candidates.append((raw, std))

        # Privilégier le segment proximal ('1' avant '2'/'3') en cas de bendy-bones Rigify (Upperarm1 vs Upperarm2)
        # et désambiguïser SMPL/SMPL-X (collar+shoulder -> Shoulder+Arm, ankle+foot -> Foot+ToeBase)
        cand_stds = {std for _, std in candidates}
        disambiguated: List[Tuple[str, str]] = []
        for raw, std in candidates:
            rl = raw.lower()
            new_std = std
            for side in ("Left", "Right"):
                if (
                    std == f"{side}Shoulder"
                    and f"{side}Arm" not in cand_stds
                    and "shoulder" in rl
                    and any(
                        s == f"{side}Shoulder" and ("collar" in r.lower() or "clavicle" in r.lower())
                        for r, s in candidates
                    )
                ):
                    new_std = f"{side}Arm"
                    break
                if (
                    std == f"{side}Foot"
                    and f"{side}ToeBase" not in cand_stds
                    and "foot" in rl
                    and "ankle" not in rl
                    and any(
                        s == f"{side}Foot" and "ankle" in r.lower()
                        for r, s in candidates
                    )
                ):
                    new_std = f"{side}ToeBase"
                    break
            disambiguated.append((raw, new_std))
        candidates = disambiguated

        def _rank(item: Tuple[str, str]) -> Tuple[int, int, int, str]:
            raw_n, _ = item
            rl = raw_n.lower()
            is_sec = 1 if re.search(r"(?:^|[a-z_])2(?:$|\.|_)", rl) else 0
            is_hip_fallback = 1 if ("hip" in rl and "hips" not in rl) else 0
            return (is_sec, is_hip_fallback, len(raw_n), raw_n)

        mapping: Dict[str, str] = {}
        used_standard: Set[str] = set()
        for raw, std in sorted(candidates, key=_rank):
            if std not in used_standard:
                mapping[raw] = std
                used_standard.add(std)

        return mapping

    @classmethod
    def count_collisions(cls, bone_names: List[str]) -> Dict[str, int]:
        """Compte combien de noms distincts convergent vers chaque os standard."""
        counts: Dict[str, int] = {}
        for raw in bone_names:
            std = cls.identify_bone(raw)
            if std:
                counts[std] = counts.get(std, 0) + 1
        return counts


class BufferRigMapper:
    """
    Gestionnaire de correspondance et d'alignement géométrique vers l'ossature tampon.
    Calcule les pré-rotations nécessaires pour absorber :
    1) Les différences de repère global (ex: Z-up vs Y-up)
    2) Les différences de pose de repos (ex: A-Pose vs T-Pose vs pose quelconque)
    """

    def __init__(
        self,
        source_bones: List[str],
        target_bones: List[str],
        source_rest_positions: Optional[Dict[str, np.ndarray]] = None,
        target_rest_positions: Optional[Dict[str, np.ndarray]] = None,
        source_parents: Optional[Dict[str, Optional[str]]] = None,
        target_parents: Optional[Dict[str, Optional[str]]] = None,
        custom_mapping: Optional[Dict[str, str]] = None,
    ):
        self.source_rest_pos = source_rest_positions or {}
        self.target_rest_pos = target_rest_positions or {}
        self.source_parents = source_parents or {}
        self.target_parents = target_parents or {}

        # 1. Identification sémantique (Tier 1)
        self.source_to_standard = AutoBoneIdentifier.map_skeleton(source_bones)
        self.target_to_standard = AutoBoneIdentifier.map_skeleton(target_bones)

        # 2. Repli topologique et géométrique (Tier 2) si le rig est anonyme, peu reconnu,
        #    ou présente des collisions génériques multi-segments (ex: leg_joint_L_1..5)
        def _needs_topological_fallback(bones: List[str], mapped: Dict[str, str]) -> Tuple[bool, bool]:
            collisions = AutoBoneIdentifier.count_collisions(bones)
            heavy_generic_collision = sum(1 for c in collisions.values() if c >= 3) >= 2 and len(mapped) < 12
            if heavy_generic_collision:
                return True, True
            if len(mapped) < 4:
                return True, len(mapped) < 4
            ratio = len(mapped) / max(len(bones), 1)
            return ratio < 0.25, False

        need_src_topo, replace_src_generic = _needs_topological_fallback(source_bones, self.source_to_standard)
        if need_src_topo and self.source_parents and self.source_rest_pos:
            topo_src = TopologicalGeometricIdentifier.map_skeleton_topological(
                source_bones, self.source_parents, self.source_rest_pos
            )
            if replace_src_generic and len(topo_src) >= len(self.source_to_standard):
                self.source_to_standard = dict(topo_src)
            else:
                used_src_std = set(self.source_to_standard.values())
                for b, std in topo_src.items():
                    if b not in self.source_to_standard and std not in used_src_std:
                        self.source_to_standard[b] = std
                        used_src_std.add(std)

        need_tgt_topo, replace_tgt_generic = _needs_topological_fallback(target_bones, self.target_to_standard)
        if need_tgt_topo and self.target_parents and self.target_rest_pos:
            topo_tgt = TopologicalGeometricIdentifier.map_skeleton_topological(
                target_bones, self.target_parents, self.target_rest_pos
            )
            if replace_tgt_generic and len(topo_tgt) >= len(self.target_to_standard):
                self.target_to_standard = dict(topo_tgt)
            else:
                used_tgt_std = set(self.target_to_standard.values())
                for b, std in topo_tgt.items():
                    if b not in self.target_to_standard and std not in used_tgt_std:
                        self.target_to_standard[b] = std
                        used_tgt_std.add(std)

        self.direct_custom_map: Dict[str, str] = {}

        if custom_mapping:
            std_set = set(STANDARD_HUMANOID_BONES)
            for k, v in custom_mapping.items():
                if v in std_set:
                    if k in target_bones:
                        self.target_to_standard[k] = v
                    elif k in source_bones:
                        self.source_to_standard[k] = v
                    else:
                        matched_tgt = [b for b in target_bones if b.lower() == k.lower()]
                        matched_src = [b for b in source_bones if b.lower() == k.lower()]
                        if matched_tgt:
                            self.target_to_standard[matched_tgt[0]] = v
                        elif matched_src:
                            self.source_to_standard[matched_src[0]] = v
                        else:
                            self.target_to_standard[k] = v
                elif k in source_bones and v in target_bones:
                    self.direct_custom_map[k] = v

        self.standard_to_target = {std: tgt for tgt, std in self.target_to_standard.items()}

        # Résolution anatomique : si la source a Shoulder mais pas Arm séparé (ex: MID_SHOULDER -> LEFT_SHOULDER -> LEFT_ELBOW)
        for side in ["Left", "Right"]:
            sh_std = f"{side}Shoulder"
            arm_std = f"{side}Arm"
            if arm_std not in self.source_to_standard.values():
                src_sh = [s for s, std in self.source_to_standard.items() if std == sh_std]
                if src_sh:
                    self.source_to_standard[src_sh[0]] = arm_std

        # Repères globaux Source et Cible (pour absorber Z-up <-> Y-up, orientations globales)
        self.source_rig_axes = self._compute_rig_axes(self.source_rest_pos, self.source_parents, self.source_to_standard)
        self.target_rig_axes = self._compute_rig_axes(self.target_rest_pos, self.target_parents, self.target_to_standard)

        self.world_basis_alignment: np.ndarray = self._compute_world_basis_alignment()
        self.source_align_rotations: Dict[str, np.ndarray] = {}
        self.target_align_rotations: Dict[str, np.ndarray] = {}
        self.source_anat_frames: Dict[str, np.ndarray] = {}
        self.target_anat_frames: Dict[str, np.ndarray] = {}

        self._compute_alignment_rotations()

    @staticmethod
    def _compute_rig_axes(
        positions: Dict[str, np.ndarray],
        parents: Dict[str, Optional[str]],
        to_standard: Dict[str, str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Détecte (u_up, u_lat, u_fwd) avec priorité aux indices sémantiques fiables s'ils existent."""
        if len(positions) < 4:
            return (
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
        std_to_bone = {std: b for b, std in to_standard.items() if b in positions}
        # Si les deux bras ou deux hanches et pieds sont connus, déduire exactement sans ambiguïté
        u_up = None
        u_lat = None
        u_fwd = None

        if "LeftArm" in std_to_bone and "RightArm" in std_to_bone:
            p_l = np.asarray(positions[std_to_bone["LeftArm"]], dtype=np.float64).reshape(3)
            p_r = np.asarray(positions[std_to_bone["RightArm"]], dtype=np.float64).reshape(3)
            lat_vec = p_l - p_r
            if float(np.linalg.norm(lat_vec)) > 1e-5:
                u_lat = TopologicalGeometricIdentifier._best_axis_unit(lat_vec)

        if "Head" in std_to_bone:
            for base_std in ("Hips", "Spine", "Spine1", "Spine2", "Neck"):
                if base_std in std_to_bone:
                    p_h = np.asarray(positions[std_to_bone["Head"]], dtype=np.float64).reshape(3)
                    p_b = np.asarray(positions[std_to_bone[base_std]], dtype=np.float64).reshape(3)
                    up_vec = p_h - p_b
                    if float(np.linalg.norm(up_vec)) > 1e-5:
                        u_up = TopologicalGeometricIdentifier._best_axis_unit(up_vec)
                        break

        if "LeftFoot" in std_to_bone and "LeftToeBase" in std_to_bone:
            p_f = np.asarray(positions[std_to_bone["LeftFoot"]], dtype=np.float64).reshape(3)
            p_t = np.asarray(positions[std_to_bone["LeftToeBase"]], dtype=np.float64).reshape(3)
            if u_up is not None:
                fwd_vec = (p_t - p_f) - float(np.dot(p_t - p_f, u_up)) * u_up
            else:
                fwd_vec = p_t - p_f
            if float(np.linalg.norm(fwd_vec)) > 1e-5:
                u_fwd = TopologicalGeometricIdentifier._best_axis_unit(fwd_vec)

        if u_up is not None and u_lat is not None:
            if u_fwd is None:
                u_fwd = np.cross(u_lat, u_up)
                u_fwd /= max(float(np.linalg.norm(u_fwd)), 1e-8)
            else:
                # Ré-orthogonaliser proprement
                u_lat = np.cross(u_up, u_fwd)
                u_lat /= max(float(np.linalg.norm(u_lat)), 1e-8)
                u_fwd = np.cross(u_lat, u_up)
                u_fwd /= max(float(np.linalg.norm(u_fwd)), 1e-8)
            return u_up, u_lat, u_fwd

        # Si un seul sous-ensemble (ex: haut du corps avec LeftArm/RightArm seulement), utiliser le détecteur géométrique puis corriger le signe latéral
        det_up, det_lat, det_fwd = TopologicalGeometricIdentifier.detect_rig_axes(positions, parents=parents)
        if u_lat is not None and abs(float(np.dot(u_lat, det_up))) < 0.5:
            # Préserver u_lat = Left - Right exact et ajuster det_fwd si nécessaire
            if float(np.dot(u_lat, det_lat)) < 0.0:
                det_lat = -det_lat
                det_fwd = -det_fwd
        return det_up, det_lat, det_fwd

    def _compute_world_basis_alignment(self) -> np.ndarray:
        """Quaternion R_world_align amenant le repère global source vers le repère global cible."""
        if len(self.source_rest_pos) < 4 or len(self.target_rest_pos) < 4:
            return quat_identity()
        s_up, s_lat, s_fwd = self.source_rig_axes
        t_up, t_lat, t_fwd = self.target_rig_axes
        B_src = np.column_stack([s_lat, s_up, s_fwd])
        B_tgt = np.column_stack([t_lat, t_up, t_fwd])
        R = B_tgt @ B_src.T
        if np.allclose(R, np.eye(3), atol=1e-3):
            return quat_identity()
        return matrix_to_quaternion(R)

    @staticmethod
    def _primary_bone_direction(
        bone: str,
        std_bone: str,
        parents: Dict[str, Optional[str]],
        positions: Dict[str, np.ndarray],
        rig_axes: Tuple[np.ndarray, np.ndarray, np.ndarray],
        to_standard: Optional[Dict[str, str]] = None,
    ) -> Optional[np.ndarray]:
        """Extrait le vecteur directeur géométrique de l'os au repos."""
        if bone not in positions:
            return None
        u_up, _u_lat, u_fwd = rig_axes
        if std_bone in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"):
            # Pour les os axiaux du tronc et la tête, privilégier l'axe vertical anatomique du rig
            # afin d'éviter qu'une bifurcation (épaules/hanches) ou les yeux/mâchoire ne fassent basculer le repère
            return u_up.copy()

        p_b = np.asarray(positions[bone], dtype=np.float64).reshape(3)
        children = [b for b, p in parents.items() if p == bone and b in positions]
        if not children and to_standard:
            children = [
                b for b, s_c in to_standard.items()
                if STANDARD_HUMANOID_PARENTS.get(s_c) == std_bone and b in positions
            ]
        if children:
            if std_bone.endswith("Hand") and len(children) >= 2:
                pts = [np.asarray(positions[c], dtype=np.float64).reshape(3) - p_b for c in children]
                mean_dir = np.mean(pts, axis=0)
                n_m = float(np.linalg.norm(mean_dir))
                if n_m > 1e-6:
                    return mean_dir / n_m
            best_c = max(
                children,
                key=lambda c: float(np.linalg.norm(np.asarray(positions[c], dtype=np.float64).reshape(3) - p_b)),
            )
            diff = np.asarray(positions[best_c], dtype=np.float64).reshape(3) - p_b
            norm = float(np.linalg.norm(diff))
            if norm > 1e-6:
                return diff / norm

        # Os feuille sans enfants : pieds/orteils vers l'avant, sinon hériter la direction du parent
        if std_bone.endswith("Foot") or std_bone.endswith("ToeBase"):
            return u_fwd.copy()
        parent_b = parents.get(bone)
        if (not parent_b or parent_b not in positions) and to_standard:
            std_par = STANDARD_HUMANOID_PARENTS.get(std_bone)
            if std_par:
                parent_b = next(
                    (b for b, s in to_standard.items() if s == std_par and b in positions),
                    None,
                )
        if parent_b and parent_b in positions:
            diff = p_b - np.asarray(positions[parent_b], dtype=np.float64).reshape(3)
            norm = float(np.linalg.norm(diff))
            if norm > 1e-6:
                return diff / norm
        return None

    @staticmethod
    def _anatomical_secondary_hint(
        std_bone: str,
        rig_axes: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """Pôle secondaire anatomique pour construire un trièdre 3D complet de l'os au repos."""
        u_up, u_lat, u_fwd = rig_axes
        if any(k in std_bone for k in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Hips", "Spine")):
            return u_fwd
        if "Foot" in std_bone or "Toe" in std_bone:
            return u_up
        return u_fwd

    def _compute_alignment_rotations(self) -> None:
        """
        Calcule les quaternions d'alignement vers l'ossature tampon canonique
        et les trièdres anatomiques 3D complets F_src, F_tgt.
        """
        canon_axes = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )

        for src_bone, std_bone in self.source_to_standard.items():
            u_canon = CanonicalBufferArmature.get_canonical_direction(std_bone)
            u_src = self._primary_bone_direction(
                src_bone, std_bone, self.source_parents, self.source_rest_pos,
                self.source_rig_axes, to_standard=self.source_to_standard,
            )
            if u_canon is not None and u_src is not None:
                self.source_align_rotations[src_bone] = quat_from_two_vectors(u_src, u_canon)
                hint_s = self._anatomical_secondary_hint(std_bone, self.source_rig_axes)
                self.source_anat_frames[src_bone] = orthonormal_frame_from_vectors(u_src, hint_s)
            else:
                self.source_align_rotations[src_bone] = quat_identity()
                if u_canon is not None:
                    hint_c = self._anatomical_secondary_hint(std_bone, canon_axes)
                    self.source_anat_frames[src_bone] = orthonormal_frame_from_vectors(u_canon, hint_c)

        for tgt_bone, std_bone in self.target_to_standard.items():
            u_canon = CanonicalBufferArmature.get_canonical_direction(std_bone)
            u_tgt = self._primary_bone_direction(
                tgt_bone, std_bone, self.target_parents, self.target_rest_pos,
                self.target_rig_axes, to_standard=self.target_to_standard,
            )
            if u_canon is not None and u_tgt is not None:
                self.target_align_rotations[tgt_bone] = quat_from_two_vectors(u_tgt, u_canon)
                hint_t = self._anatomical_secondary_hint(std_bone, self.target_rig_axes)
                self.target_anat_frames[tgt_bone] = orthonormal_frame_from_vectors(u_tgt, hint_t)
            else:
                self.target_align_rotations[tgt_bone] = quat_identity()
                if u_canon is not None:
                    hint_c = self._anatomical_secondary_hint(std_bone, canon_axes)
                    self.target_anat_frames[tgt_bone] = orthonormal_frame_from_vectors(u_canon, hint_c)

    def get_source_to_target_bone_map(self) -> Dict[str, str]:
        """Retourne la table directe {source_bone: target_bone} résolue via le tampon."""
        direct: Dict[str, str] = {}
        for src_bone, std_bone in self.source_to_standard.items():
            if std_bone in self.standard_to_target:
                direct[src_bone] = self.standard_to_target[std_bone]
        direct.update(self.direct_custom_map)
        return direct

    def get_source_to_target_alignment(self, src_bone: str, tgt_bone: str) -> np.ndarray:
        """
        Calcule le quaternion d'alignement de pose au repos Source -> Target.
        q_align = q_align_target^(-1) * q_align_source
        """
        q_s = self.source_align_rotations.get(src_bone, quat_identity())
        q_t = self.target_align_rotations.get(tgt_bone, quat_identity())
        return quat_normalize(quat_mul(quat_inv(q_t), q_s))

    def get_rest_pose_offset_quaternion(self, src_bone: str, tgt_bone: str) -> np.ndarray:
        """
        Calcule le quaternion exact q_tgt_to_src_rest tel que :
            ΔQ_tgt_world(t) = (Q_world_align * ΔQ_src_world(t) * Q_world_align^(-1)) * q_tgt_to_src_rest
        amène exactement le trièdre anatomique de l'os cible sur celui de l'os source animé.
        Absorbe rigoureusement A-Pose <-> T-Pose et les différences de repère global (Z-up/Y-up).
        """
        if src_bone in self.source_anat_frames and tgt_bone in self.target_anat_frames:
            from mark_target.core.geometry import quaternion_to_matrix
            R_w_align = quaternion_to_matrix(self.world_basis_alignment)
            F_src_in_tgt = R_w_align @ self.source_anat_frames[src_bone]
            F_tgt = self.target_anat_frames[tgt_bone]
            R_offset = F_src_in_tgt @ F_tgt.T
            return matrix_to_quaternion(R_offset)

        q_s_to_t = self.get_source_to_target_alignment(src_bone, tgt_bone)
        return quat_inv(q_s_to_t)

    def align_source_rotation_to_buffer(self, src_bone: str, q_src: np.ndarray) -> np.ndarray:
        """Applique la pré-rotation de repos pour amener la rotation en espace tampon."""
        delta_r = self.source_align_rotations.get(src_bone, quat_identity())
        return quat_normalize(quat_mul(delta_r, q_src))
