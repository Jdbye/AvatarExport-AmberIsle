"""
Turn a raw Amber Isle glTF export into a Unity and VRChat FBX.

The glTF from export_avatar.py keeps the game skeleton and the baked expression
blendshapes. This step renames bones to the names Unity and the VRChat SDK look
for, merges limb twist bones, opens a square hip into a V, parents loose
accessories onto the animated rig, keeps the raw eyelid bones for custom
animation, bakes node scale to 100%, and drops unused bones.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

# Unity HumanTrait names, written without spaces. The avatar mapper ignores spaces.
BODY_RENAMES = {
    "spine_C0_0_jnt": "Hips",
    "spine_C0_1_jnt": "Spine",
    "spine_C0_3_jnt": "Chest",
    "spine_C0_4_jnt": "UpperChest",
    "neck_C0_0_jnt": "Neck",
    "neck_C0_head_jnt": "Head",
    "jaw_C_bnd_jnt": "Jaw",
    "eye_L_bnd_jnt": "LeftEye",
    "eye_R_bnd_jnt": "RightEye",
    "shoulder_L0_shoulder_jnt": "LeftShoulder",
    "shoulder_R0_shoulder_jnt": "RightShoulder",
    "arm_L0_0_jnt": "LeftUpperArm",
    "arm_R0_0_jnt": "RightUpperArm",
    "arm_L0_3_jnt": "LeftLowerArm",
    "arm_R0_3_jnt": "RightLowerArm",
    "arm_L0_end_jnt": "LeftHand",
    "arm_R0_end_jnt": "RightHand",
    "leg_L0_0_jnt": "LeftUpperLeg",
    "leg_R0_0_jnt": "RightUpperLeg",
    "leg_L0_3_jnt": "LeftLowerLeg",
    "leg_R0_3_jnt": "RightLowerLeg",
    "foot_L0_0_jnt": "LeftFoot",
    "foot_R0_0_jnt": "RightFoot",
    "foot_L0_1_jnt": "LeftToes",
    "foot_R0_1_jnt": "RightToes",
}

FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Little")
FINGER_SEGMENTS = ("Proximal", "Intermediate", "Distal")


def log(msg: str) -> None:
    print(msg, flush=True)


def finger_renames() -> dict[str, str]:
    names = {}
    for side, label in (("L", "Left"), ("R", "Right")):
        for finger, finger_name in enumerate(FINGER_NAMES):
            for segment, segment_name in enumerate(FINGER_SEGMENTS):
                names[f"finger_{side}{finger}_{segment}_jnt"] = f"{label}{finger_name}{segment_name}"
    return names


def ensure_wsl_interop() -> None:
    """Windows Blender needs a live interop socket. A stale WSL_INTEROP path fails."""
    current = os.environ.get("WSL_INTEROP")
    if current and Path(current).exists():
        return
    preferred = Path("/run/WSL/489_interop")
    candidates = []
    if preferred.exists():
        candidates.append(preferred)
    run = Path("/run/WSL")
    if run.is_dir():
        candidates.extend(sorted(run.glob("*_interop"), key=lambda path: path.stat().st_mtime, reverse=True))
    for path in candidates:
        if path.exists():
            os.environ["WSL_INTEROP"] = str(path)
            log(f"WSL_INTEROP={path}")
            return


def blender_candidates() -> list[Path]:
    found = []
    roots = [
        Path(r"C:\Program Files\Blender Foundation"),
        Path("/mnt/c/Program Files/Blender Foundation"),
    ]
    installed = []
    for root in roots:
        if root.is_dir():
            installed.extend(root.glob("Blender */blender.exe"))
            installed.extend(root.glob("Blender */blender"))
    # Windows builds first on this machine: the Ubuntu Blender 5 FBX exporter fails.
    installed.sort(key=lambda path: path.parent.name, reverse=True)
    found.extend(installed)
    which = shutil.which("blender")
    if which:
        found.append(Path(which))
    found.append(Path("/usr/bin/blender"))
    unique = []
    seen = set()
    for path in found:
        key = str(path)
        if key not in seen and path.exists():
            seen.add(key)
            unique.append(path)
    return unique


def blender_path(blender: Path, path: Path) -> str:
    resolved = path.resolve()
    if blender.suffix.lower() == ".exe":
        converted = subprocess.run(["wslpath", "-w", str(resolved)], capture_output=True, text=True)
        if converted.returncode == 0 and converted.stdout.strip():
            return converted.stdout.strip()
    return str(resolved)


class Gltf:
    def __init__(self, path: Path):
        self.path = path
        self.doc = json.loads(path.read_text(encoding="utf-8"))
        uri = self.doc["buffers"][0]["uri"]
        self.blob = bytearray((path.parent / uri).read_bytes())

    def accessor(self, index: int) -> np.ndarray:
        acc = self.doc["accessors"][index]
        view = self.doc["bufferViews"][acc["bufferView"]]
        if view.get("byteStride"):
            raise RuntimeError("Strided accessors are not used by this export")
        offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dtype = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        count = acc["count"] * width
        data = np.frombuffer(self.blob, dtype=dtype, count=count, offset=offset).copy()
        return data.reshape(acc["count"], width) if width > 1 else data

    def append_accessor(self, array: np.ndarray, component: int, type_str: str) -> int:
        array = np.ascontiguousarray(array)
        while len(self.blob) % 4:
            self.blob.append(0)
        start = len(self.blob)
        self.blob += array.tobytes()
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": start, "byteLength": array.nbytes})
        acc = {
            "bufferView": len(self.doc["bufferViews"]) - 1,
            "componentType": component,
            "count": int(array.shape[0]),
            "type": type_str,
        }
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        bin_path = path.with_suffix(".bin")
        bin_path.write_bytes(self.blob)
        self.doc["buffers"][0]["byteLength"] = len(self.blob)
        self.doc["buffers"][0]["uri"] = bin_path.name
        path.write_text(json.dumps(self.doc), encoding="utf-8")


def node_index(doc: dict) -> dict[str, int]:
    found = {}
    for index, node in enumerate(doc["nodes"]):
        name = node["name"]
        previous = found.get(name)
        if previous is None or (doc["nodes"][previous].get("mesh") is not None and node.get("mesh") is None):
            found[name] = index
    return found


def parents_of(doc: dict) -> dict[int, int]:
    parents = {}
    for index, node in enumerate(doc["nodes"]):
        for child in node.get("children", []):
            parents[child] = index
    return parents


def local_matrix(node: dict) -> np.ndarray:
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    matrix = np.eye(4)
    matrix[0, 0] = 1 - 2 * (y * y + z * z)
    matrix[0, 1] = 2 * (x * y - z * w)
    matrix[0, 2] = 2 * (x * z + y * w)
    matrix[1, 0] = 2 * (x * y + z * w)
    matrix[1, 1] = 1 - 2 * (x * x + z * z)
    matrix[1, 2] = 2 * (y * z - x * w)
    matrix[2, 0] = 2 * (x * z - y * w)
    matrix[2, 1] = 2 * (y * z + x * w)
    matrix[2, 2] = 1 - 2 * (x * x + y * y)
    matrix[0, 0] *= sx
    matrix[1, 0] *= sx
    matrix[2, 0] *= sx
    matrix[0, 1] *= sy
    matrix[1, 1] *= sy
    matrix[2, 1] *= sy
    matrix[0, 2] *= sz
    matrix[1, 2] *= sz
    matrix[2, 2] *= sz
    matrix[0, 3] = tx
    matrix[1, 3] = ty
    matrix[2, 3] = tz
    return matrix


def world_matrices(doc: dict) -> dict[int, np.ndarray]:
    parents = parents_of(doc)
    worlds = {}

    def world(index: int) -> np.ndarray:
        if index in worlds:
            return worlds[index]
        matrix = local_matrix(doc["nodes"][index])
        parent = parents.get(index)
        if parent is not None:
            matrix = world(parent) @ matrix
        worlds[index] = matrix
        return matrix

    for index in range(len(doc["nodes"])):
        world(index)
    return worlds


def add_child(doc: dict, parent: int, name: str, translation) -> int:
    index = len(doc["nodes"])
    doc["nodes"].append(
        {
            "name": name,
            "translation": [float(translation[0]), float(translation[1]), float(translation[2])],
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "scale": [1.0, 1.0, 1.0],
            "children": [],
        }
    )
    doc["nodes"][parent].setdefault("children", []).append(index)
    return index


def detach(doc: dict, index: int) -> None:
    for node in doc["nodes"]:
        children = node.get("children")
        if children and index in children:
            node["children"] = [child for child in children if child != index]


def rename_bones(doc: dict) -> None:
    mapping = dict(BODY_RENAMES)
    mapping.update(finger_renames())
    by_name = node_index(doc)
    missing = [name for name in BODY_RENAMES if name not in by_name]
    missing += [
        name
        for name in finger_renames()
        if name not in by_name and not name.endswith("4_2_jnt")
    ]
    if missing:
        raise SystemExit("Skeleton is missing bones this step expects: " + ", ".join(missing[:12]))
    mapping = {old: new for old, new in mapping.items() if old in by_name}
    # A horn group is already named Head. Unity would map that instead of the head bone.
    claimed = set(mapping.values())
    for node in doc["nodes"]:
        if node["name"] in claimed and node["name"] not in mapping:
            renamed = node["name"] + "_group"
            log(f"Renamed non-bone {node['name']} to {renamed}")
            node["name"] = renamed
    by_name = node_index(doc)
    used = {node["name"] for node in doc["nodes"]}
    for old, new in mapping.items():
        if new in used and new != old:
            raise SystemExit(f"Cannot rename {old} to {new}; that name is already used")
        doc["nodes"][by_name[old]]["name"] = new
        used.discard(old)
        used.add(new)
    log(f"Renamed {len(mapping)} bones for Unity and VRChat")


def add_little_distal(gltf: Gltf) -> None:
    """The little finger stops at the intermediate bone. Unity maps a distal bone."""
    doc = gltf.doc
    by_name = node_index(doc)
    worlds = world_matrices(doc)
    parents = parents_of(doc)
    for side, label in (("L", "Left"), ("R", "Right")):
        distal_name = f"{label}LittleDistal"
        if distal_name in by_name:
            continue
        proximal = by_name.get(f"{label}LittleProximal")
        intermediate = by_name.get(f"{label}LittleIntermediate")
        if proximal is None or intermediate is None:
            # Still on the game names if this runs before rename.
            proximal = by_name[f"finger_{side}4_0_jnt"]
            intermediate = by_name[f"finger_{side}4_1_jnt"]
        tip = worlds[intermediate][:3, 3]
        prev = worlds[proximal][:3, 3]
        direction = tip - prev
        length = float(np.linalg.norm(direction))
        if length < 1e-5:
            direction = np.array([0.0, -0.02, 0.0])
        else:
            direction = direction / length * min(length, 0.025)
        parent_world = worlds[intermediate]
        local = np.linalg.inv(parent_world) @ np.array([direction[0] + tip[0], direction[1] + tip[1], direction[2] + tip[2], 1.0])
        add_child(doc, intermediate, distal_name, local[:3])
        log(f"Added {distal_name}")
    del parents


def lid_side_and_half(name: str, bone_y: float, eye_y: float) -> tuple[str, str] | None:
    if not name.startswith("eyelid_") or not name.endswith("_bnd_jnt"):
        return None
    side = "L" if name.endswith("_L_bnd_jnt") else "R" if name.endswith("_R_bnd_jnt") else None
    if side is None:
        return None
    if "_upper_" in name:
        half = "upper"
    elif "_lower_" in name:
        half = "lower"
    else:
        half = "upper" if bone_y >= eye_y else "lower"
    return side, half


def merge_eyelids(gltf: Gltf) -> set[int]:
    doc = gltf.doc
    by_name = node_index(doc)
    remove = set()
    created = {}
    lid_names = {
        ("L", "upper"): "LeftEyeLid",
        ("L", "lower"): "LeftEyeLidLower",
        ("R", "upper"): "RightEyeLid",
        ("R", "lower"): "RightEyeLidLower",
    }
    worlds = world_matrices(doc)
    head = by_name["Head"]
    for side, eye_name in (("L", "LeftEye"), ("R", "RightEye")):
        eye = by_name[eye_name]
        # Parent lids to the head so eye rotation does not drag the lids with it.
        local = np.linalg.inv(worlds[head]) @ worlds[eye]
        for half in ("upper", "lower"):
            lid = add_child(doc, head, lid_names[(side, half)], local[:3, 3])
            write_local(doc["nodes"][lid], local)
            created[(side, half)] = lid
    worlds = world_matrices(doc)
    for side, eye_name in (("L", "LeftEye"), ("R", "RightEye")):
        eye = by_name[eye_name]
        eye_y = float(worlds[eye][1, 3])
        for index, node in enumerate(doc["nodes"]):
            name = node["name"]
            classified = lid_side_and_half(name, float(worlds[index][1, 3]), eye_y)
            if classified and classified[0] == side:
                remove.add(index)
            elif name.startswith("EyelashTarget") and side == "L" and "Left" in name:
                remove.add(index)
            elif name.startswith("EyelashTarget") and side == "R" and "Right" in name:
                remove.add(index)
    if not any(doc["nodes"][index]["name"].startswith("eyelid_") for index in remove):
        raise SystemExit("No eyelid bones found to merge")

    skin = doc["skins"][0]
    joints = list(skin["joints"])
    joint_of_node = {node: slot for slot, node in enumerate(joints)}
    worlds = world_matrices(doc)
    ibm_rows = []
    created_slots = {}
    for key, node in created.items():
        joints.append(node)
        joint_of_node[node] = len(joints) - 1
        created_slots[key] = joint_of_node[node]
        ibm_rows.append(np.linalg.inv(worlds[node]).T.reshape(16))

    old_ibm = gltf.accessor(skin["inverseBindMatrices"]).reshape(-1, 16)
    eyelid_slots = {}
    for slot, node in enumerate(skin["joints"]):
        name = doc["nodes"][node]["name"]
        side = "L" if name.endswith("_L_bnd_jnt") else "R" if name.endswith("_R_bnd_jnt") else None
        if side is None or not name.startswith("eyelid_"):
            continue
        eye_y = float(worlds[by_name["LeftEye" if side == "L" else "RightEye"]][1, 3])
        classified = lid_side_and_half(name, float(worlds[node][1, 3]), eye_y)
        if classified:
            eyelid_slots[slot] = created_slots[classified]

    rewritten = set()
    moved = 0
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim.get("attributes", {})
            if "JOINTS_0" not in attrs or attrs["JOINTS_0"] in rewritten:
                continue
            joints_acc = attrs["JOINTS_0"]
            weights_acc = attrs["WEIGHTS_0"]
            rewritten.add(joints_acc)
            rewritten.add(weights_acc)
            joint_data = gltf.accessor(joints_acc).astype(np.int32)
            weight_data = gltf.accessor(weights_acc).astype(np.float32)
            changed = False
            for vertex in range(len(joint_data)):
                merged = {}
                for influence in range(4):
                    weight = float(weight_data[vertex, influence])
                    if weight <= 1e-8:
                        continue
                    slot = int(joint_data[vertex, influence])
                    slot = eyelid_slots.get(slot, slot)
                    merged[slot] = merged.get(slot, 0.0) + weight
                if len(merged) == 4 and all(int(joint_data[vertex, k]) not in eyelid_slots for k in range(4)):
                    continue
                if not any(int(joint_data[vertex, k]) in eyelid_slots and weight_data[vertex, k] > 1e-8 for k in range(4)):
                    continue
                ranked = sorted(merged.items(), key=lambda item: item[1], reverse=True)[:4]
                total = sum(weight for _, weight in ranked) or 1.0
                joint_data[vertex] = 0
                weight_data[vertex] = 0
                for influence, (slot, weight) in enumerate(ranked):
                    joint_data[vertex, influence] = slot
                    weight_data[vertex, influence] = weight / total
                changed = True
                moved += 1
            if changed:
                prim["attributes"]["JOINTS_0"] = gltf.append_accessor(joint_data.astype(np.uint16), 5123, "VEC4")
                prim["attributes"]["WEIGHTS_0"] = gltf.append_accessor(weight_data.astype(np.float32), 5126, "VEC4")

    # Drop the old eyelid joints, then compact every mesh onto the new joint order.
    keep_slots = [slot for slot, node in enumerate(skin["joints"]) if node not in remove]
    new_joints = [skin["joints"][slot] for slot in keep_slots] + [created[key] for key in (("L", "upper"), ("L", "lower"), ("R", "upper"), ("R", "lower"))]
    slot_remap = {old: new for new, old in enumerate(keep_slots)}
    for offset, key in enumerate((("L", "upper"), ("L", "lower"), ("R", "upper"), ("R", "lower"))):
        slot_remap[created_slots[key]] = len(keep_slots) + offset
    kept_ibm = [old_ibm[slot] for slot in keep_slots]
    kept_ibm.extend(ibm_rows)

    rewritten = set()
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim.get("attributes", {})
            if "JOINTS_0" not in attrs or attrs["JOINTS_0"] in rewritten:
                continue
            rewritten.add(attrs["JOINTS_0"])
            joint_data = gltf.accessor(attrs["JOINTS_0"]).astype(np.int32)
            weight_data = gltf.accessor(attrs["WEIGHTS_0"])
            for vertex in range(len(joint_data)):
                for influence in range(4):
                    if weight_data[vertex, influence] <= 1e-8:
                        joint_data[vertex, influence] = 0
                        continue
                    slot = int(joint_data[vertex, influence])
                    if slot not in slot_remap:
                        raise RuntimeError(f"Vertex still weighted to removed joint {slot}")
                    joint_data[vertex, influence] = slot_remap[slot]
            prim["attributes"]["JOINTS_0"] = gltf.append_accessor(joint_data.astype(np.uint16), 5123, "VEC4")

    skin["joints"] = new_joints
    skin["inverseBindMatrices"] = gltf.append_accessor(np.asarray(kept_ibm, dtype=np.float32), 5126, "MAT4")

    for index in sorted(remove):
        detach(doc, index)
    drop_animation_nodes(doc, remove)
    log(f"Merged eyelid weights on {moved} vertices into upper and lower lids")
    return remove


def add_distal_joints(gltf: Gltf) -> None:
    doc = gltf.doc
    by_name = node_index(doc)
    skin = doc["skins"][0]
    worlds = world_matrices(doc)
    ibm = gltf.accessor(skin["inverseBindMatrices"]).reshape(-1, 16)
    rows = [ibm[i] for i in range(len(ibm))]
    for label in ("Left", "Right"):
        node = by_name[f"{label}LittleDistal"]
        if node in skin["joints"]:
            continue
        skin["joints"].append(node)
        rows.append(np.linalg.inv(worlds[node]).T.reshape(16))
    skin["inverseBindMatrices"] = gltf.append_accessor(np.asarray(rows, dtype=np.float32), 5126, "MAT4")


def drop_animation_nodes(doc: dict, removed: set[int]) -> None:
    for anim in doc.get("animations", []):
        keep = []
        for channel in anim["channels"]:
            if channel["target"]["node"] not in removed:
                keep.append(channel)
        anim["channels"] = keep


def rotation_scale(matrix: np.ndarray) -> tuple[list[float], list[float]]:
    scale = [float(np.linalg.norm(matrix[:3, i])) or 1.0 for i in range(3)]
    rot = matrix[:3, :3].copy()
    for i in range(3):
        rot[:, i] /= scale[i]
    if np.linalg.det(rot) < 0:
        scale[0] *= -1.0
        rot[:, 0] *= -1.0
    return quat_from_matrix(rot), scale


def quat_from_matrix(matrix: np.ndarray) -> list[float]:
    m = matrix[:3, :3]
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float64)
    quat /= np.linalg.norm(quat) or 1.0
    return [float(c) for c in quat]


def write_local(node: dict, matrix: np.ndarray) -> None:
    scale = [float(np.linalg.norm(matrix[:3, i])) or 1.0 for i in range(3)]
    rot = matrix[:3, :3].copy()
    for i in range(3):
        rot[:, i] /= scale[i]
    node["translation"] = [float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])]
    node["rotation"] = quat_from_matrix(rot)
    node["scale"] = scale
    node.pop("matrix", None)


def is_anchor_bone(name: str) -> bool:
    # Face bones move for speech and blinking, so accessories should not hang from them.
    if name in ("Jaw", "LeftEye", "RightEye", "LeftEyeLid", "LeftEyeLidLower", "RightEyeLid", "RightEyeLidLower"):
        return False
    if name in BODY_RENAMES.values() or name in finger_renames().values():
        return True
    if name in ("LeftLittleDistal", "RightLittleDistal"):
        return True
    if name.startswith("Tail") and name[4:].isdigit():
        return True
    if name.startswith(("tail_", "spine_", "neck_", "leg_", "arm_", "shoulder_", "foot_", "global_", "local_")) and name.endswith("_jnt"):
        return True
    lowered = name.lower()
    return "ear" in lowered and ("jnt" in lowered or lowered.endswith(("ear", "ears", "_l", "_r")))


def reachable_nodes(doc: dict) -> set[int]:
    found = set()

    def walk(index: int) -> None:
        found.add(index)
        for child in doc["nodes"][index].get("children") or []:
            walk(child)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root)
    return found


def reparent_accessories(gltf: Gltf) -> None:
    """Static accessories under geom do not follow the head. Parent each one to the nearest animated bone."""
    doc = gltf.doc
    parents = parents_of(doc)
    worlds = world_matrices(doc)
    reachable = reachable_nodes(doc)
    anchors = [i for i, node in enumerate(doc["nodes"]) if i in reachable and is_anchor_bone(node["name"])]
    if not anchors:
        raise SystemExit("No animated bones found to parent accessories to")

    def has_anchor_ancestor(index: int) -> bool:
        current = parents.get(index)
        while current is not None:
            if is_anchor_bone(doc["nodes"][current]["name"]):
                return True
            current = parents.get(current)
        return False

    moved = 0
    for index, node in enumerate(doc["nodes"]):
        if node.get("mesh") is None or node.get("skin") is not None:
            continue
        if has_anchor_ancestor(index):
            continue
        origin = worlds[index][:3, 3]
        ranked = sorted(anchors, key=lambda bone: float(np.linalg.norm(worlds[bone][:3, 3] - origin)))
        chosen = ranked[0]
        distance = float(np.linalg.norm(worlds[chosen][:3, 3] - origin))
        head = next((bone for bone in anchors if doc["nodes"][bone]["name"] == "Head"), None)
        chosen_name = doc["nodes"][chosen]["name"]
        # A neck joint can sit closer to a horn than the head pivot does. Head items should still follow Head.
        if head is not None and chosen_name.startswith(("Neck", "neck_")):
            head_distance = float(np.linalg.norm(worlds[head][:3, 3] - origin))
            if head_distance <= distance + 0.08:
                chosen = head
                distance = head_distance
        # Bone pivots are not always where the mesh sits. The mesh origin is the check.
        if distance > 0.45 and len(ranked) > 1:
            log(f"  {node['name']} is {distance:.3f} from {doc['nodes'][chosen]['name']}; still the nearest animated bone")
        world = worlds[index]
        detach(doc, index)
        doc["nodes"][chosen].setdefault("children", []).append(index)
        parent_world = world_matrices(doc)[chosen]
        write_local(node, np.linalg.inv(parent_world) @ world)
        log(f"  parented {node['name']} to {doc['nodes'][chosen]['name']} ({distance:.3f})")
        moved += 1
        parents = parents_of(doc)
        worlds = world_matrices(doc)
    log(f"Parented {moved} loose accessory meshes")


def weighted_nodes(gltf: Gltf) -> set[int]:
    doc = gltf.doc
    skin = doc["skins"][0]
    used = set()
    seen = set()
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim.get("attributes", {})
            if "JOINTS_0" not in attrs or attrs["JOINTS_0"] in seen:
                continue
            seen.add(attrs["JOINTS_0"])
            joints = gltf.accessor(attrs["JOINTS_0"]).astype(int)
            weights = gltf.accessor(attrs["WEIGHTS_0"])
            for vertex in range(len(joints)):
                for influence in range(4):
                    if weights[vertex, influence] > 1e-6:
                        used.add(skin["joints"][int(joints[vertex, influence])])
    return used


def prune_unused(gltf: Gltf) -> None:
    doc = gltf.doc
    keep_names = set(BODY_RENAMES.values()) | set(finger_renames().values())
    keep_names.update({"LeftLittleDistal", "RightLittleDistal", "Jaw", "LeftEye", "RightEye", "EyebrowLeft", "EyebrowRight", "EyebrowWrinkle", "EyelashLeft", "EyelashRight"})
    keep = set()
    reachable = reachable_nodes(doc)
    for index, node in enumerate(doc["nodes"]):
        if index not in reachable:
            continue
        name = node["name"]
        if node.get("mesh") is not None or name in keep_names or name.startswith(("mouth_", "brow_", "jaw_", "eyelid_")) or is_anchor_bone(name):
            keep.add(index)
    keep.update(weighted_nodes(gltf))
    parents = parents_of(doc)
    for index in list(keep):
        current = parents.get(index)
        while current is not None and current not in keep:
            keep.add(current)
            current = parents.get(current)

    removed = {index for index in range(len(doc["nodes"])) if index not in keep}
    for index in removed:
        detach(doc, index)
    drop_animation_nodes(doc, removed)

    skin = doc["skins"][0]
    old_ibm = gltf.accessor(skin["inverseBindMatrices"]).reshape(-1, 16)
    keep_slots = [slot for slot, node in enumerate(skin["joints"]) if node in keep]
    slot_remap = {old: new for new, old in enumerate(keep_slots)}
    skin["joints"] = [skin["joints"][slot] for slot in keep_slots]
    skin["inverseBindMatrices"] = gltf.append_accessor(np.asarray([old_ibm[slot] for slot in keep_slots], dtype=np.float32), 5126, "MAT4")

    rewritten = set()
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim.get("attributes", {})
            if "JOINTS_0" not in attrs or attrs["JOINTS_0"] in rewritten:
                continue
            old_joints = attrs["JOINTS_0"]
            rewritten.add(old_joints)
            joint_data = gltf.accessor(old_joints).astype(np.int32)
            weight_data = gltf.accessor(attrs["WEIGHTS_0"])
            for vertex in range(len(joint_data)):
                for influence in range(4):
                    if weight_data[vertex, influence] <= 1e-8:
                        joint_data[vertex, influence] = 0
                        continue
                    slot = int(joint_data[vertex, influence])
                    if slot not in slot_remap:
                        raise RuntimeError(f"Kept mesh is weighted to a removed joint {slot}")
                    joint_data[vertex, influence] = slot_remap[slot]
            new_joints = gltf.append_accessor(joint_data.astype(np.uint16), 5123, "VEC4")
            rewritten.add(new_joints)
            # Merged primitives share one joints accessor. Point every user at the remapped copy.
            for other in doc["meshes"]:
                for other_prim in other["primitives"]:
                    other_attrs = other_prim.get("attributes", {})
                    if other_attrs.get("JOINTS_0") == old_joints:
                        other_attrs["JOINTS_0"] = new_joints
    log(f"Removed {len(removed)} unused bones and sockets; {len(keep)} nodes remain")


def sample_animation_worlds(gltf: Gltf) -> list[dict]:
    """World matrices for every node at every animation key, before the hierarchy changes."""
    doc = gltf.doc
    sampled = []
    for anim in doc.get("animations", []):
        times = gltf.accessor(anim["samplers"][0]["input"])
        tracks = {}
        for channel in anim["channels"]:
            sampler = anim["samplers"][channel["sampler"]]
            tracks.setdefault(channel["target"]["node"], {})[channel["target"]["path"]] = gltf.accessor(sampler["output"])
        frames = []
        for frame, time in enumerate(times):
            nodes_local = []
            for index, node in enumerate(doc["nodes"]):
                posed = dict(node)
                track = tracks.get(index, {})
                if "translation" in track:
                    posed["translation"] = track["translation"][frame].tolist()
                if "rotation" in track:
                    posed["rotation"] = track["rotation"][frame].tolist()
                if "scale" in track:
                    posed["scale"] = track["scale"][frame].tolist()
                nodes_local.append(posed)
            worlds = {}
            parents = parents_of(doc)

            def world(index, posed_nodes=nodes_local, parent_map=parents, cache=worlds):
                if index in cache:
                    return cache[index]
                matrix = local_matrix(posed_nodes[index])
                parent = parent_map.get(index)
                if parent is not None:
                    matrix = world(parent) @ matrix
                cache[index] = matrix
                return matrix

            frames.append({index: world(index) for index in range(len(doc["nodes"]))})
        sampled.append({"name": anim["name"], "times": times, "frames": frames})
    return sampled


def rebake_animations(gltf: Gltf, sampled: list[dict]) -> None:
    doc = gltf.doc
    parents = parents_of(doc)
    reachable = set()

    def walk(index):
        reachable.add(index)
        for child in doc["nodes"][index].get("children") or []:
            walk(child)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root)
    rebuilt = []
    for anim in sampled:
        times = np.asarray(anim["times"], dtype=np.float32)
        time_acc = gltf.append_accessor(times, 5126, "SCALAR")
        samplers = []
        channels = []
        nodes_to_key = set()
        for frame in anim["frames"]:
            nodes_to_key.update(index for index in frame if index in reachable)
        for index in sorted(nodes_to_key):
            # Accessories keep a fixed local transform and follow the bone they are parented to.
            # Rebaking their old world pose would key the mesh itself and multiply FBX takes.
            if doc["nodes"][index].get("mesh") is not None:
                continue
            translations = []
            rotations = []
            scales = []
            for frame in anim["frames"]:
                world = frame.get(index)
                if world is None:
                    world = world_matrices(doc)[index]
                parent = parents.get(index)
                local = world if parent is None else np.linalg.inv(frame.get(parent, world_matrices(doc)[parent])) @ world
                rotation, scale = rotation_scale(local)
                translations.append(local[:3, 3])
                rotations.append(rotation)
                scales.append(scale)
            trans = np.asarray(translations, dtype=np.float32)
            rots = np.asarray(rotations, dtype=np.float32)
            scs = np.asarray(scales, dtype=np.float32)
            rest_t = np.asarray(doc["nodes"][index].get("translation", [0, 0, 0]), dtype=np.float32)
            rest_r = np.asarray(doc["nodes"][index].get("rotation", [0, 0, 0, 1]), dtype=np.float32)
            rest_s = np.asarray(doc["nodes"][index].get("scale", [1, 1, 1]), dtype=np.float32)
            if np.max(np.abs(trans - rest_t)) > 1e-5:
                samplers.append({"input": time_acc, "output": gltf.append_accessor(trans, 5126, "VEC3"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": index, "path": "translation"}})
            if np.max(np.abs(rots - rest_r)) > 1e-5 and np.max(np.abs(rots + rest_r)) > 1e-5:
                samplers.append({"input": time_acc, "output": gltf.append_accessor(rots, 5126, "VEC4"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": index, "path": "rotation"}})
            if np.max(np.abs(scs - rest_s)) > 1e-5:
                samplers.append({"input": time_acc, "output": gltf.append_accessor(scs, 5126, "VEC3"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": index, "path": "scale"}})
        rebuilt.append({"name": anim["name"], "samplers": samplers, "channels": channels})
    doc["animations"] = rebuilt
    log(f"Rebaked {len(rebuilt)} animations onto the prepared hierarchy")


def merge_weights_to(gltf: Gltf, source_nodes: set[int], target_node: int) -> None:
    doc = gltf.doc
    skin = doc["skins"][0]
    if target_node not in skin["joints"]:
        skin["joints"].append(target_node)
        worlds = world_matrices(doc)
        ibm = gltf.accessor(skin["inverseBindMatrices"]).reshape(-1, 16)
        rows = [ibm[i] for i in range(len(skin["joints"]) - 1)]
        rows.append(np.linalg.inv(worlds[target_node]).T.reshape(16))
        skin["inverseBindMatrices"] = gltf.append_accessor(np.asarray(rows, dtype=np.float32), 5126, "MAT4")
    target_slot = skin["joints"].index(target_node)
    source_slots = {slot for slot, node in enumerate(skin["joints"]) if node in source_nodes}
    rewritten = set()
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim.get("attributes", {})
            if "JOINTS_0" not in attrs or attrs["JOINTS_0"] in rewritten:
                continue
            rewritten.add(attrs["JOINTS_0"])
            joint_data = gltf.accessor(attrs["JOINTS_0"]).astype(np.int32)
            weight_data = gltf.accessor(attrs["WEIGHTS_0"]).astype(np.float32)
            changed = False
            for vertex in range(len(joint_data)):
                merged = {}
                touched = False
                for influence in range(4):
                    weight = float(weight_data[vertex, influence])
                    if weight <= 1e-8:
                        continue
                    slot = int(joint_data[vertex, influence])
                    if slot in source_slots:
                        slot = target_slot
                        touched = True
                    merged[slot] = merged.get(slot, 0.0) + weight
                if not touched:
                    continue
                ranked = sorted(merged.items(), key=lambda item: item[1], reverse=True)[:4]
                total = sum(weight for _, weight in ranked) or 1.0
                joint_data[vertex] = 0
                weight_data[vertex] = 0
                for influence, (slot, weight) in enumerate(ranked):
                    joint_data[vertex, influence] = slot
                    weight_data[vertex, influence] = weight / total
                changed = True
            if changed:
                prim["attributes"]["JOINTS_0"] = gltf.append_accessor(joint_data.astype(np.uint16), 5123, "VEC4")
                prim["attributes"]["WEIGHTS_0"] = gltf.append_accessor(weight_data.astype(np.float32), 5126, "VEC4")


def bones_between(doc: dict, start: int, end: int) -> list[int]:
    """Bones strictly between start and end, walking down from start."""
    found = []
    current = start
    guard = 0
    while guard < 32:
        guard += 1
        children = [child for child in doc["nodes"][current].get("children") or [] if doc["nodes"][child].get("mesh") is None]
        nxt = None
        for child in children:
            # Follow the chain that eventually reaches end.
            stack = [child]
            seen = set()
            reaches = False
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                if node == end:
                    reaches = True
                    break
                stack.extend(doc["nodes"][node].get("children") or [])
            if reaches:
                nxt = child
                break
        if nxt is None or nxt == end:
            break
        found.append(nxt)
        current = nxt
    return found


def make_first_child(doc: dict, parent: int, child: int) -> None:
    # VRChat IK reads the first child of UpperArm, LowerArm, UpperLeg, and LowerLeg.
    children = doc["nodes"][parent].setdefault("children", [])
    if child in children:
        children.remove(child)
    children.insert(0, child)


def reparent_keep_world(doc: dict, node: int, new_parent: int) -> None:
    worlds = world_matrices(doc)
    world = worlds[node]
    detach(doc, node)
    doc["nodes"][new_parent].setdefault("children", []).append(node)
    parent_world = world_matrices(doc)[new_parent]
    write_local(doc["nodes"][node], np.linalg.inv(parent_world) @ world)


def set_world_keep_children(doc: dict, node: int, new_world: np.ndarray) -> None:
    worlds = world_matrices(doc)
    children = list(doc["nodes"][node].get("children") or [])
    child_worlds = {child: worlds[child].copy() for child in children}
    parent = parents_of(doc).get(node)
    local = new_world if parent is None else np.linalg.inv(worlds[parent]) @ new_world
    write_local(doc["nodes"][node], local)
    actual = world_matrices(doc)[node]
    for child, child_world in child_worlds.items():
        write_local(doc["nodes"][child], np.linalg.inv(actual) @ child_world)


def reorient_samples(sampled: list[dict], node: int, old_world: np.ndarray, new_world: np.ndarray) -> None:
    fix = new_world[:3, :3] @ np.linalg.inv(old_world[:3, :3])
    for anim in sampled:
        for frame in anim["frames"]:
            if node not in frame:
                continue
            world = frame[node].copy()
            world[:3, :3] = fix @ world[:3, :3]
            frame[node] = world


def merge_spine_bones(gltf: Gltf) -> None:
    """Keep Hips, Spine, Chest, and UpperChest. Merge any extra spine bone into the mapped bone before it."""
    doc = gltf.doc
    by_name = node_index(doc)
    mapped = [by_name[name] for name in ("Hips", "Spine", "Chest", "UpperChest")]
    remove = set()
    for start, end in zip(mapped, mapped[1:]):
        extras = bones_between(doc, start, end)
        if not extras:
            continue
        merge_weights_to(gltf, set(extras), start)
        reparent_keep_world(doc, end, start)
        for bone in extras:
            for child in list(doc["nodes"][bone].get("children") or []):
                if child in extras or child == end:
                    continue
                reparent_keep_world(doc, child, start)
            remove.add(bone)
    for index in sorted(remove):
        detach(doc, index)
    if remove:
        log(f"Merged {len(remove)} extra spine bones into the mapped spine")


def merge_neck_bones(gltf: Gltf) -> None:
    """Keep Neck and Head. Merge the extra neck bones into Neck so Unity maps the Neck slot to Neck."""
    doc = gltf.doc
    by_name = node_index(doc)
    neck = by_name.get("Neck")
    head = by_name.get("Head")
    if neck is None or head is None:
        return
    extras = bones_between(doc, neck, head)
    if not extras:
        return
    merge_weights_to(gltf, set(extras), neck)
    reparent_keep_world(doc, head, neck)
    for bone in extras:
        for child in list(doc["nodes"][bone].get("children") or []):
            if child in extras or child == head:
                continue
            reparent_keep_world(doc, child, neck)
        detach(doc, bone)
    log(f"Merged {len(extras)} extra neck bones into Neck")


def _mesh_node(doc: dict, mesh_index: int) -> int | None:
    reachable = reachable_nodes(doc)
    for index in reachable:
        if doc["nodes"][index].get("mesh") == mesh_index:
            return index
    return None


def _shape_sort_key(name: str):
    """Moods stay together. Mouth open and blinks sit just above the visemes."""
    if name == "yawn":
        return (0, name)
    if name.startswith("mood_"):
        return (1, name)
    if name == "mouth_open":
        return (2, name)
    blinks = {"blink": 0, "blink_left": 1, "blink_right": 2}
    if name in blinks:
        return (3, blinks[name])
    visemes = [
        "vrc.v_sil", "vrc.v_pp", "vrc.v_ff", "vrc.v_th", "vrc.v_dd", "vrc.v_kk", "vrc.v_ch",
        "vrc.v_ss", "vrc.v_nn", "vrc.v_rr", "vrc.v_aa", "vrc.v_e", "vrc.v_ih", "vrc.v_oh", "vrc.v_ou",
    ]
    if name in visemes:
        return (4, visemes.index(name))
    return (5, name)


def reparent_eyelids_to_head(gltf: Gltf) -> None:
    """Eye look rotates the eye bones. The lids stay on the head so that look does not drag them."""
    doc = gltf.doc
    by_name = node_index(doc)
    head = by_name.get("Head")
    if head is None:
        return
    moved = 0
    for index, node in enumerate(list(doc["nodes"])):
        name = node["name"]
        if name.startswith("eyelid_a_") and name.endswith("_bnd_jnt"):
            reparent_keep_world(doc, index, head)
            moved += 1
    log(f"Parented {moved} eyelid roots to Head")


def group_eyelash_bones(gltf: Gltf, sampled: list[dict]) -> None:
    """Keep the card-lash targets, grouped under the head the same way as the eyebrows."""
    doc = gltf.doc
    by_name = node_index(doc)
    worlds = world_matrices(doc)
    head = by_name.get("Head")
    groups = {
        "L": ("LeftEye", "EyelashLeft", {
            "EyelashTargetLeftEdge": "EyelashLeftEdge",
            "EyelashTargetLeftBottom": "EyelashLeftBottom",
        }),
        "R": ("RightEye", "EyelashRight", {
            "EyelashTargetRightEdge": "EyelashRightEdge",
            "EyelashTargetRightBottom": "EyelashRightBottom",
        }),
    }
    if head is None:
        return
    for side, (eye_name, group_name, renames) in groups.items():
        eye = by_name.get(eye_name)
        if eye is None or group_name in by_name:
            continue
        targets = [by_name[name] for name in renames if name in by_name]
        if not targets:
            continue
        local = np.linalg.inv(worlds[head]) @ worlds[eye]
        group = add_child(doc, head, group_name, local[:3, 3])
        write_local(doc["nodes"][group], local)
        # The group stays on the head. Each target keeps the world pose the eyelid gives it.
        group_world = world_matrices(doc)[group]
        for anim in sampled:
            for frame in anim["frames"]:
                if head in frame:
                    frame[group] = frame[head] @ local
        for old_name, new_name in renames.items():
            node = by_name.get(old_name)
            if node is None:
                continue
            doc["nodes"][node]["name"] = new_name
            reparent_keep_world(doc, node, group)
        by_name = node_index(doc)
        worlds = world_matrices(doc)
    log("Grouped the eyelash targets under EyelashLeft and EyelashRight")


def merge_head_meshes(gltf: Gltf) -> None:
    """Combine the face and horn meshes into one skinned mesh."""
    doc = gltf.doc
    face_names = []
    for index in sorted(reachable_nodes(doc)):
        node = doc["nodes"][index]
        if node.get("mesh") is None:
            continue
        name = node["name"]
        lowered = name.lower()
        face = any(token in lowered for token in ("head_1_geo", "head_1_geometry_eye", "teeth", "tongue", "eyelash", "horn"))
        if face:
            face_names.append(index)
    if len(face_names) < 2:
        return

    skin = doc["skins"][0]
    head_node = node_index(doc)["Head"]
    if head_node not in skin["joints"]:
        skin["joints"].append(head_node)
        # Inverse bind matrices are rebuilt later by bake_scales only when a scale changes.
        # Append a placeholder; the merged mesh uses the existing joint order.
        ibm = gltf.accessor(skin["inverseBindMatrices"]).reshape(-1, 16)
        worlds = world_matrices(doc)
        extra = np.linalg.inv(worlds[head_node]).T.reshape(1, 16)
        skin["inverseBindMatrices"] = gltf.append_accessor(np.vstack([ibm, extra]).astype(np.float32), 5126, "MAT4")
    head_slot = skin["joints"].index(head_node)

    shape_names = []
    for index in face_names:
        mesh = doc["meshes"][doc["nodes"][index]["mesh"]]
        for name in mesh.get("extras", {}).get("targetNames") or []:
            if name not in shape_names:
                shape_names.append(name)
    shape_names.sort(key=_shape_sort_key)

    positions = []
    normals = []
    uvs = []
    joints = []
    weights = []
    shape_pos = {name: [] for name in shape_names}
    shape_nrm = {name: [] for name in shape_names}
    primitives = []
    vertex_base = 0
    worlds = world_matrices(doc)

    for index in face_names:
        node = doc["nodes"][index]
        mesh = doc["meshes"][node["mesh"]]
        world = worlds[index]
        normal_matrix = np.linalg.inv(world[:3, :3]).T
        names = mesh.get("extras", {}).get("targetNames") or []
        for prim in mesh["primitives"]:
            pos = gltf.accessor(prim["attributes"]["POSITION"]).astype(np.float32)
            nrm = gltf.accessor(prim["attributes"]["NORMAL"]).astype(np.float32) if "NORMAL" in prim["attributes"] else np.zeros_like(pos)
            uv = gltf.accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in prim["attributes"] else np.zeros((len(pos), 2), np.float32)
            homo = np.concatenate([pos, np.ones((len(pos), 1), np.float32)], axis=1)
            pos_w = (homo @ world.T)[:, :3]
            nrm_w = nrm @ normal_matrix.T
            lengths = np.linalg.norm(nrm_w, axis=1, keepdims=True)
            lengths[lengths == 0] = 1
            nrm_w = nrm_w / lengths
            if node.get("skin") is not None:
                joint = gltf.accessor(prim["attributes"]["JOINTS_0"]).astype(np.uint16)
                weight = gltf.accessor(prim["attributes"]["WEIGHTS_0"]).astype(np.float32)
            else:
                joint = np.zeros((len(pos), 4), np.uint16)
                weight = np.zeros((len(pos), 4), np.float32)
                joint[:, 0] = head_slot
                weight[:, 0] = 1
            positions.append(pos_w.astype(np.float32))
            normals.append(nrm_w.astype(np.float32))
            uvs.append(uv)
            joints.append(joint)
            weights.append(weight)
            targets = prim.get("targets") or []
            for shape_name in shape_names:
                if shape_name in names and names.index(shape_name) < len(targets):
                    target = targets[names.index(shape_name)]
                    delta = gltf.accessor(target["POSITION"]).astype(np.float32) if "POSITION" in target else np.zeros_like(pos)
                    delta_w = delta @ world[:3, :3].T
                    if "NORMAL" in target:
                        nd = gltf.accessor(target["NORMAL"]).astype(np.float32) @ normal_matrix.T
                    else:
                        nd = np.zeros_like(pos)
                else:
                    delta_w = np.zeros_like(pos)
                    nd = np.zeros_like(pos)
                shape_pos[shape_name].append(delta_w.astype(np.float32))
                shape_nrm[shape_name].append(nd.astype(np.float32))
            indices = gltf.accessor(prim["indices"]).astype(np.uint32).reshape(-1) + vertex_base
            primitives.append({"indices": indices, "material": prim.get("material")})
            vertex_base += len(pos)

    pos = np.concatenate(positions)
    nrm = np.concatenate(normals)
    uv = np.concatenate(uvs)
    joint = np.concatenate(joints)
    weight = np.concatenate(weights)
    index_dtype = np.uint16 if len(pos) < 65535 else np.uint32
    index_component = 5123 if index_dtype == np.uint16 else 5125
    merged_prims = []
    for prim in primitives:
        merged_prims.append({
            "attributes": {},
            "indices": gltf.append_accessor(prim["indices"].astype(index_dtype), index_component, "SCALAR"),
            "material": prim["material"],
        })
    attributes = {
        "POSITION": gltf.append_accessor(pos, 5126, "VEC3"),
        "NORMAL": gltf.append_accessor(nrm, 5126, "VEC3"),
        "TEXCOORD_0": gltf.append_accessor(uv, 5126, "VEC2"),
        "JOINTS_0": gltf.append_accessor(joint, 5123, "VEC4"),
        "WEIGHTS_0": gltf.append_accessor(weight, 5126, "VEC4"),
    }
    targets = []
    for shape_name in shape_names:
        targets.append({
            "POSITION": gltf.append_accessor(np.concatenate(shape_pos[shape_name]), 5126, "VEC3"),
            "NORMAL": gltf.append_accessor(np.concatenate(shape_nrm[shape_name]), 5126, "VEC3"),
        })
    for prim in merged_prims:
        prim["attributes"] = dict(attributes)
        if targets:
            prim["targets"] = targets
    mesh_index = len(doc["meshes"])
    merged = {"name": "Head", "primitives": merged_prims}
    if shape_names:
        merged["extras"] = {"targetNames": shape_names}
        merged["weights"] = [0.0] * len(shape_names)
    doc["meshes"].append(merged)

    keep = face_names[0]
    # Unity Humanoid requires the Head bone name to be unique, so the mesh object cannot also be Head.
    doc["nodes"][keep]["name"] = "HeadMesh"
    doc["nodes"][keep]["mesh"] = mesh_index
    doc["nodes"][keep]["skin"] = 0
    for key in ("translation", "rotation", "scale"):
        doc["nodes"][keep].pop(key, None)
    # Put the merged face under the armature, like the other skinned meshes.
    armature = node_index(doc)["Armature"]
    detach(doc, keep)
    doc["nodes"][armature].setdefault("children", []).append(keep)
    for index in face_names[1:]:
        detach(doc, index)
    log(f"Merged {len(face_names)} head meshes into HeadMesh")


def orient_like(world: np.ndarray, basis_world: np.ndarray) -> np.ndarray:
    oriented = world.copy()
    scale = [float(np.linalg.norm(world[:3, i])) or 1.0 for i in range(3)]
    basis = basis_world[:3, :3].copy()
    for i in range(3):
        length = float(np.linalg.norm(basis[:, i])) or 1.0
        basis[:, i] = basis[:, i] / length * scale[i]
    oriented[:3, :3] = basis
    return oriented


def reorient_eyes_and_wings(gltf: Gltf, sampled: list[dict]) -> None:
    doc = gltf.doc
    by_name = node_index(doc)
    worlds = world_matrices(doc)
    head = worlds[by_name["Head"]]
    for name in ("LeftEye", "RightEye", "LeftEyeLid", "LeftEyeLidLower", "RightEyeLid", "RightEyeLidLower"):
        node = by_name.get(name)
        if node is None:
            continue
        old = worlds[node]
        # The source eye bones face sideways. Unity eye look expects them to face forward with the head.
        new = orient_like(old, head)
        reorient_samples(sampled, node, old, new)
        set_world_keep_children(doc, node, new)
    worlds = world_matrices(doc)
    # Wing bones point toward the front. Turn them around so the bone follows the wings.
    turn = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    reachable = reachable_nodes(doc)
    wing_nodes = []
    for index in reachable:
        node = doc["nodes"][index]
        if node.get("mesh") is not None:
            continue
        name = node["name"]
        if name == "Wings" or "Wing" in name or name.startswith(("Halloween_BatWings", "Halloween_BirdWings")):
            wing_nodes.append(index)
    # Parents first, so a child reorient sees the parent already turned.
    wing_nodes.sort(key=lambda index: 0 if parents_of(doc).get(index) not in wing_nodes else 1)
    for node in wing_nodes:
        old = world_matrices(doc)[node]
        new = old.copy()
        new[:3, :3] = turn @ old[:3, :3]
        reorient_samples(sampled, node, old, new)
        set_world_keep_children(doc, node, new)
    log("Aligned the eye bones with the head and turned the wing bones toward the wings")


def joint_angle(a: np.ndarray, joint: np.ndarray, c: np.ndarray) -> float:
    incoming = a - joint
    outgoing = c - joint
    incoming /= np.linalg.norm(incoming) or 1.0
    outgoing /= np.linalg.norm(outgoing) or 1.0
    return float(np.degrees(np.arccos(np.clip(np.dot(incoming, outgoing), -1.0, 1.0))))


def move_bone_keep_pose(sampled: list[dict], node: int, old_world: np.ndarray, new_world: np.ndarray) -> None:
    """Keep the new pivot fixed in the bone, including on every sampled animation frame."""
    local = np.linalg.inv(old_world) @ np.array([new_world[0, 3], new_world[1, 3], new_world[2, 3], 1.0])
    for anim in sampled:
        for frame in anim["frames"]:
            if node not in frame:
                continue
            moved = frame[node].copy()
            moved[:3, 3] = (moved @ local)[:3]
            frame[node] = moved


def open_hip_joints(gltf: Gltf, sampled: list[dict]) -> None:
    """This character's hip runs sideways and then down. Slide the thigh onto the hip-to-knee line so the joint is a V."""
    doc = gltf.doc
    by_name = node_index(doc)
    worlds = world_matrices(doc)
    hips = worlds[by_name["Hips"]][:3, 3]
    for label in ("Left", "Right"):
        thigh_index = by_name[f"{label}UpperLeg"]
        knee = worlds[by_name[f"{label}LowerLeg"]][:3, 3]
        thigh = worlds[thigh_index]
        thigh_pos = thigh[:3, 3]
        before = joint_angle(hips, thigh_pos, knee)
        if before >= 160.0:
            log(f"{label} hip joint is {before:.1f} degrees")
            continue
        thigh_length = float(np.linalg.norm(knee - thigh_pos))
        span = hips - knee
        span_length = float(np.linalg.norm(span))
        if thigh_length < 1e-4 or span_length < 1e-4:
            continue
        # Keep the knee and the thigh length. The new pivot sits on the line from the knee through the hips.
        new_pos = knee + span / span_length * thigh_length
        if float(np.linalg.norm(new_pos - hips)) < 0.02:
            log(f"{label} hip joint stays at {before:.1f} degrees; the hip and knee are too close")
            continue
        new_world = thigh.copy()
        new_world[:3, 3] = new_pos
        move_bone_keep_pose(sampled, thigh_index, thigh, new_world)
        set_world_keep_children(doc, thigh_index, new_world)
        after = joint_angle(hips, new_pos, knee)
        log(f"Opened {label} hip joint from {before:.1f} to {after:.1f} degrees")
        worlds = world_matrices(doc)


def merge_limb_bones(gltf: Gltf, sampled: list[dict]) -> None:
    doc = gltf.doc
    by_name = node_index(doc)
    remove = set()
    for side, label in (("L", "Left"), ("R", "Right")):
        upper_arm = by_name[f"{label}UpperArm"]
        lower_arm = by_name[f"{label}LowerArm"]
        hand = by_name[f"{label}Hand"]
        upper_mid = bones_between(doc, upper_arm, lower_arm)
        # The last forearm bone sits where a wrist would. VRChat needs Hand as the first child of LowerArm.
        lower_mid = bones_between(doc, lower_arm, hand)
        if upper_mid:
            merge_weights_to(gltf, set(upper_mid), upper_arm)
        if lower_mid:
            merge_weights_to(gltf, set(lower_mid), lower_arm)
        reparent_keep_world(doc, lower_arm, upper_arm)
        reparent_keep_world(doc, hand, lower_arm)
        # Accessories such as the bracelet sit on a merged forearm bone.
        for bone in upper_mid + lower_mid:
            for child in list(doc["nodes"][bone].get("children") or []):
                if child in upper_mid or child in lower_mid or child in (lower_arm, hand):
                    continue
                target = upper_arm if bone in upper_mid else lower_arm
                reparent_keep_world(doc, child, target)
            remove.add(bone)
        make_first_child(doc, upper_arm, lower_arm)
        make_first_child(doc, lower_arm, hand)

        upper_leg = by_name[f"{label}UpperLeg"]
        lower_leg = by_name[f"{label}LowerLeg"]
        foot = by_name[f"{label}Foot"]
        leg_mid_upper = bones_between(doc, upper_leg, lower_leg)
        leg_mid_lower = bones_between(doc, lower_leg, foot)
        if leg_mid_upper:
            merge_weights_to(gltf, set(leg_mid_upper), upper_leg)
        # The last lower-leg bone is tied to the foot.
        end_name = f"leg_{side}0_end_jnt"
        end_bone = by_name.get(end_name)
        if end_bone is not None:
            merge_weights_to(gltf, {end_bone}, foot)
            leg_mid_lower = [bone for bone in leg_mid_lower if bone != end_bone]
        if leg_mid_lower:
            merge_weights_to(gltf, set(leg_mid_lower), lower_leg)
        reparent_keep_world(doc, lower_leg, upper_leg)
        reparent_keep_world(doc, foot, lower_leg)
        # Start the foot bone where the last lower-leg bone started, and keep that pivot in the clips.
        if end_bone is not None:
            foot_world = world_matrices(doc)[foot].copy()
            foot_world[:3, 3] = world_matrices(doc)[end_bone][:3, 3]
            set_world_keep_children(doc, foot, foot_world)
            for anim in sampled:
                for frame in anim["frames"]:
                    moved = frame[foot].copy()
                    moved[:3, 3] = frame[end_bone][:3, 3]
                    frame[foot] = moved
        for bone in leg_mid_upper + leg_mid_lower + ([end_bone] if end_bone is not None else []):
            for child in list(doc["nodes"][bone].get("children") or []):
                if child == foot or child in leg_mid_upper or child in leg_mid_lower or child == end_bone:
                    continue
                reparent_keep_world(doc, child, lower_leg if bone != end_bone else foot)
            remove.add(bone)
        make_first_child(doc, upper_leg, lower_leg)
        make_first_child(doc, lower_leg, foot)
    for index in sorted(remove):
        detach(doc, index)
    log(f"Merged {len(remove)} limb twist bones into the upper and lower limbs")


def scale_accessor(gltf: Gltf, index: int, factors, divide: bool = False) -> int:
    values = gltf.accessor(index).astype(np.float32)
    factors = np.asarray(factors, dtype=np.float32)
    if divide:
        values = values / factors
    else:
        values = values * factors
    kind = gltf.doc["accessors"][index]["type"]
    return gltf.append_accessor(values, 5126, kind)


def bake_mesh_scale(gltf: Gltf, mesh_index: int, scale) -> None:
    mesh = gltf.doc["meshes"][mesh_index]
    scale_v = np.asarray(scale, dtype=np.float32)
    safe = np.asarray([c if abs(c) > 1e-8 else 1.0 for c in scale], dtype=np.float32)
    flip = scale[0] * scale[1] * scale[2] < 0
    for prim in mesh["primitives"]:
        pos = gltf.accessor(prim["attributes"]["POSITION"]).astype(np.float32)
        prim["attributes"]["POSITION"] = gltf.append_accessor(pos * scale_v, 5126, "VEC3")
        if "NORMAL" in prim["attributes"]:
            normal = gltf.accessor(prim["attributes"]["NORMAL"]).astype(np.float32) / safe
            lengths = np.linalg.norm(normal, axis=1, keepdims=True)
            lengths[lengths == 0] = 1
            prim["attributes"]["NORMAL"] = gltf.append_accessor((normal / lengths).astype(np.float32), 5126, "VEC3")
        for target in prim.get("targets") or []:
            if "POSITION" in target:
                delta = gltf.accessor(target["POSITION"]).astype(np.float32)
                target["POSITION"] = gltf.append_accessor(delta * scale_v, 5126, "VEC3")
        if flip and "indices" in prim:
            component = gltf.doc["accessors"][prim["indices"]]["componentType"]
            indices = gltf.accessor(prim["indices"]).astype(np.uint32).reshape(-1, 3)
            indices = indices[:, [0, 2, 1]].reshape(-1)
            dtype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[component]
            prim["indices"] = gltf.append_accessor(indices.astype(dtype), component, "SCALAR")


def bake_scales(gltf: Gltf) -> None:
    """Push rest scale into children and mesh vertices so every node is scale 1."""
    doc = gltf.doc
    order = []

    def walk(index):
        order.append(index)
        for child in list(doc["nodes"][index].get("children") or []):
            walk(child)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root)
    baked = 0
    for index in order:
        node = doc["nodes"][index]
        scale = [float(c) for c in node.get("scale", [1, 1, 1])]
        if all(abs(c - 1.0) < 1e-5 for c in scale):
            continue
        baked += 1
        for child in node.get("children") or []:
            child_node = doc["nodes"][child]
            translation = child_node.get("translation", [0, 0, 0])
            child_node["translation"] = [translation[i] * scale[i] for i in range(3)]
            child_scale = child_node.get("scale", [1, 1, 1])
            child_node["scale"] = [child_scale[i] * scale[i] for i in range(3)]
            for anim in doc.get("animations", []):
                for channel in anim["channels"]:
                    if channel["target"]["node"] != child:
                        continue
                    path = channel["target"]["path"]
                    if path not in ("translation", "scale"):
                        continue
                    sampler = anim["samplers"][channel["sampler"]]
                    sampler["output"] = scale_accessor(gltf, sampler["output"], scale)
        if node.get("mesh") is not None and node.get("skin") is None:
            bake_mesh_scale(gltf, node["mesh"], scale)
        # Scale channels are absolute, so the node's own animated scale absorbs the baked rest scale.
        for anim in doc.get("animations", []):
            for channel in anim["channels"]:
                if channel["target"]["node"] == index and channel["target"]["path"] == "scale":
                    sampler = anim["samplers"][channel["sampler"]]
                    sampler["output"] = scale_accessor(gltf, sampler["output"], scale, divide=True)
        node["scale"] = [1.0, 1.0, 1.0]
    skin = doc["skins"][0]
    worlds = world_matrices(doc)
    rows = [np.linalg.inv(worlds[joint]).T.reshape(16) for joint in skin["joints"]]
    skin["inverseBindMatrices"] = gltf.append_accessor(np.asarray(rows, dtype=np.float32), 5126, "MAT4")
    log(f"Baked scale on {baked} nodes")


def compact_unreachable(gltf: Gltf) -> None:
    """Drop detached nodes and unused meshes. Blender imports orphan mesh nodes, which duplicated the face."""
    doc = gltf.doc
    reachable = reachable_nodes(doc)
    order = [index for index in range(len(doc["nodes"])) if index in reachable]
    remap = {old: new for new, old in enumerate(order)}
    nodes = []
    for old in order:
        node = dict(doc["nodes"][old])
        if "children" in node:
            node["children"] = [remap[child] for child in node["children"] if child in remap]
        nodes.append(node)
    used = []
    mesh_remap = {}
    for node in nodes:
        if node.get("mesh") is None:
            continue
        old_mesh = node["mesh"]
        if old_mesh not in mesh_remap:
            mesh_remap[old_mesh] = len(used)
            used.append(doc["meshes"][old_mesh])
        node["mesh"] = mesh_remap[old_mesh]
    doc["nodes"] = nodes
    doc["meshes"] = used
    for scene in doc.get("scenes", []):
        scene["nodes"] = [remap[index] for index in scene.get("nodes", []) if index in remap]
    for skin in doc.get("skins", []):
        skin["joints"] = [remap[joint] for joint in skin["joints"]]
        if skin.get("skeleton") in remap:
            skin["skeleton"] = remap[skin["skeleton"]]
    for anim in doc.get("animations", []):
        for channel in anim["channels"]:
            channel["target"]["node"] = remap[channel["target"]["node"]]
    log(f"Dropped detached nodes; {len(nodes)} nodes and {len(used)} meshes remain")


def uniquify_transform_names(gltf: Gltf) -> None:
    """Unity Apply copies a skeleton pose onto the first transform with that name. A bone and its mesh cannot share a name."""
    doc = gltf.doc
    reachable = reachable_nodes(doc)
    groups = {}
    for index in reachable:
        groups.setdefault(doc["nodes"][index]["name"], []).append(index)
    used = {doc["nodes"][index]["name"] for index in reachable}
    renamed = 0
    for name, indices in groups.items():
        if len(indices) < 2:
            continue
        meshes = [index for index in indices if doc["nodes"][index].get("mesh") is not None]
        keep = meshes[0] if meshes else indices[0]
        for index in indices:
            if index == keep:
                continue
            suffix = "_bone" if doc["nodes"][index].get("mesh") is None else "_mesh"
            candidate = name + suffix
            serial = 2
            while candidate in used:
                candidate = f"{name}{suffix}{serial}"
                serial += 1
            doc["nodes"][index]["name"] = candidate
            used.add(candidate)
            renamed += 1
    if renamed:
        log(f"Renamed {renamed} bones that shared a mesh name")


def rename_tail_bones(doc: dict) -> None:
    """Name the tail from the base outward: Tail00, Tail01, and so on."""
    tails = []
    for index, node in enumerate(doc["nodes"]):
        name = node["name"]
        if name == "tail_C0_hip_jnt":
            tails.append(( -1, index))
        elif name.startswith("tail_C0_") and name.endswith("_jnt"):
            middle = name[len("tail_C0_") : -len("_jnt")]
            if middle.isdigit():
                tails.append((int(middle), index))
    tails.sort()
    for serial, (_, index) in enumerate(tails):
        doc["nodes"][index]["name"] = f"Tail{serial:02d}"
    if tails:
        log(f"Renamed {len(tails)} tail bones")


def _trs_matrix(translation, rotation, scale) -> np.ndarray:
    node = {"translation": translation, "rotation": rotation, "scale": scale}
    return local_matrix(node)


def retarget_keys_to_parent(gltf: Gltf, node: int, group_local: np.ndarray) -> None:
    """Rewrite a bone's animation keys from its current parent into a new child group.

    The group keeps a fixed local transform, so each key is the old local pose with the group transform removed.
    Leaving the old keys in place makes the brow jump as soon as a clip plays, and the horns weighted to those brows stretch.
    """
    doc = gltf.doc
    inverse = np.linalg.inv(group_local)
    rest_t = doc["nodes"][node].get("translation", [0.0, 0.0, 0.0])
    rest_r = doc["nodes"][node].get("rotation", [0.0, 0.0, 0.0, 1.0])
    rest_s = doc["nodes"][node].get("scale", [1.0, 1.0, 1.0])
    for anim in doc.get("animations", []):
        channels = {channel["target"]["path"]: channel for channel in anim["channels"] if channel["target"]["node"] == node}
        if not channels:
            continue
        paths = [path for path in ("translation", "rotation", "scale") if path in channels]
        times = gltf.accessor(anim["samplers"][channels[paths[0]]["sampler"]]["input"])
        translations = []
        rotations = []
        scales = []
        previous = None
        tracks = {path: gltf.accessor(anim["samplers"][channels[path]["sampler"]]["output"]) for path in paths}
        for frame in range(len(times)):
            translation = tracks["translation"][frame].tolist() if "translation" in tracks else rest_t
            rotation = tracks["rotation"][frame].tolist() if "rotation" in tracks else rest_r
            scale = tracks["scale"][frame].tolist() if "scale" in tracks else rest_s
            local = inverse @ _trs_matrix(translation, rotation, scale)
            quat, local_scale = rotation_scale(local)
            if previous is not None and float(np.dot(previous, quat)) < 0.0:
                quat = [-c for c in quat]
            previous = quat
            translations.append(local[:3, 3])
            rotations.append(quat)
            scales.append(local_scale)
        if "translation" in channels:
            channels["translation"]["sampler"] = _replace_sampler(gltf, anim, channels["translation"]["sampler"], np.asarray(translations, dtype=np.float32), "VEC3")
        if "rotation" in channels:
            channels["rotation"]["sampler"] = _replace_sampler(gltf, anim, channels["rotation"]["sampler"], np.asarray(rotations, dtype=np.float32), "VEC4")
        if "scale" in channels:
            channels["scale"]["sampler"] = _replace_sampler(gltf, anim, channels["scale"]["sampler"], np.asarray(scales, dtype=np.float32), "VEC3")


def _replace_sampler(gltf: Gltf, anim: dict, sampler_index: int, values: np.ndarray, type_str: str) -> int:
    old = anim["samplers"][sampler_index]
    anim["samplers"].append({
        "input": old["input"],
        "output": gltf.append_accessor(values, 5126, type_str),
        "interpolation": old.get("interpolation", "LINEAR"),
    })
    return len(anim["samplers"]) - 1


def group_eyebrow_bones(gltf: Gltf) -> None:
    """Put the brow bones under one control per side, placed on the eye."""
    doc = gltf.doc
    by_name = node_index(doc)
    worlds = world_matrices(doc)
    head = by_name.get("Head")
    if head is None:
        return
    for side, eye_name, group_name in (("L", "LeftEye", "EyebrowLeft"), ("R", "RightEye", "EyebrowRight")):
        eye = by_name.get(eye_name)
        if eye is None or group_name in by_name:
            continue
        brows = [index for index, node in enumerate(doc["nodes"]) if node["name"].startswith("brow_") and node["name"].endswith(f"_{side}_bnd_jnt")]
        if not brows:
            continue
        local = np.linalg.inv(worlds[head]) @ worlds[eye]
        group = add_child(doc, head, group_name, local[:3, 3])
        write_local(doc["nodes"][group], local)
        for brow in brows:
            retarget_keys_to_parent(gltf, brow, local)
            reparent_keep_world(doc, brow, group)
        by_name = node_index(doc)
        worlds = world_matrices(doc)
    wrinkles = [index for index, node in enumerate(doc["nodes"]) if node["name"].startswith("brow_wrink_")]
    if wrinkles and "EyebrowWrinkle" not in by_name:
        # An identity group keeps the wrinkle rest pose and the existing animation keys.
        group = add_child(doc, head, "EyebrowWrinkle", [0.0, 0.0, 0.0])
        for wrinkle in wrinkles:
            reparent_keep_world(doc, wrinkle, group)
    log("Grouped the eyebrow bones under EyebrowLeft, EyebrowRight, and EyebrowWrinkle")


def drop_reference_roots(gltf: Gltf) -> None:
    """global and local are rest offsets. Drop them when nothing is weighted to them and no clip keys them."""
    doc = gltf.doc
    by_name = node_index(doc)
    roots = [by_name[name] for name in ("global_C0_0_jnt", "local_C0_0_jnt") if name in by_name]
    if not roots:
        return
    weighted = weighted_nodes(gltf)
    animated = set()
    for anim in doc.get("animations", []):
        for channel in anim.get("channels", []):
            animated.add(channel["target"]["node"])
    if any(index in weighted or index in animated for index in roots):
        rename = {"global_C0_0_jnt": "Root", "local_C0_0_jnt": "Local"}
        for old, new in rename.items():
            if old in by_name:
                doc["nodes"][by_name[old]]["name"] = new
        log("Kept the animated root bones and renamed them Root and Local")
        return
    hips = by_name.get("Hips")
    armature = by_name.get("Armature")
    if hips is None or armature is None:
        return
    reparent_keep_world(doc, hips, armature)
    for index in roots:
        for child in list(doc["nodes"][index].get("children") or []):
            if child != hips:
                reparent_keep_world(doc, child, armature)
        detach(doc, index)
    log("Removed the unused global and local bones; the armature starts at Hips")


def process(src: Path, dest: Path) -> Path:
    gltf = Gltf(src)
    rename_bones(gltf.doc)
    rename_tail_bones(gltf.doc)
    group_eyebrow_bones(gltf)
    add_little_distal(gltf)
    sampled = sample_animation_worlds(gltf)
    merge_limb_bones(gltf, sampled)
    merge_spine_bones(gltf)
    merge_neck_bones(gltf)
    reparent_accessories(gltf)
    reorient_eyes_and_wings(gltf, sampled)
    reparent_eyelids_to_head(gltf)
    group_eyelash_bones(gltf, sampled)
    open_hip_joints(gltf, sampled)
    merge_head_meshes(gltf)
    add_distal_joints(gltf)
    prune_unused(gltf)
    drop_reference_roots(gltf)
    rebake_animations(gltf, sampled)
    bake_scales(gltf)
    compact_unreachable(gltf)
    uniquify_transform_names(gltf)
    gltf.doc["asset"]["generator"] = "AmberIsleUnityPrep"
    gltf.save(dest)
    return dest


def fbx_script(gltf: str, fbx: str, tex_dir: str) -> str:
    return f"""
import array
import os
import bpy
import numpy as np
if not hasattr(np, "bool"):
    np.bool = np.bool_

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.import_scene.gltf(filepath={gltf!r})
face_mesh = bpy.data.objects.get("HeadMesh")
if face_mesh is not None and face_mesh.type == "MESH":
    face_mesh.data.name = "Head"

# The glTF importer points each bone at its children. That aims the wing bones
# forward, and leaves the eye bones facing up. Unity then corrects those axes
# and the wings swing off the body.
from mathutils import Vector
arm_fix = next(obj for obj in bpy.data.objects if obj.type == 'ARMATURE')
if arm_fix.animation_data:
    for track in arm_fix.animation_data.nla_tracks:
        track.mute = True
fix_bones = [name for name in ('UpperChest', 'LeftEye', 'RightEye', 'Wings', 'Halloween_BatWings4', 'Halloween_BatWings4_bone', 'Hips', 'LeftUpperLeg', 'RightUpperLeg') if name in arm_fix.pose.bones]
animated_fix = set()
for action in bpy.data.actions:
    for fcurve in action.fcurves:
        for name in fix_bones:
            if ('pose.bones["%s"]' % name) in fcurve.data_path:
                animated_fix.add(name)
scene_fix = bpy.context.scene

def reset_fix_pose():
    # Bones with no keys keep the previous action pose unless the rig is cleared.
    arm_fix.animation_data.action = None
    bpy.context.view_layer.objects.active = arm_fix
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.select_all(action='SELECT')
    bpy.ops.pose.transforms_clear()
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()

recorded = []
for action in list(bpy.data.actions):
    arm_fix.animation_data_create()
    reset_fix_pose()
    arm_fix.animation_data.action = action
    frames = list(range(int(action.frame_range[0]), int(action.frame_range[1]) + 1))
    stored = []
    for frame in frames:
        scene_fix.frame_set(frame)
        bpy.context.view_layer.update()
        stored.append({{name: arm_fix.pose.bones[name].matrix.copy() for name in animated_fix}})
    recorded.append((action, frames, stored))
# Capture the rest pose, not whichever animation frame was left active.
reset_fix_pose()
old_rest = {{name: arm_fix.pose.bones[name].matrix.copy() for name in fix_bones}}
mesh_rest = {{obj.name: obj.matrix_world.copy() for obj in bpy.data.objects if obj.parent == arm_fix and obj.parent_type == 'BONE'}}
bpy.ops.object.mode_set(mode='EDIT')
back = Vector((0.0, 1.0, 0.0))
up = Vector((0.0, 0.0, 1.0))
# VRChat reads a zero eye rotation as looking straight only when the eye bones
# share the head axes: Y up and Z forward after the FBX lands in Unity.
head_edit = arm_fix.data.edit_bones.get('Head')
chest_edit = arm_fix.data.edit_bones.get('Chest')
upper_edit = arm_fix.data.edit_bones.get('UpperChest')
if head_edit is not None:
    head_dir = (head_edit.tail - head_edit.head).normalized()
    head_roll = head_edit.z_axis.copy()
    for name in ('LeftEye', 'RightEye'):
        bone = arm_fix.data.edit_bones.get(name)
        if bone is None:
            continue
        bone.tail = bone.head + head_dir * bone.length
        bone.align_roll(head_roll)
if chest_edit is not None and upper_edit is not None:
    chest_dir = (chest_edit.tail - chest_edit.head).normalized()
    upper_edit.tail = upper_edit.head + chest_dir * upper_edit.length
    upper_edit.align_roll(chest_edit.z_axis)
for name in ('Wings', 'Halloween_BatWings4', 'Halloween_BatWings4_bone'):
    bone = arm_fix.data.edit_bones.get(name)
    if bone is None:
        continue
    bone.tail = bone.head + back * bone.length
    bone.align_roll(up)
# VRChat measures the pelvis and thigh rotations. The hip bone has to point up and the thighs down.
# Blender aims those bones from the joint positions, which leaves the hips pointing forward on this rig.
for name, direction in (('Hips', up), ('LeftUpperLeg', -up), ('RightUpperLeg', -up)):
    bone = arm_fix.data.edit_bones.get(name)
    if bone is None:
        continue
    roll = bone.x_axis.copy()
    bone.tail = bone.head + direction * bone.length
    bone.align_roll(roll)
bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.view_layer.update()
for obj in bpy.data.objects:
    if obj.name in mesh_rest:
        obj.matrix_world = mesh_rest[obj.name]
bpy.context.view_layer.update()
new_rest = {{name: arm_fix.pose.bones[name].matrix.copy() for name in fix_bones}}
for action, frames, stored in recorded:
    reset_fix_pose()
    arm_fix.animation_data.action = action
    for fcurve in list(action.fcurves):
        if any(('pose.bones["%s"]' % name) in fcurve.data_path for name in animated_fix):
            action.fcurves.remove(fcurve)
    for frame, poses in zip(frames, stored):
        scene_fix.frame_set(frame)
        for name in ('UpperChest', 'Wings', 'Halloween_BatWings4', 'Halloween_BatWings4_bone', 'LeftEye', 'RightEye', 'Hips', 'LeftUpperLeg', 'RightUpperLeg'):
            if name not in poses:
                continue
            pose_bone = arm_fix.pose.bones[name]
            # Keep the same deformation after the rest axes change.
            pose_bone.matrix = poses[name] @ old_rest[name].inverted() @ new_rest[name]
            bpy.context.view_layer.update()
            pose_bone.keyframe_insert('location', frame=frame)
            pose_bone.keyframe_insert('rotation_quaternion', frame=frame)
            pose_bone.keyframe_insert('scale', frame=frame)
reset_fix_pose()
if arm_fix.animation_data:
    for track in arm_fix.animation_data.nla_tracks:
        track.mute = True
print("reoriented eyes and wings", ",".join(fix_bones))

def sdk_thigh_angle(thigh_name):
    hips = arm_fix.pose.bones["Hips"]
    leg = arm_fix.pose.bones[thigh_name]
    hip_m = (arm_fix.matrix_world @ hips.matrix).to_3x3()
    leg_m = (arm_fix.matrix_world @ leg.matrix).to_3x3()
    hip_local_up = hip_m.inverted() @ up
    leg_dir = leg_m @ hip_local_up
    return up.angle(leg_dir) * 180.0 / 3.141592653589793

print("hip sdk", round(sdk_thigh_angle("LeftUpperLeg"), 2), round(sdk_thigh_angle("RightUpperLeg"), 2))
lower_arm = arm_fix.data.bones.get("LeftLowerArm")
print("LeftLowerArm child0", lower_arm.children[0].name if lower_arm and lower_arm.children else "-")
print("wrist leftovers", sum(1 for bone in arm_fix.data.bones if bone.name in ("LeftWrist", "RightWrist")))

tex_dir = {tex_dir!r}
os.makedirs(tex_dir, exist_ok=True)

def find_image(socket, seen=None):
    if seen is None:
        seen = set()
    if not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node in seen:
        return None
    seen.add(node)
    if node.type == 'TEX_IMAGE' and node.image is not None:
        return node.image
    for inp in node.inputs:
        found = find_image(inp, seen)
        if found is not None:
            return found
    return None

saved = 0
for image in list(bpy.data.images):
    if image.size[0] == 0:
        continue
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in image.name) or "texture"
    dest = os.path.join(tex_dir, safe + ".png")
    image.filepath_raw = dest
    image.file_format = 'PNG'
    image.save()
    saved += 1

for mat in bpy.data.materials:
    if not mat.use_nodes or mat.node_tree is None:
        continue
    bsdf = next((node for node in mat.node_tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        continue
    base = bsdf.inputs.get("Base Color")
    if base is None:
        continue
    image = find_image(base) if base.is_linked else None
    if image is not None and image.size[0] > 0:
        width, height = image.size
        flat = array.array("f", [0.0]) * (width * height * 4)
        image.pixels.foreach_get(flat)
        step = max(1, (width * height) // 2000)
        acc = [0.0, 0.0, 0.0]
        count = 0
        for i in range(0, width * height, step):
            offset = i * 4
            acc[0] += flat[offset]
            acc[1] += flat[offset + 1]
            acc[2] += flat[offset + 2]
            count += 1
        mat.diffuse_color = (acc[0] / count, acc[1] / count, acc[2] / count, 1.0)
    elif not base.is_linked:
        mat.diffuse_color = tuple(base.default_value)
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = True
    alpha = bsdf.inputs.get("Alpha")
    clip = getattr(mat, "blend_method", "OPAQUE") == "CLIP"
    if clip:
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.5
    else:
        if hasattr(mat, "blend_method"):
            mat.blend_method = "OPAQUE"
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "OPAQUE"
        if alpha is not None:
            for link in list(alpha.links):
                mat.node_tree.links.remove(link)
            alpha.default_value = 1.0

arm = next(obj for obj in bpy.data.objects if obj.type == 'ARMATURE')
names = [bone.name for bone in arm.data.bones]
print("saved textures", saved)
print("bones", len(names))
for required in ("Hips", "Head", "LeftEye", "RightEye", "LeftHand", "LeftThumbProximal", "LeftLittleDistal"):
    print("has", required, required in names)
print("eyelid leftovers", sum(1 for name in names if name.startswith("eyelid_")))
print("has eyelid bones", any(name.startswith("eyelid_") for name in names))
print("twist leftovers", sum(1 for name in names if name.startswith(("arm_L0_", "arm_R0_", "leg_L0_", "leg_R0_"))))
print("spine leftovers", sum(1 for name in names if name.startswith("spine_")))
fbx_op = bpy.ops.export_scene.fbx
fbx_props = fbx_op.get_rna_type().properties.keys()
fbx_args = {{"filepath": {fbx!r}}}
legacy = {{
    "use_selection": False,
    "apply_scale_options": "FBX_SCALE_ALL",
    "add_leaf_bones": False,
    "bake_anim": True,
    "bake_anim_use_all_bones": True,
    "bake_anim_use_nla_strips": False,
    "bake_anim_simplify_factor": 0.0,
    "mesh_smooth_type": "OFF",
    "path_mode": "COPY",
    "embed_textures": True,
    "object_types": {{"ARMATURE", "MESH"}},
}}
for key, value in legacy.items():
    if key in fbx_props:
        fbx_args[key] = value
fbx_op(**fbx_args)
print("wrote fbx")
"""


def hip_sdk_ok(output: str) -> bool:
    for line in output.splitlines():
        if not line.startswith("hip sdk "):
            continue
        parts = line.split()
        if len(parts) < 4:
            return False
        return float(parts[2]) >= 175.0 and float(parts[3]) >= 175.0
    return False


def convert_fbx(gltf: Path, fbx: Path, blender: Path | None) -> bool:
    ensure_wsl_interop()
    candidates = [blender] if blender is not None else blender_candidates()
    if blender is not None and not blender.exists():
        log(f"Blender was not found at {blender}")
        return False
    tex_dir = fbx.parent / "textures"
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        script_path = fbx.parent / "amber_isle_to_fbx.py"
        script_path.write_text(
            fbx_script(blender_path(candidate, gltf), blender_path(candidate, fbx), blender_path(candidate, tex_dir)),
            encoding="utf-8",
        )
        log(f"Converting to FBX with {candidate}...")
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        if candidate.suffix.lower() != ".exe":
            site = next(ROOT.glob(".venv/lib/python*/site-packages"), None)
            if site is not None:
                env["PYTHONPATH"] = str(site)
        if fbx.exists():
            fbx.unlink()
        result = subprocess.run(
            [str(candidate), "--background", "--python", blender_path(candidate, script_path)],
            capture_output=True,
            text=True,
            env=env,
        )
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        ok = (
            result.returncode == 0
            and "wrote fbx" in output
            and "Traceback" not in output
            and fbx.exists()
            and "has LeftHand True" in output
            and "wrist leftovers 0" in output
            and "LeftLowerArm child0 LeftHand" in output
            and hip_sdk_ok(output)
            and "has eyelid bones True" in output
            and "eyelid leftovers 0" not in output
            and "twist leftovers 0" in output
            and "spine leftovers 0" in output
        )
        if ok:
            for line in output.splitlines():
                if line.startswith("has ") or line.startswith("bones ") or line.startswith("eyelid ") or line.startswith("twist ") or line.startswith("spine ") or line.startswith("reoriented ") or line.startswith("hip sdk") or line.startswith("LeftLowerArm ") or line.startswith("wrist "):
                    log(line)
            log(f"Wrote {fbx}")
            return True
        log(output[-2500:])
        log(f"{candidate.name} did not write a usable FBX")
    return False


def write_unity_readme(out_dir: Path) -> None:
    text = """# Unity / VRChat avatar

`avatar_unity.fbx` is the prepared model. The raw game rig is still in `avatar.gltf`.

1. Create a Unity project with the VRChat SDK (Unity 2022).
2. Drag `avatar_unity.fbx` into the Assets folder.
3. Select the FBX importer. Try Rig = Humanoid and click Configure. The bones are named for Unity's mapper: Hips, Spine, Chest, Head, LeftEye, RightEye, and the finger bones LeftThumbProximal, LeftIndexProximal, and the rest. If Unity rejects the dinosaur proportions, set Rig to Generic.
4. Add a VRC Avatar Descriptor. Set visemes to Blendshapes and use the `HeadMesh` object. That mesh holds the `vrc.v_*` visemes, `mouth_open`, `yawn`, `blink`, `blink_left`, `blink_right`, and the `mood_*` expression shapes. The horns are part of `HeadMesh`. The object is `HeadMesh` because Unity needs the `Head` bone name to stay unique.
5. Enable Eye Look. Assign LeftEye and RightEye. VRChat blinking uses `blink` on `HeadMesh`. Eye tracking can use `blink_left` and `blink_right`. The raw eyelid bones are still in the rig for custom animation. Set eyelid type to blendshapes if the SDK asks, and use `blink`.
6. `yawn` and the `mood_*` shapes also move the body and accessories. Drive the same shape name on those meshes together with `HeadMesh`, or the head pose will separate from the parts that stayed behind. `mouth_open` only opens the jaw.
7. The eyes are weighted to LeftEye and RightEye. The tongue is weighted to Jaw.
8. Body clips are on the FBX. A Generic rig plays them directly. Humanoid locomotion only works if Unity accepts the Humanoid mapping. Accessory bones are named apart from their meshes, so Humanoid Apply keeps the wings, bandana, and bracelet in place.
9. Hand is the first child of LowerArm, and the hips point up while the thighs point down, which is the pelvis angle VRChat checks.

This is a personal export of a game you own. Don't redistribute the model.
"""
    (out_dir / "README_unity.txt").write_text(text, encoding="utf-8")


def default_input() -> Path:
    out = ROOT / "out"
    matches = sorted(out.glob("*/avatar.gltf"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit("No out/*/avatar.gltf found. Run export_avatar.py first.")
    raise SystemExit("Several exports exist. Pass the glTF path.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an Amber Isle glTF for Unity and VRChat, then write FBX")
    parser.add_argument("gltf", nargs="?", type=Path, default=None, help="Raw avatar.gltf from export_avatar.py")
    parser.add_argument("--blender", type=Path, default=None)
    parser.add_argument("--no-fbx", action="store_true", help="Write the prepared glTF only")
    args = parser.parse_args()
    src = args.gltf or default_input()
    if not src.exists():
        raise SystemExit(f"glTF not found: {src}")
    out_dir = src.parent
    prepared = out_dir / "avatar_unity.gltf"
    log(f"Preparing {src}")
    process(src, prepared)
    log(f"Wrote {prepared}")
    write_unity_readme(out_dir)
    if args.no_fbx:
        return
    if not convert_fbx(prepared, out_dir / "avatar_unity.fbx", args.blender):
        raise SystemExit("FBX conversion failed. The prepared glTF is in avatar_unity.gltf.")


if __name__ == "__main__":
    main()
