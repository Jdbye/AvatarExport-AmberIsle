"""
Export the Amber Isle player character from a save as glTF.

The game stores the body as modular skinned meshes and facial phonemes as bone
animations. This builds the outfit from the save, bakes phonemes into VRChat
viseme blendshapes, bakes the mood poses, a yawn, a jaw-only mouth open, and
blinks, and writes the skeleton as the game stores it. Eyes and the tongue are
weighted to their bones here. Card lashes are weighted to the eyelid targets. Unity and
VRChat bone cleanup is a separate step in prepare_unity.py.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import UnityPy
from UnityPy.classes import PPtr
from UnityPy.helpers.MeshHelper import MeshHandler

from clip_decode import ClipCurves, sample_times

ROOT = Path(__file__).resolve().parent
BUNDLE_DIR_REL = Path("Amber Isle_Data") / "StreamingAssets" / "aa" / "StandaloneWindows64"
WINDOWS_GAME = Path(r"D:\Games\Steam\steamapps\common\Amber Isle")
WINDOWS_SAVE = Path(os.environ["USERPROFILE"]) / r"AppData\LocalLow\Ambertail Games\Amber Isle\Save_0.sav" if os.environ.get("USERPROFILE") else None

SPECIES_ANIM_FOLDER = {
    "LargeHerbivore": "Large Herbivore",
    "SmallHerbivore": "Small Herbivore",
    "Mammal": "Mammal",
    "Raptor": "Raptor",
    "Theropod": "Theropod",
}
SPECIES_AVATAR_TOKENS = {
    "LargeHerbivore": ("L_Herbivore", "Large_Herbivore"),
    "SmallHerbivore": ("S_Herbivore", "Small_Herbivore"),
    "Mammal": ("Mammal",),
    "Raptor": ("Raptor",),
    "Theropod": ("Theropod",),
}

BODY_ANIMS = [
    "Motion_Idle_Cycle.anim",
    "motion_walk_cycle.anim",
    "motion_run_cycle.anim",
    "Emote_Wave.anim",
    "Emote_Happy.anim",
    "Emote_Nod.anim",
    "Emote_Shock.anim",
    "BlendPose_Ground_Sit_Idle.anim",
    "BlendPose_Ground_Sleeping_Idle.anim",
]
PHONEMES = [
    ("PhonemeA.anim", "vrc.v_aa"),
    ("PhonemeE.anim", "vrc.v_e"),
    ("PhonemeI.anim", "vrc.v_ih"),
    ("PhonemeO.anim", "vrc.v_oh"),
    ("PhonemeU.anim", "vrc.v_ou"),
    ("PhonemeM.anim", "vrc.v_pp"),
]

def first_existing(paths) -> Path | None:
    for path in paths:
        if path is not None and Path(path).exists():
            return Path(path)
    return None


def default_game() -> Path:
    """Windows install first, then the same install through WSL, then a local GameData folder."""
    found = first_existing(
        [
            WINDOWS_GAME,
            Path("/mnt/d/Games/Steam/steamapps/common/Amber Isle"),
            ROOT / "GameData",
        ]
    )
    return found or WINDOWS_GAME


def default_save() -> Path:
    saves = []
    if WINDOWS_SAVE is not None:
        saves.append(WINDOWS_SAVE)
    users = Path("/mnt/c/Users")
    if users.is_dir():
        saves.extend(sorted(users.glob("*/AppData/LocalLow/Ambertail Games/Amber Isle/Save_0.sav")))
    saves.append(ROOT / "SaveData" / "Save_0.sav")
    found = first_existing(saves)
    return found or (WINDOWS_SAVE or ROOT / "SaveData" / "Save_0.sav")


def log(msg: str) -> None:
    print(msg, flush=True)


def load_save(path: Path) -> dict:
    raw = path.read_bytes()
    text = raw.decode("ascii").strip()
    data = json.loads(gzip.decompress(base64.b64decode(text)))
    custom = data["playerData"]["customisationData"]
    selected = {}
    for item in custom["enabledObjects"]:
        leaf = item["Section"].split("/")[-1]
        selected[leaf] = item["ID"]
    return {
        "selected": selected,
        "main": _color(custom["mainColour"]),
        "secondary": _color(custom["secondaryColour"]),
        "tertiary": _color(custom["tertiaryColour"]),
        "pattern": custom.get("patternID") or "",
        "constants": custom.get("constants") or [],
        "decals": custom.get("decals") or [],
        "raw": custom,
    }


def _color(c) -> tuple:
    return (float(c["r"]), float(c["g"]), float(c["b"]), float(c.get("a", 1.0)))


def find_player_bundle(bundle_dir: Path) -> Path:
    cache = Path(__file__).resolve().parent / "cache" / "player_bundle.txt"
    if cache.exists():
        cached = bundle_dir / cache.read_text(encoding="utf-8").strip()
        if cached.exists():
            return cached
    needles = (b"Head_1_Actor", b"Large Herbivore")
    for path in bundle_dir.glob("*.bundle"):
        blob = path.read_bytes()
        if all(needle in blob for needle in needles):
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(path.name, encoding="utf-8")
            return path
    raise FileNotFoundError("Player prefab bundle was not found")


def anim_index(bundle_dir: Path, cache: Path) -> dict:
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    log("Indexing animation bundles (first run only)...")
    index = {}
    for path in bundle_dir.glob("*.bundle"):
        blob = path.read_bytes()
        if b"PhonemeA" not in blob and b"Motion_Idle" not in blob and b"CycleWalk" not in blob:
            continue
        env = UnityPy.load(str(path))
        for key in env.container:
            if "/Characters/Assets/Player/" in key and key.endswith(".anim"):
                index[key] = path.name
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(index), encoding="utf-8")
    log(f"Indexed {len(index)} player animations")
    return index


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array(
        [
            [1 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def trs_matrix(pos, rot, scale) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(rot) * np.array(scale, dtype=np.float64)
    m[:3, 3] = np.array(pos, dtype=np.float64)
    return m


def flip_pos(p):
    return (-p[0], p[1], p[2])


def flip_quat(q):
    # Mirror across the YZ plane so Unity's left-handed space matches glTF.
    return (q[0], -q[1], -q[2], w_norm(q))


def w_norm(q):
    return q[3]


def outward_indices(tris: np.ndarray, rewind: bool = True) -> np.ndarray:
    """The X mirror reverses face winding. A mesh that is already mirrored in Unity needs the opposite swap."""
    flat = np.asarray(tris, dtype=np.uint32).reshape(-1, 3).copy()
    if rewind:
        flat[:, [1, 2]] = flat[:, [2, 1]]
    return np.ascontiguousarray(flat.reshape(-1))


def is_mirrored(matrix: np.ndarray) -> bool:
    return float(np.linalg.det(matrix[:3, :3])) < 0


def drop_hidden_triangles(tris: np.ndarray, uvs: np.ndarray, image: Image.Image) -> np.ndarray:
    """Remove triangles that sit on a transparent part of the texture, so the mesh can stay opaque."""
    pixels = np.asarray(image.convert("RGBA"))
    if pixels.shape[-1] < 4 or (pixels[..., 3] < 128).mean() <= 0.02:
        return tris
    height, width = pixels.shape[:2]
    corners = uvs[np.asarray(tris, dtype=np.int64)]
    cents = corners.mean(axis=1)
    col = np.clip((cents[:, 0] * (width - 1)).astype(np.int32), 0, width - 1)
    # The exported V is flipped, and that flipped V lines up with the image rows.
    row = np.clip(((1.0 - cents[:, 1]) * (height - 1)).astype(np.int32), 0, height - 1)
    keep = pixels[row, col, 3] >= 128
    return np.asarray(tris)[keep]


def flip_vec3(v):
    return np.stack([-v[..., 0], v[..., 1], v[..., 2]], axis=-1)


def mat_from_unity(value) -> np.ndarray:
    if hasattr(value, "e00"):
        return np.array(
            [
                [value.e00, value.e01, value.e02, value.e03],
                [value.e10, value.e11, value.e12, value.e13],
                [value.e20, value.e21, value.e22, value.e23],
                [value.e30, value.e31, value.e32, value.e33],
            ],
            dtype=np.float64,
        )
    if isinstance(value, dict):
        if "e00" in value:
            return mat_from_unity(type("M", (), value))
        data = value.get("m_Data")
        if data is not None:
            return np.array(data, dtype=np.float64).reshape(4, 4)
    if isinstance(value, (list, tuple)):
        if len(value) == 16:
            return np.array(value, dtype=np.float64).reshape(4, 4)
        if len(value) == 4 and all(len(row) == 4 for row in value):
            return np.array(value, dtype=np.float64)
    raise TypeError(f"Unrecognised matrix {type(value)} {value!r}"[:200])


def sanitize(name: str) -> str:
    keep = []
    for ch in name:
        keep.append(ch if ch.isalnum() or ch in "._-" else "_")
    text = "".join(keep).strip("_")
    return text or "object"


class AssetLibrary:
    """Player bundle plus the big shared bundles that hold clothing meshes."""

    def __init__(self, bundle_dir: Path, player_env):
        self.bundle_dir = bundle_dir
        self.indexes = [{obj.path_id: obj for obj in player_env.objects}]
        self.loaded = 0

    def resolve(self, file_id, path_id, kind=None):
        if not path_id:
            return None
        pools = self.indexes[:1] if not file_id else self.indexes[1:]

        def find(pools):
            for index in pools:
                hit = index.get(path_id)
                if hit is not None and (kind is None or hit.type.name == kind):
                    return hit
            return None

        hit = find(pools)
        if hit is not None or not file_id:
            return hit
        while self.loaded < 3:
            self._load_next()
            hit = find(self.indexes[1:])
            if hit is not None:
                return hit
        return None

    def _load_next(self):
        bundles = sorted(self.bundle_dir.glob("*.bundle"), key=lambda path: path.stat().st_size, reverse=True)
        path = bundles[self.loaded]
        self.loaded += 1
        log(f"Loading shared assets {path.name} ({path.stat().st_size // (1024 * 1024)} MB)...")
        env = UnityPy.load(str(path))
        self.indexes.append({obj.path_id: obj for obj in env.objects})


class Scene:
    def __init__(self, env):
        self.env = env
        self.by_id = {obj.path_id: obj for obj in env.objects}
        self.go_active = {}
        self.go_name = {}
        self.go_transform = {}
        self.transforms = {}
        self.father = {}
        self.children = {}
        self._load_transforms()
        self.elements = []
        self.designs = []
        self.library = None
        self._load_behaviours()

    def resolve(self, file_id, path_id, kind=None):
        if self.library is None:
            obj = self.by_id.get(path_id) if not file_id else None
            if obj is not None and kind and obj.type.name != kind:
                return None
            return obj
        return self.library.resolve(file_id, path_id, kind)

    def _load_transforms(self):
        for obj in self.env.objects:
            if obj.type.name == "GameObject":
                tree = obj.read_typetree()
                self.go_name[obj.path_id] = tree.get("m_Name") or "object"
                self.go_active[obj.path_id] = bool(tree.get("m_IsActive", True))
            elif obj.type.name == "Transform":
                tree = obj.read_typetree()
                go = tree["m_GameObject"]["m_PathID"]
                pos = tree["m_LocalPosition"]
                rot = tree["m_LocalRotation"]
                scale = tree["m_LocalScale"]
                father = tree["m_Father"]["m_PathID"]
                kids = [c["m_PathID"] for c in tree.get("m_Children") or []]
                self.transforms[obj.path_id] = {
                    "go": go,
                    "pos": (pos["x"], pos["y"], pos["z"]),
                    "rot": (rot["x"], rot["y"], rot["z"], rot["w"]),
                    "scale": (scale["x"], scale["y"], scale["z"]),
                }
                self.father[obj.path_id] = father
                self.children[obj.path_id] = kids
                self.go_transform[go] = obj.path_id

    def _load_behaviours(self):
        for obj in self.env.objects:
            if obj.type.name != "MonoBehaviour":
                continue
            try:
                tree = obj.read_typetree()
            except Exception:
                continue
            if "sectionID" in tree and "uID" in tree and "forceDisabled" in tree:
                partners = []
                for ref in tree.get("partnerElements") or []:
                    pid = ref.get("m_PathID")
                    if pid:
                        partners.append(pid)
                card = tree.get("requiredCard")
                self.elements.append(
                    {
                        "section": tree["sectionID"],
                        "uid": tree["uID"],
                        "card": card if isinstance(card, str) else "",
                        "go": tree["m_GameObject"]["m_PathID"],
                        "partners": partners,
                        "disabled": bool(tree.get("forceDisabled")),
                    }
                )
            elif "baseTexture" in tree and "decals" in tree and "sectionID" in tree:
                self.designs.append({"go": tree["m_GameObject"]["m_PathID"], "tree": tree})

    def name_of_go(self, go) -> str:
        return self.go_name.get(go, "object")

    def resolve_go(self, path_id: int):
        obj = self.by_id.get(path_id)
        if obj is None:
            return None
        if obj.type.name == "GameObject":
            return path_id
        if obj.type.name == "Transform":
            return self.transforms[path_id]["go"]
        try:
            tree = obj.read_typetree()
        except Exception:
            return None
        go = (tree.get("m_GameObject") or {}).get("m_PathID")
        return go or None

    def ancestors(self, transform_id: int):
        chain = []
        seen = set()
        while transform_id and transform_id not in seen:
            seen.add(transform_id)
            chain.append(transform_id)
            transform_id = self.father.get(transform_id) or 0
        return chain

    def world_matrix(self, transform_id: int, cache: dict) -> np.ndarray:
        if transform_id in cache:
            return cache[transform_id]
        local = self.transforms[transform_id]
        m = trs_matrix(local["pos"], local["rot"], local["scale"])
        father = self.father.get(transform_id) or 0
        if father and father in self.transforms:
            m = self.world_matrix(father, cache) @ m
        cache[transform_id] = m
        return m


def same_id(a, b) -> bool:
    return str(a).strip().lower() == str(b).strip().lower()


def element_matches(el, uid) -> bool:
    return same_id(el["uid"], uid) or (el.get("card") and same_id(el["card"], uid))


def select_character(scene: Scene, custom: dict):
    selected = custom["selected"]
    species_id = selected.get("Species")
    if not species_id:
        raise SystemExit("Save has no species selection")
    species_go = None
    for el in scene.elements:
        if el["section"] == "Species" and el["uid"] == species_id:
            species_go = el["go"]
            break
    if species_go is None:
        raise SystemExit(f"Species {species_id} was not found on the player prefab")
    species_t = scene.go_transform[species_go]

    def under_species(go):
        t = scene.go_transform.get(go)
        if not t:
            return False
        return species_t in scene.ancestors(t)

    species_elements = [el for el in scene.elements if under_species(el["go"])]
    for section, uid in selected.items():
        hits = [el for el in scene.elements if el["section"] == section and element_matches(el, uid)]
        under = [el for el in hits if under_species(el["go"])]
        if not under:
            sample = [scene.name_of_go(el["go"]) for el in hits[:4]]
            log(f"  no species match for {section}={uid} (global {len(hits)} {sample})")
    on_gos = set()
    for el in species_elements:
        if el["disabled"]:
            continue
        if element_matches(el, selected.get(el["section"], "\0")):
            on_gos.add(el["go"])
            for partner in el["partners"]:
                go = scene.resolve_go(partner)
                if go and under_species(go):
                    on_gos.add(go)
    off_gos = {el["go"] for el in species_elements if el["go"] not in on_gos}
    log(f"Enabled options under {scene.name_of_go(species_go)}: {len(on_gos)}")

    def allowed(go) -> bool:
        t = scene.go_transform.get(go)
        if not t or species_t not in scene.ancestors(t):
            return False
        for anc in scene.ancestors(t):
            if scene.transforms[anc]["go"] in off_gos:
                return False
        return True

    head_id = selected.get("Head", "Head1")
    head_token = head_id.replace("Head", "Head_")
    species_tokens = SPECIES_AVATAR_TOKENS.get(species_id, (species_id,))
    animators = []
    for obj in scene.env.objects:
        if obj.type.name != "Animator":
            continue
        tree = obj.read_typetree()
        go = tree["m_GameObject"]["m_PathID"]
        if not allowed(go):
            continue
        avatar_ref = tree.get("m_Avatar") or {}
        avatar_id = avatar_ref.get("m_PathID")
        avatar_name = ""
        if avatar_id and avatar_id in scene.by_id:
            avatar_name = scene.by_id[avatar_id].read().m_Name or ""
        if head_token not in avatar_name:
            continue
        if not any(token in avatar_name for token in species_tokens):
            continue
        animators.append((go, scene.go_transform[go], avatar_id, avatar_name))
    if not animators:
        raise SystemExit(f"No animator for {species_id} {head_id} in the selected parts")
    animators.sort(key=lambda item: len(scene.by_id[item[2]].read().m_TOS) if item[2] else 0, reverse=True)
    actor_go, actor_t, avatar_id, avatar_name = animators[0]
    avatar = scene.by_id[avatar_id].read()
    tos = {h & 0xFFFFFFFF: path for h, path in avatar.m_TOS}

    rig = set()
    stack = [actor_t]
    while stack:
        cur = stack.pop()
        if cur in rig:
            continue
        rig.add(cur)
        stack.extend(scene.children.get(cur, []))

    return {
        "species": species_id,
        "head": head_id,
        "species_t": species_t,
        "actor_go": actor_go,
        "actor_t": actor_t,
        "avatar_name": avatar_name,
        "tos": tos,
        "allowed": allowed,
        "rig": rig,
        "on": [scene.name_of_go(go) for go in on_gos],
        "on_gos": on_gos,
    }


def iter_renderers(scene: Scene, selection):
    allowed = selection["allowed"]
    rig = selection["rig"]
    seen = set()
    for obj in scene.env.objects:
        if obj.type.name not in ("SkinnedMeshRenderer", "MeshRenderer"):
            continue
        tree = obj.read_typetree()
        go = tree["m_GameObject"]["m_PathID"]
        if not allowed(go):
            continue
        # Right-edge lash cards are not customization objects, so the option filter misses them.
        # Keep a card only when this save actually selected that eyelash.
        if scene.name_of_go(go).startswith("Player_Eyelash") and go not in selection["on_gos"]:
            continue
        mesh_id = None
        bones = []
        root = 0
        if obj.type.name == "SkinnedMeshRenderer":
            mesh_ref = tree.get("m_Mesh") or {}
            bones = [b["m_PathID"] for b in tree.get("m_Bones") or []]
            root = (tree.get("m_RootBone") or {}).get("m_PathID") or 0
            in_rig = sum(1 for bone in bones if bone in rig)
            if bones and in_rig == 0:
                continue
        else:
            mesh_ref = _mesh_filter(scene, go)
            t = scene.go_transform.get(go)
            if t not in rig:
                continue
        mesh_obj = scene.resolve(mesh_ref.get("m_FileID", 0), mesh_ref.get("m_PathID", 0), "Mesh")
        if mesh_obj is None:
            continue
        key = (mesh_obj.path_id, go)
        if key in seen:
            continue
        seen.add(key)
        materials = [m for m in tree.get("m_Materials") or []]
        yield {
            "kind": obj.type.name,
            "go": go,
            "name": scene.name_of_go(go),
            "mesh_obj": mesh_obj,
            "bones": bones,
            "root": root,
            "materials": materials,
            "transform": scene.go_transform[go],
        }


def _mesh_filter(scene: Scene, go) -> dict:
    if not hasattr(scene, "_filters"):
        scene._filters = {}
        for obj in scene.env.objects:
            if obj.type.name != "MeshFilter":
                continue
            tree = obj.read_typetree()
            scene._filters[tree["m_GameObject"]["m_PathID"]] = tree.get("m_Mesh") or {}
    return scene._filters.get(go) or {}


def extract_mesh(mesh_obj):
    mesh = mesh_obj.read()
    handler = MeshHandler(mesh)
    handler.process()
    if not handler.m_Vertices:
        return None
    verts = np.array(handler.m_Vertices, dtype=np.float64)
    normals = np.array(handler.m_Normals, dtype=np.float64) if handler.m_Normals else None
    uvs = np.array(handler.m_UV0, dtype=np.float64) if handler.m_UV0 else None
    if normals is not None and normals.shape[-1] > 3:
        normals = normals[:, :3]
    triangles = []
    for sub in handler.get_triangles():
        if not sub:
            triangles.append(np.zeros((0, 3), dtype=np.int32))
        else:
            triangles.append(np.array(sub, dtype=np.int32))
    weights = None
    indices = None
    if handler.m_BoneIndices:
        indices = np.array(handler.m_BoneIndices, dtype=np.int32)
        if indices.ndim == 1:
            indices = indices.reshape(-1, 1)
        if handler.m_BoneWeights:
            weights = np.array(handler.m_BoneWeights, dtype=np.float64)
            if weights.ndim == 1:
                weights = weights.reshape(-1, 1)
        else:
            # The tongue stores a jaw bone index and no weight array. One influence is full weight.
            weights = np.zeros(indices.shape, dtype=np.float64)
            weights[:, 0] = 1.0
        if indices.shape[1] < 4:
            pad = 4 - indices.shape[1]
            indices = np.pad(indices, ((0, 0), (0, pad)))
            weights = np.pad(weights, ((0, 0), (0, pad)))
    bindposes = []
    if mesh.m_BindPose:
        bindposes = [mat_from_unity(m) for m in mesh.m_BindPose]
    return {
        "name": mesh.m_Name,
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "triangles": triangles,
        "weights": weights,
        "indices": indices,
        "bindposes": bindposes,
    }


def skin_vertices(verts, mats, indices, weights) -> np.ndarray:
    hom = np.concatenate([verts, np.ones((len(verts), 1))], axis=1)
    out = np.zeros((len(verts), 3), dtype=np.float64)
    for k in range(min(4, indices.shape[1])):
        w = weights[:, k]
        if not np.any(w):
            continue
        m = mats[indices[:, k]]
        out += np.einsum("nij,nj->ni", m, hom)[:, :3] * w[:, None]
    return out


def bake_visemes(scene, mesh, bone_ids, rest_cache, posed_worlds, renderer_world) -> dict:
    if mesh["weights"] is None or not mesh["bindposes"]:
        return {}
    if len(mesh["bindposes"]) != len(bone_ids):
        return {}
    missing = [b for b in bone_ids if b not in scene.transforms]
    if missing:
        return {"_error": -1}

    def rest_of(bone):
        return scene.world_matrix(bone, rest_cache)

    bind = np.stack(mesh["bindposes"])
    rest_mats = np.stack([rest_of(b) for b in bone_ids]) @ bind
    base = skin_vertices(mesh["verts"], rest_mats, mesh["indices"], mesh["weights"])
    expected = (renderer_world @ np.concatenate([mesh["verts"], np.ones((len(mesh["verts"]), 1))], axis=1).T).T[:, :3]
    err = np.max(np.linalg.norm(base - expected, axis=1))
    if err > 0.05:
        bind_t = np.stack([m.T for m in mesh["bindposes"]])
        rest_mats_t = np.stack([rest_of(b) for b in bone_ids]) @ bind_t
        base_t = skin_vertices(mesh["verts"], rest_mats_t, mesh["indices"], mesh["weights"])
        err_t = np.max(np.linalg.norm(base_t - expected, axis=1))
        if err_t < err:
            bind = bind_t
            rest_mats = rest_mats_t
            base = base_t
            err = err_t
    if err > 0.05:
        return {"_error": err}
    inv_renderer = np.linalg.inv(renderer_world)
    shapes = {}
    for name, worlds in posed_worlds.items():
        posed_mats = np.stack([worlds.get(b, rest_of(b)) for b in bone_ids]) @ bind
        posed = skin_vertices(mesh["verts"], posed_mats, mesh["indices"], mesh["weights"])
        delta_world = posed - base
        shapes[name] = (inv_renderer[:3, :3] @ delta_world.T).T
    return shapes


def bake_rigid_poses(mesh_verts, renderer_world, posed_renderers, actor_world) -> dict:
    """Pose deltas in actor space, matching the vertices written for this mesh."""
    inv_actor = np.linalg.inv(actor_world)
    base = (inv_actor @ renderer_world @ _hom(mesh_verts).T).T[:, :3]
    shapes = {}
    for name, posed_world in posed_renderers.items():
        posed = (inv_actor @ posed_world @ _hom(mesh_verts).T).T[:, :3]
        shapes[name] = posed - base
    return shapes


def keep_card_lashes_level(rest_verts, shapes, eye_balls) -> None:
    """Blink may move a rigid lash card, but the card stays level and below the closed lid."""
    rest_center = rest_verts.mean(axis=0)
    side = "L" if rest_center[0] < 0.0 else "R"
    eye = (eye_balls.get(side) or {}).get("center")
    for name in ("blink", "blink_left", "blink_right"):
        delta = shapes.get(name)
        if delta is None:
            continue
        if float(np.max(np.linalg.norm(delta, axis=1))) <= 0.001:
            continue
        posed = rest_verts + delta
        posed_center = posed.mean(axis=0)
        level = rest_verts - rest_center + posed_center
        if eye is not None:
            # The old lid rotation lifted the back of the card through the upper lid.
            overflow = float(level[:, 1].max() - (float(eye[1]) - 0.004))
            if overflow > 0.0:
                level[:, 1] -= overflow
        shapes[name] = level - rest_verts


def is_face_control(name: str) -> bool:
    return name.startswith(("eye_", "eyelid_", "jaw_", "mouth_", "brow_"))


def deform_bones(scene, renderers) -> set[int]:
    bones = set()
    for item in renderers:
        if item["kind"] == "SkinnedMeshRenderer":
            bones.update(bone for bone in item["bones"] if bone in scene.transforms)
    return bones


def head_bone_id(scene, bones) -> int | None:
    for bone in bones:
        if scene.name_of_go(scene.transforms[bone]["go"]) == "neck_C0_head_jnt":
            return bone
    return None


def accessory_carrier(scene, transform, deform, head_bone, rest_cache) -> int | None:
    """Accessories under the head sockets do not follow the animated head bone. Bind them to the bone that does."""
    current = transform
    seen = set()
    head_socket = False
    while current and current not in seen:
        seen.add(current)
        name = scene.name_of_go(scene.transforms[current]["go"]) if current in scene.transforms else ""
        if name in ("Head_1", "Head", "geom") or name.startswith("Head_"):
            head_socket = True
        if current in deform and not is_face_control(name):
            return current
        current = scene.father.get(current) or 0
    if head_socket and head_bone is not None:
        return head_bone
    if not deform:
        return None
    origin = scene.world_matrix(transform, rest_cache)[:3, 3]
    candidates = [bone for bone in deform if not is_face_control(scene.name_of_go(scene.transforms[bone]["go"]))]
    if not candidates:
        return None
    return min(candidates, key=lambda bone: float(np.linalg.norm(scene.world_matrix(bone, rest_cache)[:3, 3] - origin)))


LASH_TARGETS = {
    "Eyelash Left Edge": ("EyelashTargetLeftEdge", "eye_L_bnd_jnt"),
    "Eyelash Left Bottom": ("EyelashTargetLeftBottom", "eye_L_bnd_jnt"),
    "Eyelash Right Edge": ("EyelashTargetRightEdge", "eye_R_bnd_jnt"),
    "Eyelash Right Bottom": ("EyelashTargetRightBottom", "eye_R_bnd_jnt"),
}


def lash_follow(scene, transform, actor_t):
    """Card lashes sit on sockets that the game keeps on eyelid targets."""
    current = transform
    seen = set()
    while current and current not in seen:
        seen.add(current)
        name = scene.name_of_go(scene.transforms[current]["go"]) if current in scene.transforms else ""
        if name in LASH_TARGETS:
            target_name, eye_name = LASH_TARGETS[name]
            target = _bone_under_actor(scene, target_name, actor_t)
            eye = _bone_under_actor(scene, eye_name, actor_t)
            return target, eye
        current = scene.father.get(current) or 0
    return None, None


def measure_eye_balls(scene, renderers, inv_actor, rest_cache, actor_t) -> dict:
    """The eye bone is not the middle of the eyeball. These eyes face out to the sides."""
    balls = {"L": {"center": None, "radius": 0.05, "verts": None}, "R": {"center": None, "radius": 0.05, "verts": None}}
    for item in renderers:
        lowered = item["name"].lower()
        side = "L" if "geometry_eye_left" in lowered else "R" if "geometry_eye_right" in lowered else None
        if side is None:
            continue
        mesh = extract_mesh(item["mesh_obj"])
        if mesh is None:
            continue
        placed = inv_actor @ scene.world_matrix(item["transform"], rest_cache)
        verts = (placed @ _hom(mesh["verts"]).T).T[:, :3]
        center = verts.mean(axis=0)
        radius = float(np.percentile(np.linalg.norm(verts - center, axis=1), 90))
        balls[side] = {"center": center, "radius": max(radius, 0.03), "verts": verts}
    return balls


def eye_axis(side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outward, up, and the axis that closes the lid from top to bottom."""
    outward = np.array([-1.0, 0.0, 0.0] if side == "L" else [1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    axis = np.cross(outward, up)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    return outward, up, axis


def shape_sort_key(name: str):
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


def carried_world(scene, renderer_world, carrier, posed_worlds, rest_cache) -> np.ndarray:
    rest_carrier = scene.world_matrix(carrier, rest_cache)
    posed_carrier = posed_worlds.get(carrier, rest_carrier)
    return posed_carrier @ np.linalg.inv(rest_carrier) @ renderer_world


def is_face_mesh(name: str) -> bool:
    lowered = name.lower()
    face = any(token in lowered for token in ("head", "teeth", "tongue", "eye", "lash", "jaw", "mouth"))
    return face and not any(token in lowered for token in ("horn", "crest"))


def wants_blink(name: str) -> bool:
    lowered = name.lower()
    return "lash" in lowered or "head_1_geo" in lowered


def poses_for_mesh(name: str, posed: dict) -> dict:
    """Visemes stay on the face. Yawn, mouth open, and moods move the body and accessories too."""
    face = is_face_mesh(name)
    chosen = {}
    for label, worlds in posed.items():
        if label.startswith("vrc.v_") and not face:
            continue
        if label.startswith("blink") and not wants_blink(name):
            continue
        chosen[label] = worlds
    return chosen


def _smooth(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _lid_influences(mesh, bone_ids, scene, side: str):
    """Per-vertex upper and lower eyelid weights for one eye."""
    count = len(mesh["verts"])
    upper = np.zeros(count, dtype=np.float64)
    lower = np.zeros(count, dtype=np.float64)
    corner = np.zeros(count, dtype=np.float64)
    if mesh["indices"] is None or mesh["weights"] is None:
        return upper, lower, corner
    names = []
    for bone in bone_ids:
        if bone in scene.transforms:
            names.append(scene.name_of_go(scene.transforms[bone]["go"]))
        else:
            names.append("")
    suffix = f"_{side}_bnd_jnt"
    for vertex in range(count):
        for influence in range(mesh["indices"].shape[1]):
            weight = float(mesh["weights"][vertex, influence])
            if weight <= 1e-6:
                continue
            index = int(mesh["indices"][vertex, influence])
            if index < 0 or index >= len(names):
                continue
            bone = names[index]
            if not bone.startswith("eyelid_") or not bone.endswith(suffix):
                continue
            if "_upper_" in bone:
                upper[vertex] += weight
            elif "_lower_" in bone:
                lower[vertex] += weight
            else:
                corner[vertex] += weight
    return upper, lower, corner


def _assign_lid_corners(verts, eye_y, upper, lower, corner):
    upper = upper.copy()
    lower = lower.copy()
    upper[verts[:, 1] >= eye_y] += corner[verts[:, 1] >= eye_y]
    lower[verts[:, 1] < eye_y] += corner[verts[:, 1] < eye_y]
    # A vertex belongs to one lid, otherwise both closes add and the lid overshoots.
    upper_wins = upper >= lower
    lower[upper_wins] = 0.0
    upper[~upper_wins] = 0.0
    return upper, lower


def _rotate_around_axis(points: np.ndarray, center: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation around a unit axis through the eyeball center."""
    rel = points - center
    cosine = np.cos(angle)
    sine = np.sin(angle)
    axis = np.asarray(axis, dtype=np.float64)
    rotated = rel * cosine + np.cross(axis, rel) * sine + axis * np.sum(rel * axis, axis=1, keepdims=True) * (1.0 - cosine)
    return rotated + center


def _outer_eye_verts(eye_verts: np.ndarray, center: np.ndarray, side: str) -> np.ndarray:
    """The eye mesh reaches back into the socket. Measure against the outward cap only."""
    outward, _up, _axis = eye_axis(side)
    outer = eye_verts[((eye_verts - center) @ outward) > 0.0]
    return outer if len(outer) else eye_verts


def _eye_surface_radius(eye_verts: np.ndarray, center: np.ndarray, points: np.ndarray) -> np.ndarray:
    offset = points - center
    length = np.linalg.norm(offset, axis=1)
    direction = offset / np.maximum(length, 1e-8)[:, None]
    return np.max(direction @ (eye_verts - center).T, axis=1)


def _push_outside_eye(points: np.ndarray, center: np.ndarray, eye_verts: np.ndarray, margin: float = 0.0015) -> np.ndarray:
    offset = points - center
    distance = np.linalg.norm(offset, axis=1)
    radius = _eye_surface_radius(eye_verts, center, points) + margin
    inside = (distance < radius) & (distance > 1e-6)
    pushed = points.copy()
    pushed[inside] = center + offset[inside] * (radius[inside] / distance[inside])[:, None]
    return pushed


def lid_blink_swing(verts, eye, weights, upper_lid: bool, side: str) -> float:
    """Angle that brings one lid rim to the closed position, measured around the side-facing eye."""
    outward, up, _axis = eye_axis(side)
    ids = np.flatnonzero(weights > 0.08)
    if len(ids) == 0:
        return 0.0
    rel = verts[ids] - eye
    outer = ids[(rel @ outward) > 0.02]
    if len(outer) == 0:
        outer = ids
    if upper_lid:
        cutoff = float(np.percentile(verts[outer, 1], 35))
        rim = outer[verts[outer, 1] <= cutoff + 0.004]
        target = -0.72
    else:
        cutoff = float(np.percentile(verts[outer, 1], 65))
        rim = outer[verts[outer, 1] >= cutoff - 0.004]
        target = 0.64
    if len(rim) == 0:
        rim = outer
    rim_rel = verts[rim] - eye
    rim_angle = float(np.median(np.arctan2(rim_rel @ up, rim_rel @ outward)))
    return float(np.clip(target - rim_angle, -1.4, 1.4))


def blink_delta(verts, eye, upper, lower, side: str, eye_verts: np.ndarray) -> np.ndarray:
    """Close one eye by rotating the lids down and up over the side of the eyeball."""
    delta = np.zeros_like(verts)
    eye = np.asarray(eye, dtype=np.float64)
    outward, _up, axis = eye_axis(side)
    eye_verts = _outer_eye_verts(np.asarray(eye_verts, dtype=np.float64), eye, side)

    def close_lid(weights, upper_lid: bool):
        ids = np.flatnonzero(weights > 0.08)
        if len(ids) == 0:
            return
        swing = lid_blink_swing(verts, eye, weights, upper_lid, side)
        rel = verts[ids] - eye
        outer = ids[(rel @ outward) > 0.02]
        if len(outer) == 0:
            outer = ids
        if upper_lid:
            cutoff = float(np.percentile(verts[outer, 1], 35))
            rim = outer[verts[outer, 1] <= cutoff + 0.004]
        else:
            cutoff = float(np.percentile(verts[outer, 1], 65))
            rim = outer[verts[outer, 1] >= cutoff - 0.004]
        if len(rim) == 0:
            rim = outer
        for vertex in ids:
            reach = float(np.min(np.linalg.norm(verts[rim] - verts[vertex], axis=1)))
            amount = 1.0 if reach <= 0.008 else _smooth(max(0.0, 1.0 - reach / 0.09))
            amount *= _smooth(min(1.0, float(weights[vertex]) / 0.28))
            # The back of the lid still closes with the rim.
            if float((verts[vertex] - eye) @ outward) < 0.02:
                amount = max(amount, 0.75 * _smooth(min(1.0, float(weights[vertex]) / 0.28)))
            if amount <= 1e-4:
                continue
            closed = _rotate_around_axis(verts[vertex : vertex + 1], eye, axis, swing * amount)[0]
            closed = _push_outside_eye(closed[None, :], eye, eye_verts)[0]
            delta[vertex] = closed - verts[vertex]

    close_lid(upper, True)
    close_lid(lower, False)
    return delta


def card_blink_delta(verts, eye, swing: float, side: str, eye_verts: np.ndarray) -> np.ndarray:
    """Rotate a whole lash card by one angle so the card stays rigid."""
    _outward, _up, axis = eye_axis(side)
    eye = np.asarray(eye, dtype=np.float64)
    eye_verts = _outer_eye_verts(np.asarray(eye_verts, dtype=np.float64), eye, side)
    closed = _rotate_around_axis(verts, eye, axis, swing)
    # Keep the card rigid. If the rotation put it inside the eye, slide the whole card out.
    center = np.asarray(eye, dtype=np.float64)
    offset = closed - center
    distance = np.linalg.norm(offset, axis=1)
    radius = _eye_surface_radius(eye_verts, center, closed) + 0.0015
    short = radius - distance
    if float(np.max(short)) > 0.0:
        direction = offset.mean(axis=0)
        length = float(np.linalg.norm(direction)) or 1.0
        closed = closed + direction / length * float(np.max(short))
    return closed - verts


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    x, y, z = axis
    cosine = np.cos(angle)
    sine = np.sin(angle)
    rest = 1.0 - cosine
    return np.array(
        [
            [rest * x * x + cosine, rest * x * y - sine * z, rest * x * z + sine * y],
            [rest * x * y + sine * z, rest * y * y + cosine, rest * y * z - sine * x],
            [rest * x * z - sine * y, rest * y * z + sine * x, rest * z * z + cosine],
        ]
    )


def _rotate_world(world: np.ndarray, center: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    rot = _rotation_matrix(axis, angle)
    posed = world.copy()
    posed[:3, 3] = center + rot @ (world[:3, 3] - center)
    posed[:3, :3] = rot @ world[:3, :3]
    return posed


def blink_bone_poses(scene, rig, rest_worlds, eye_balls, actor_world) -> dict:
    """Close each eye by rotating the eyelid bones around the eyeball, top lid down and bottom lid up."""
    inv_actor = np.linalg.inv(actor_world)
    actor_rot = actor_world[:3, :3]
    children = {}
    for tid in rig:
        father = scene.father.get(tid) or 0
        children.setdefault(father, []).append(tid)

    def closed(sides):
        worlds = {tid: matrix.copy() for tid, matrix in rest_worlds.items()}
        for side in sides:
            ball = eye_balls.get(side) or {}
            center_actor = ball.get("center")
            if center_actor is None:
                continue
            center_actor = np.asarray(center_actor, dtype=np.float64)
            # The eye bone sits inside the eyeball, offset from the mesh center.
            # Hinge on the mesh center so the lids swing around the eye instead of cutting through it.
            center_world = (actor_world @ np.array([center_actor[0], center_actor[1], center_actor[2], 1.0]))[:3]
            outward, up, _axis = eye_axis(side)
            axis = actor_rot @ np.cross(outward, up)
            axis = axis / (np.linalg.norm(axis) or 1.0)
            suffix = f"_{side}_bnd_jnt"
            for tid in rig:
                name = scene.name_of_go(scene.transforms[tid]["go"])
                if not name.startswith("eyelid_a_") or not name.endswith(suffix):
                    continue
                # Upper, lower, and the corner bones all meet on the closed line.
                if any(token in name for token in ("_upper_", "_lower_", "_inner_", "_outer_")):
                    target = 0.0
                else:
                    continue
                child = next((other for other in children.get(tid, []) if other in rest_worlds), None)
                if child is None:
                    continue
                rim = (inv_actor @ rest_worlds[child])[:3, 3]
                relative = rim - center_actor
                angle = float(np.arctan2(relative @ up, relative @ outward))
                swing = float(np.clip(target - angle, -1.35, 1.35))
                worlds[tid] = _rotate_world(rest_worlds[tid], center_world, axis, swing)
                stack = [tid]
                while stack:
                    current = stack.pop()
                    for other in children.get(current, []):
                        if other not in rest_worlds or current not in rest_worlds:
                            continue
                        local = np.linalg.inv(rest_worlds[current]) @ rest_worlds[other]
                        worlds[other] = worlds[current] @ local
                        stack.append(other)
        return worlds

    return {
        "blink_left": closed(("L",)),
        "blink_right": closed(("R",)),
        "blink": closed(("L", "R")),
    }


EYE_SQUEEZE = {
    "mood_happy": 0.76,
    "mood_confidentchestpuff": 0.84,
    "blink": 0.985,
    "blink_left": 0.985,
    "blink_right": 0.985,
}


def squeeze_eye_shapes(shapes, rest_actor, placed, side: str) -> None:
    """Shrink the posed eyeball toward its center so the iris stays behind the lid."""
    inv_placed = np.linalg.inv(placed[:3, :3])
    for name, scale in EYE_SQUEEZE.items():
        if name == "blink_left" and side != "L":
            continue
        if name == "blink_right" and side != "R":
            continue
        delta = shapes.get(name)
        posed = rest_actor if delta is None else rest_actor + (placed[:3, :3] @ delta.T).T
        center = posed.mean(axis=0)
        squeezed = center + (posed - center) * scale
        shapes[name] = (inv_placed @ (squeezed - rest_actor).T).T


def clear_lid_penetration(rest_verts, shapes, eye_balls, posed_eyes) -> None:
    """Push lid vertices back out when a baked pose sinks them into the eyeball."""
    for name, delta in list(shapes.items()):
        posed = rest_verts + delta
        blink = name.startswith("blink")
        changed = False
        for side in ("L", "R"):
            ball = eye_balls.get(side) or {}
            rest_eye = ball.get("verts")
            rest_center = ball.get("center")
            if rest_eye is None or rest_center is None:
                continue
            posed_eye = (posed_eyes.get(name) or {}).get(side, rest_eye)
            rest_center = np.asarray(rest_center, dtype=np.float64)
            rest_eye_all = np.asarray(rest_eye, dtype=np.float64)
            rest_eye = _outer_eye_verts(rest_eye_all, rest_center, side)
            posed_eye_all = np.asarray(posed_eye, dtype=np.float64)
            posed_center = posed_eye_all.mean(axis=0)
            rest_outward, _up, _axis = eye_axis(side)
            outer_ids = ((rest_eye_all - rest_center) @ rest_outward) > 0.0
            posed_outward = posed_eye_all[outer_ids].mean(axis=0) - posed_center if np.any(outer_ids) else rest_outward
            # Mood poses turn the head, so the rest sideways axis no longer points out of the eye.
            if float(np.linalg.norm(posed_outward)) < 1e-5:
                posed_outward = rest_outward
            else:
                posed_outward = posed_outward / np.linalg.norm(posed_outward)
            posed_eye = posed_eye_all[((posed_eye_all - posed_center) @ posed_outward) > 0.0]
            if len(posed_eye) == 0:
                posed_eye = posed_eye_all
            outward = posed_outward if not blink else rest_outward
            sample = posed
            sample_center = posed_center if not blink else rest_center
            near = np.linalg.norm(sample - sample_center, axis=1) < 0.20
            outer = ((sample - sample_center) @ outward) > 0.015
            ids = np.flatnonzero(near & outer)
            if len(ids) == 0:
                continue
            rest_dist = np.linalg.norm(rest_verts[ids] - rest_center, axis=1)
            rest_radius = _eye_surface_radius(rest_eye, rest_center, rest_verts[ids])
            posed_dist = np.linalg.norm(posed[ids] - posed_center, axis=1)
            posed_radius = _eye_surface_radius(posed_eye, posed_center, posed[ids])
            rest_depth = rest_radius - rest_dist
            posed_depth = posed_radius - posed_dist
            if blink:
                # A closed lid has to stay outside the eyeball. Rest depth is the open pose, so it is not the limit here.
                fix = posed_depth > 0.0015
                limit = 0.04
            else:
                fix = posed_depth > np.maximum(rest_depth, 0.0) + 0.0015
                limit = 0.04 if name in ("mood_happy", "mood_confidentchestpuff") else 0.004
            if not np.any(fix):
                continue
            chosen = ids[fix]
            pushed = _push_outside_eye(posed[chosen], posed_center, posed_eye)
            move = pushed - posed[chosen]
            length = np.linalg.norm(move, axis=1)
            scale = np.minimum(1.0, limit / np.maximum(length, 1e-8))
            posed[chosen] = posed[chosen] + move * scale[:, None]
            changed = True
        if changed:
            shapes[name] = posed - rest_verts


def _bone_under_actor(scene, name, actor_t):
    for tid in scene.transforms:
        if scene.name_of_go(scene.transforms[tid]["go"]) != name:
            continue
        current = tid
        seen = set()
        while current and current not in seen:
            if current == actor_t:
                return tid
            seen.add(current)
            current = scene.father.get(current) or 0
    return None


def blink_shapes(scene, mesh, bone_ids, verts_actor, item_name, inv_actor, rest_cache, placed, actor_t, eye_balls, actor_space=False, lid_swings=None, card_lower=False) -> dict:
    """Blink deltas. Skinned face meshes stay in renderer space; rigid cards use actor space."""
    if not wants_blink(item_name):
        return {}
    eyes = {}
    for side, bone in (("L", "eye_L_bnd_jnt"), ("R", "eye_R_bnd_jnt")):
        center = (eye_balls.get(side) or {}).get("center")
        if center is not None:
            eyes[side] = np.asarray(center, dtype=np.float64)
            continue
        tid = _bone_under_actor(scene, bone, actor_t)
        if tid is None:
            continue
        eyes[side] = (inv_actor @ scene.world_matrix(tid, rest_cache))[:3, 3]
    if len(eyes) < 2:
        return {}
    shapes = {}
    inv_placed = np.linalg.inv(placed[:3, :3])
    card = mesh["weights"] is None
    for side, label in (("L", "blink_left"), ("R", "blink_right")):
        eye_verts = (eye_balls.get(side) or {}).get("verts")
        if eye_verts is None:
            continue
        if card:
            other = eyes["R" if side == "L" else "L"]
            closer = np.linalg.norm(verts_actor - eyes[side], axis=1) <= np.linalg.norm(verts_actor - other, axis=1)
            if not np.any(closer):
                continue
            swings = (lid_swings or {}).get(side) or (0.0, 0.0)
            # Edge cards sit on the upper lash line. Bottom cards follow the lower lid.
            swing = swings[1] if card_lower else swings[0]
            delta_actor = card_blink_delta(verts_actor, eyes[side], swing, side, eye_verts)
            delta_actor[~closer] = 0
        else:
            upper, lower, corner = _lid_influences(mesh, bone_ids, scene, side)
            upper, lower = _assign_lid_corners(verts_actor, float(eyes[side][1]), upper, lower, corner)
            delta_actor = blink_delta(verts_actor, eyes[side], upper, lower, side, eye_verts)
        if float(np.max(np.linalg.norm(delta_actor, axis=1))) <= 0.001:
            continue
        shapes[label] = delta_actor if actor_space else (inv_placed @ delta_actor.T).T
    if shapes:
        combined = np.zeros_like(next(iter(shapes.values())))
        for label in ("blink_left", "blink_right"):
            if label in shapes:
                combined = combined + shapes[label]
        shapes["blink"] = combined
    return shapes


def image_from_texture(obj) -> Image.Image | None:
    try:
        tex = obj.read()
        image = tex.image
    except Exception:
        return None
    if image is None:
        return None
    return image.convert("RGBA")


def _mask_alpha(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    # Masks in this game are usually white-on-black in RGB, sometimes in alpha.
    rgb = arr[..., :3].max(axis=-1)
    alpha = arr[..., 3]
    if alpha.min() < 0.95 and alpha.mean() < 0.98:
        return alpha
    return rgb


def bake_custom_texture(scene: Scene, design, custom, size_hint: Image.Image | None) -> Image.Image | None:
    tree = design["tree"]
    section = (tree.get("sectionID") or "").lower()

    def tex_of(ref):
        ref = ref or {}
        obj = scene.resolve(ref.get("m_FileID") or 0, ref.get("m_PathID") or 0, "Texture2D")
        if obj is None:
            return None
        return image_from_texture(obj)

    masks = []
    pattern_key = (custom["pattern"] or "").lower()

    def same(a, b) -> bool:
        return (a or "").lower() == (b or "").lower()

    for entry in tree.get("patternSecondaries") or []:
        if same(entry.get("uID"), pattern_key):
            image = tex_of(entry.get("textureData"))
            if image is not None:
                masks.append((image, custom["secondary"]))
    for entry in tree.get("patternTertiaries") or []:
        if same(entry.get("uID"), pattern_key):
            image = tex_of(entry.get("textureData"))
            if image is not None:
                masks.append((image, custom["tertiary"]))
    for entry in tree.get("decals") or []:
        match = None
        for decal in custom["decals"]:
            if same(decal.get("id"), entry.get("uID")) and same(decal.get("section"), section):
                match = decal
                break
        if not match:
            continue
        image = tex_of(entry.get("textureData"))
        if image is not None:
            masks.append((image, _color(match["colour"])))
    for entry in tree.get("additionals") or []:
        match = None
        for const in custom["constants"]:
            if same(const.get("id"), entry.get("uID")) and same(const.get("section"), section):
                match = const
                break
        if not match:
            continue
        image = tex_of(entry.get("textureData"))
        if image is not None:
            masks.append((image, _color(match["colour"])))

    base = tex_of(tree.get("baseTexture"))
    if base is None and size_hint is not None:
        base = size_hint
    if base is None and not masks:
        return None
    width, height = (base or masks[0][0]).size
    canvas = np.empty((height, width, 4), dtype=np.float32)
    canvas[..., 0] = custom["main"][0]
    canvas[..., 1] = custom["main"][1]
    canvas[..., 2] = custom["main"][2]
    canvas[..., 3] = 1.0
    if base is not None:
        b = np.asarray(base.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        # If the base is a real albedo (not a flat mask), multiply it in.
        if b[..., :3].std() > 0.02:
            canvas[..., :3] *= b[..., :3]
            canvas[..., 3] = b[..., 3]
    for image, color in masks:
        mask = _mask_alpha(image.resize((width, height), Image.Resampling.BILINEAR))
        color_arr = np.array(color[:3], dtype=np.float32)
        m = mask[..., None]
        # Eyes keep the albedo's pupil: the mask picks the region, the albedo keeps the dark detail.
        if base is not None and b[..., :3].std() > 0.02:
            shade = b[..., :3].mean(axis=-1, keepdims=True)
            tint = color_arr * shade
        else:
            tint = color_arr
        canvas[..., :3] = canvas[..., :3] * (1 - m) + tint * m
    out = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def material_base_texture(scene: Scene, material_ref) -> Image.Image | None:
    if isinstance(material_ref, int):
        material_ref = {"m_FileID": 0, "m_PathID": material_ref}
    if not material_ref:
        return None
    mat = scene.resolve(material_ref.get("m_FileID") or 0, material_ref.get("m_PathID") or 0, "Material")
    if mat is None:
        return None
    try:
        tree = mat.read_typetree()
    except Exception:
        return None
    tex_envs = (tree.get("m_SavedProperties") or {}).get("m_TexEnvs") or []
    lookup = {name: env for name, env in tex_envs}
    for key in ("_Base_Texture", "_MainTex", "_BaseMap"):
        env = lookup.get(key)
        if not env:
            continue
        tex_ref = env.get("m_Texture") or {}
        path_id = tex_ref.get("m_PathID") or 0
        if not path_id:
            continue
        # fileID 0 is relative to the material's own asset file, not the player prefab.
        pointer = PPtr(
            m_FileID=tex_ref.get("m_FileID") or 0,
            m_PathID=path_id,
            assetsfile=mat.assets_file,
        )
        try:
            tex = pointer.deref()
        except Exception:
            tex = None
        if tex is not None and tex.type.name == "Texture2D":
            return image_from_texture(tex)
    return None


class GltfWriter:
    def __init__(self):
        self.buf = bytearray()
        self.views = []
        self.accessors = []
        self.nodes = []
        self.meshes = []
        self.skins = []
        self.materials = []
        self.textures = []
        self.images = []
        self.samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        self.animations = []
        self.mesh_nodes = []

    def _align(self, n=4):
        while len(self.buf) % n:
            self.buf.append(0)

    def add_accessor(self, array: np.ndarray, component: int, type_str: str, target: int | None = None) -> int:
        array = np.ascontiguousarray(array)
        self._align(4)
        start = len(self.buf)
        self.buf += array.tobytes()
        view = {"buffer": 0, "byteOffset": start, "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.views.append(view)
        acc = {
            "bufferView": len(self.views) - 1,
            "componentType": component,
            "count": int(array.shape[0]),
            "type": type_str,
        }
        if type_str == "VEC3" and array.size:
            acc["min"] = array.min(axis=0).astype(float).tolist()
            acc["max"] = array.max(axis=0).astype(float).tolist()
        if type_str == "SCALAR" and array.size:
            acc["min"] = [float(array.min())]
            acc["max"] = [float(array.max())]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add_image(self, image: Image.Image, name: str) -> int:
        import io

        handle = io.BytesIO()
        image.save(handle, format="PNG")
        blob = handle.getvalue()
        self._align(4)
        start = len(self.buf)
        self.buf += blob
        self.views.append({"buffer": 0, "byteOffset": start, "byteLength": len(blob)})
        self.images.append({"bufferView": len(self.views) - 1, "mimeType": "image/png", "name": name})
        self.textures.append({"sampler": 0, "source": len(self.images) - 1, "name": name})
        return len(self.textures) - 1

    def add_material(self, name: str, image: Image.Image | None, factor) -> int:
        mat = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [factor[0], factor[1], factor[2], factor[3]],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85,
            },
        }
        if image is not None:
            pixels = np.asarray(image.convert("RGBA"))
            # Blender's FBX importer turns any 32-bit image into a transparent material,
            # and those materials ignore depth, so the scarf and glasses pop behind the body.
            image = Image.fromarray(pixels[..., :3], "RGB")
            tex = self.add_image(image, name)
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex}
        self.materials.append(mat)
        return len(self.materials) - 1

    def save(self, path: Path, scene_nodes: list):
        gltf = {
            "asset": {"version": "2.0", "generator": "AmberIsleAvatarExport"},
            "scene": 0,
            "scenes": [{"nodes": scene_nodes, "name": "AmberIsleAvatar"}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "skins": self.skins,
            "materials": self.materials,
            "textures": self.textures,
            "images": self.images,
            "samplers": self.samplers,
            "animations": self.animations,
            "accessors": self.accessors,
            "bufferViews": self.views,
            "buffers": [{"byteLength": len(self.buf)}],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        bin_path = path.with_suffix(".bin")
        bin_path.write_bytes(self.buf)
        gltf["buffers"][0]["uri"] = bin_path.name
        path.write_text(json.dumps(gltf), encoding="utf-8")


def rel_path(scene: Scene, transform_id: int, root: int) -> str:
    names = []
    cur = transform_id
    seen = set()
    while cur and cur != root and cur not in seen:
        seen.add(cur)
        names.append(scene.name_of_go(scene.transforms[cur]["go"]))
        cur = scene.father.get(cur) or 0
    return "/".join(reversed(names))


def apply_pose(scene: Scene, rig_ids, path_to_id, pose) -> dict:
    locals_ = {}
    for tid in rig_ids:
        src = scene.transforms[tid]
        locals_[tid] = {"pos": src["pos"], "rot": src["rot"], "scale": src["scale"]}
    for path_hash, override in pose.items():
        # resolved by caller via tos
        pass
    for path, override in pose.items():
        tid = path_to_id.get(path)
        if tid is None:
            continue
        slot = locals_[tid]
        if "pos" in override:
            slot["pos"] = tuple(override["pos"])
        if "rot" in override:
            q = override["rot"]
            n = math_norm(q)
            if n > 1e-6:
                slot["rot"] = tuple(c / n for c in q)
        if "scale" in override:
            slot["scale"] = tuple(override["scale"])
    worlds = {}

    def world(tid):
        if tid in worlds:
            return worlds[tid]
        local = locals_[tid]
        m = trs_matrix(local["pos"], local["rot"], local["scale"])
        father = scene.father.get(tid) or 0
        if father in locals_:
            m = world(father) @ m
        elif father in scene.transforms:
            # parent outside the posed rig keeps its rest world
            m = scene.world_matrix(father, worlds) @ m
        worlds[tid] = m
        return m

    for tid in rig_ids:
        world(tid)
    return worlds


# The game only authors A, E, I, O, U, and M. The tongue is bound to the jaw, so the
# remaining VRChat visemes are filled from those mouth poses.
MISSING_VISEMES = {
    "vrc.v_ff": {"vrc.v_pp": 0.75, "vrc.v_ih": 0.15},
    "vrc.v_th": {"vrc.v_aa": 0.22, "vrc.v_ih": 0.28},
    "vrc.v_dd": {"vrc.v_ih": 0.40, "vrc.v_e": 0.15},
    "vrc.v_kk": {"vrc.v_aa": 0.35, "vrc.v_ih": 0.15},
    "vrc.v_ch": {"vrc.v_ou": 0.45, "vrc.v_ih": 0.25},
    "vrc.v_ss": {"vrc.v_ih": 0.55, "vrc.v_e": 0.20},
    "vrc.v_nn": {"vrc.v_ih": 0.35, "vrc.v_e": 0.10},
    "vrc.v_rr": {"vrc.v_ou": 0.55, "vrc.v_oh": 0.15},
}


def add_missing_visemes(shapes: dict) -> None:
    for name, parts in MISSING_VISEMES.items():
        if name in shapes:
            continue
        delta = None
        for source, weight in parts.items():
            if source not in shapes:
                continue
            piece = shapes[source] * weight
            delta = piece if delta is None else delta + piece
        if delta is not None:
            shapes[name] = delta


def math_norm(q) -> float:
    return float(sum(c * c for c in q) ** 0.5)


def puppet_mouth_pose(scene: Scene, rig_ids, yawn_worlds: dict, rest_cache: dict) -> dict:
    """Open the jaw and lower mouth, and leave the upper mouth and the rest of the head at rest."""
    names = {tid: scene.name_of_go(scene.transforms[tid]["go"]) for tid in rig_ids}
    jaw = next((tid for tid, name in names.items() if name == "jaw_C_bnd_jnt"), None)
    if jaw is None or jaw not in yawn_worlds:
        return {tid: scene.world_matrix(tid, rest_cache) for tid in rig_ids}
    rest = {tid: scene.world_matrix(tid, rest_cache) for tid in rig_ids}
    father = scene.father.get(jaw) or 0
    parent_yawn = yawn_worlds.get(father)
    if parent_yawn is None:
        parent_yawn = scene.world_matrix(father, rest_cache) if father in scene.transforms else np.eye(4)
    parent_rest = rest.get(father)
    if parent_rest is None:
        parent_rest = scene.world_matrix(father, rest_cache) if father in scene.transforms else np.eye(4)
    jaw_local = np.linalg.inv(parent_yawn) @ yawn_worlds[jaw]
    worlds = dict(rest)
    worlds[jaw] = parent_rest @ jaw_local

    kids = defaultdict(list)
    rig = set(rig_ids)
    for tid in rig_ids:
        parent = scene.father.get(tid) or 0
        if parent in rig:
            kids[parent].append(tid)

    stack = list(kids[jaw])
    while stack:
        tid = stack.pop()
        parent = scene.father[tid]
        local = np.linalg.inv(rest[parent]) @ rest[tid]
        worlds[tid] = worlds[parent] @ local
        stack.extend(kids[tid])

    # Upper teeth and the upper lip are children of the jaw, so put them back.
    stack = [tid for tid, name in names.items() if "mouth_" in name and "_upper_" in name]
    seen = set()
    while stack:
        tid = stack.pop()
        if tid in seen:
            continue
        seen.add(tid)
        worlds[tid] = rest[tid]
        stack.extend(kids[tid])
    return worlds


def jaw_open_time(scene: Scene, decoded: ClipCurves, tos: dict, id_of_path: dict, jaw_tid: int) -> float:
    """Pick the yawn frame where the jaw has rotated furthest from rest."""
    rest = scene.transforms[jaw_tid]["rot"]
    best_t = decoded.start
    best = -1.0
    for t in sample_times(decoded):
        pose = {}
        for path_hash, override in decoded.pose_at(float(t)).items():
            path = tos.get(path_hash)
            if path:
                pose[path] = override
        jaw_path = next((path for path, tid in id_of_path.items() if tid == jaw_tid), None)
        rot = pose.get(jaw_path, {}).get("rot", rest) if jaw_path else rest
        dot = abs(sum(a * b for a, b in zip(rest, rot)))
        dot = min(1.0, dot)
        angle = 2.0 * float(np.arccos(dot))
        if angle > best:
            best = angle
            best_t = float(t)
    return best_t


def build(scene: Scene, selection, custom, clips: dict, out_dir: Path):
    rest_cache = {}
    actor_t = selection["actor_t"]
    rig_ids = [tid for tid in selection["rig"] if tid != actor_t or True]
    # Export every transform under the actor so accessories parent correctly.
    path_of = {tid: rel_path(scene, tid, actor_t) for tid in selection["rig"] if tid != actor_t}
    id_of_path = {}
    for tid, path in path_of.items():
        id_of_path.setdefault(path, tid)
    tos = selection["tos"]
    hash_to_id = {}
    for h, path in tos.items():
        tid = id_of_path.get(path)
        if tid:
            hash_to_id[h] = tid

    renderers = list(iter_renderers(scene, selection))
    log(f"Selected parts: {len(renderers)} meshes, avatar {selection['avatar_name']}")
    for item in renderers:
        parent = scene.father.get(item["transform"]) or 0
        parent_name = scene.name_of_go(scene.transforms[parent]["go"]) if parent in scene.transforms else ""
        log(f"  {item['kind'][:4]} {item['name']}  parent={parent_name}")

    designs = {d["go"]: d for d in scene.designs}
    posed = {}
    jaw_tid = next((tid for tid, path in path_of.items() if path.endswith("jaw_C_bnd_jnt") or path.endswith("/Jaw")), None)
    for anim_name, (label, tree) in clips.items():
        if not label:
            continue
        decoded = ClipCurves(tree)
        t = decoded.stop if decoded.stop > decoded.start else decoded.start
        if label == "yawn" and jaw_tid is not None:
            t = jaw_open_time(scene, decoded, tos, id_of_path, jaw_tid)
        pose = {}
        for path_hash, override in decoded.pose_at(t).items():
            path = tos.get(path_hash)
            if path:
                pose[path] = override
        posed[label] = apply_pose(scene, list(path_of), id_of_path, pose)
        if label == "yawn":
            log(f"  yawn sampled at {t:.3f}s")
    if "yawn" in posed:
        posed["mouth_open"] = puppet_mouth_pose(scene, list(path_of), posed["yawn"], rest_cache)
        log("  mouth_open built from the jaw and lower mouth")
    rest_worlds = {tid: scene.world_matrix(tid, rest_cache) for tid in selection["rig"]}
    posed.update(blink_bone_poses(scene, selection["rig"], rest_worlds, measure_eye_balls(scene, renderers, np.linalg.inv(scene.world_matrix(actor_t, rest_cache)), rest_cache, actor_t), scene.world_matrix(actor_t, rest_cache)))
    log("  blink built by rotating the eyelid bones over each eye")

    # Node order: actor root, then bones in stable order.
    bone_order = [tid for tid, path in sorted(path_of.items(), key=lambda kv: kv[1])]
    writer = GltfWriter()
    node_of = {}
    bone_names = set()
    writer.nodes.append({"name": "Armature", "children": [], "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]})
    armature_node = 0
    for tid in bone_order:
        local = scene.transforms[tid]
        pos = flip_pos(local["pos"])
        rot = flip_quat(local["rot"])
        node = {
            "name": unique_name(scene.name_of_go(scene.transforms[tid]["go"]), bone_names),
            "translation": [pos[0], pos[1], pos[2]],
            "rotation": [rot[0], rot[1], rot[2], rot[3]],
            "scale": list(local["scale"]),
            "children": [],
        }
        # stash transform id
        node_of[tid] = len(writer.nodes)
        writer.nodes.append(node)
    for tid in bone_order:
        father = scene.father.get(tid) or 0
        parent = node_of.get(father, armature_node)
        writer.nodes[parent].setdefault("children", []).append(node_of[tid])

    joint_nodes = [node_of[tid] for tid in bone_order]
    actor_world = scene.world_matrix(actor_t, rest_cache)
    inv_actor = np.linalg.inv(actor_world)
    gltf_world = gltf_worlds(scene, actor_t, bone_order)
    drift = 0.0
    for tid in bone_order[:12]:
        unity_rel = convert_matrix(inv_actor @ scene.world_matrix(tid, rest_cache))
        drift = max(drift, float(np.max(np.abs(unity_rel - gltf_world[tid]))))
    log(f"Axis-conversion check: {drift:.6f}")
    # glTF stores matrices column-major, so transpose the row-major inverse.
    ibm = [np.linalg.inv(gltf_world[tid]).T for tid in bone_order]
    ibm_np = np.stack(ibm).astype(np.float32) if ibm else np.zeros((0, 4, 4), np.float32)
    ibm_acc = writer.add_accessor(ibm_np.reshape(-1, 16), 5126, "MAT4") if len(ibm) else None
    skin_index = 0
    if ibm_acc is not None:
        writer.skins.append({"name": "Armature", "inverseBindMatrices": ibm_acc, "joints": joint_nodes, "skeleton": armature_node})

    used_names = set()
    significant = []
    deform = deform_bones(scene, renderers)
    head_bone = head_bone_id(scene, deform)
    eye_balls = measure_eye_balls(scene, renderers, inv_actor, rest_cache, actor_t)
    log(f"Eye radius left {eye_balls['L']['radius']:.4f} right {eye_balls['R']['radius']:.4f}")
    lid_swings = {}
    posed_eyes = {}
    for item in renderers:
        lowered = item["name"].lower()
        if "head_" not in lowered or not lowered.endswith("_geo") or "horn" in lowered or "eye" in lowered or "lash" in lowered:
            continue
        mesh = extract_mesh(item["mesh_obj"])
        if mesh is None or mesh["weights"] is None:
            continue
        placed = inv_actor @ scene.world_matrix(item["transform"], rest_cache)
        verts_arm = (placed @ _hom(mesh["verts"]).T).T[:, :3]
        for side in ("L", "R"):
            center = (eye_balls.get(side) or {}).get("center")
            if center is None:
                continue
            upper, lower, corner = _lid_influences(mesh, item["bones"], scene, side)
            upper, lower = _assign_lid_corners(verts_arm, float(center[1]), upper, lower, corner)
            lid_swings[side] = (
                lid_blink_swing(verts_arm, center, upper, True, side),
                lid_blink_swing(verts_arm, center, lower, False, side),
            )
        if any(abs(swing) > 0.05 for pair in lid_swings.values() for swing in pair):
            break
        lid_swings = {}
    for item in renderers:
        lowered = item["name"].lower()
        side = "L" if "geometry_eye_left" in lowered else "R" if "geometry_eye_right" in lowered else None
        if side is None or item["kind"] != "SkinnedMeshRenderer":
            continue
        mesh = extract_mesh(item["mesh_obj"])
        if mesh is None:
            continue
        renderer_world = scene.world_matrix(item["transform"], rest_cache)
        shapes = bake_visemes(scene, mesh, item["bones"], rest_cache, poses_for_mesh(item["name"], posed), renderer_world)
        if shapes.get("_error") is not None:
            continue
        placed = inv_actor @ renderer_world
        # Viseme deltas are renderer-local. These eye renderers sit on the actor axes.
        squeeze_eye_shapes(shapes, eye_balls[side]["verts"], placed, side)
        for label, delta in shapes.items():
            posed_eyes.setdefault(label, {})[side] = eye_balls[side]["verts"] + (placed[:3, :3] @ delta.T).T
    log(
        "Blink swing left "
        f"{lid_swings.get('L', (0, 0))[0]:.3f}/{lid_swings.get('L', (0, 0))[1]:.3f} right "
        f"{lid_swings.get('R', (0, 0))[0]:.3f}/{lid_swings.get('R', (0, 0))[1]:.3f}"
    )
    for item in renderers:
        mesh = extract_mesh(item["mesh_obj"])
        if mesh is None:
            continue
        renderer_world = scene.world_matrix(item["transform"], rest_cache)
        if item["kind"] == "SkinnedMeshRenderer" and mesh["bindposes"] and len(mesh["bindposes"]) == len(item["bones"]):
            placed = inv_actor @ renderer_world
            verts_arm = (placed @ _hom(mesh["verts"]).T).T[:, :3]
            normals_arm = None
            if mesh["normals"] is not None:
                n = (placed[:3, :3] @ mesh["normals"].T).T
                normals_arm = n
            # A mirrored renderer (one eye, some lids) flips winding on its own.
            rewind = not is_mirrored(placed)
            if not rewind:
                log(f"  mirrored skin {item['name']}")
            shapes = bake_visemes(scene, mesh, item["bones"], rest_cache, poses_for_mesh(item["name"], posed), renderer_world)
            err = shapes.pop("_error", None)
            if err:
                log(f"  blendshape skip {item['name']}: bind pose error {err:.4f}")
                shapes = {}
            if shapes and is_face_mesh(item["name"]):
                add_missing_visemes(shapes)
            eye_side = "L" if "geometry_eye_left" in item["name"].lower() else "R" if "geometry_eye_right" in item["name"].lower() else None
            if eye_side is not None:
                squeeze_eye_shapes(shapes, verts_arm, placed, eye_side)
            lowered = item["name"].lower()
            if "eye" not in lowered and ("lash" in lowered or "head" in lowered):
                clear_lid_penetration(verts_arm, shapes, eye_balls, posed_eyes)
            keep_shapes = _significant_shapes(shapes)
            mesh_node = _write_skinned(
                writer,
                item,
                verts_arm,
                normals_arm,
                mesh,
                keep_shapes,
                joint_nodes,
                bone_order,
                skin_index,
                scene,
                designs,
                custom,
                used_names,
                rewind,
            )
            writer.nodes[armature_node]["children"].append(mesh_node)
            if keep_shapes:
                significant.append(item["name"])
        else:
            # Skin the accessory to the animated bone it follows, so yawn and mood poses can be blendshapes.
            # Card lashes follow the eyelid targets. Those targets stay parented to the lower eyelid bones.
            lash_target, lash_eye = lash_follow(scene, item["transform"], actor_t)
            carrier = lash_target if lash_target is not None else accessory_carrier(scene, item["transform"], deform, head_bone, rest_cache)
            skin_bone = lash_target if lash_target is not None else carrier
            joint = bone_order.index(skin_bone) if skin_bone in bone_order else None
            if joint is None:
                parent = node_of.get(item["transform"])
                if parent is None:
                    continue
                if is_mirrored(renderer_world):
                    log(f"  mirrored mesh {item['name']}")
                mesh_node = _write_static(
                    writer,
                    item,
                    mesh,
                    scene,
                    designs,
                    custom,
                    used_names,
                    rewind=not is_mirrored(renderer_world),
                )
                writer.nodes[parent].setdefault("children", []).append(mesh_node)
                continue
            placed = inv_actor @ renderer_world
            verts_arm = (placed @ _hom(mesh["verts"]).T).T[:, :3]
            normals_arm = None
            if mesh["normals"] is not None:
                normals_arm = (placed[:3, :3] @ mesh["normals"].T).T
            rewind = not is_mirrored(placed)
            if is_mirrored(renderer_world):
                log(f"  mirrored mesh {item['name']}")
            posed_renderers = {
                label: carried_world(scene, renderer_world, carrier, worlds, rest_cache)
                for label, worlds in poses_for_mesh(item["name"], posed).items()
            }
            shapes = bake_rigid_poses(mesh["verts"], renderer_world, posed_renderers, actor_world)
            if lash_target is not None:
                # The lower-lid target rotates the whole card, which lifts the back of the lash into the upper lid.
                keep_card_lashes_level(verts_arm, shapes, eye_balls)
            keep_shapes = _significant_shapes(shapes)
            mesh_node = _write_skinned(
                writer,
                item,
                verts_arm,
                normals_arm,
                mesh,
                keep_shapes,
                joint_nodes,
                bone_order,
                skin_index,
                scene,
                designs,
                custom,
                used_names,
                rewind,
                rigid_joint=joint,
            )
            writer.nodes[armature_node]["children"].append(mesh_node)
            if keep_shapes:
                significant.append(item["name"])

    log(f"Blendshapes on: {', '.join(significant) if significant else 'none'}")
    _write_animations(writer, scene, selection, clips, node_of, id_of_path, tos)
    gltf_path = out_dir / "avatar.gltf"
    writer.save(gltf_path, [armature_node])
    return gltf_path


def _eye_poke(eye: np.ndarray, head: np.ndarray, outward: np.ndarray) -> tuple[float, int]:
    """How far the outer eyeball sits past the nearby lid, and how many samples do that."""
    center = eye.mean(axis=0)
    outer = eye[((eye - center) @ outward) > 0.025]
    lid = head[np.linalg.norm(head - center, axis=1) < 0.17]
    worst = 0.0
    count = 0
    for point in outer:
        window = lid[(np.abs(lid[:, 1] - point[1]) < 0.02) & (np.abs(lid[:, 2] - point[2]) < 0.02)]
        if len(window) == 0:
            poke = 0.02
        else:
            poke = float((point - center) @ outward) - float(np.max((window - center) @ outward))
        if poke > 0.0015:
            count += 1
            worst = max(worst, poke)
    return worst, count


def cover_squint_lids(gltf_path: Path) -> None:
    """Push squinting lids back out over the eyeball before moving the eye."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {node["name"]: doc["meshes"][node["mesh"]] for node in doc["nodes"] if node.get("mesh") is not None}
    head_mesh = meshes.get("Player_LHerb_Head_1_Geo")
    if head_mesh is None:
        return
    head, _tris, head_prims = _mesh_triangles(doc, blob, head_mesh)
    names = head_mesh.get("extras", {}).get("targetNames") or []
    eyes = []
    for eye_name, outward in (
        ("Player_LHerb_Head_1_Geometry_Eye_Left", np.array([1.0, 0.0, 0.0])),
        ("Player_LHerb_Head_1_Geometry_Eye_Right", np.array([-1.0, 0.0, 0.0])),
    ):
        eye_mesh = meshes.get(eye_name)
        if eye_mesh is None:
            continue
        eye, _eye_tris, eye_prims = _mesh_triangles(doc, blob, eye_mesh)
        eyes.append((eye_name, eye, eye_mesh, eye_prims, outward))
    for shape_name in ("mood_happy", "mood_confidentchestpuff"):
        if shape_name not in names:
            continue
        posed = head + _read_gltf_vec3(doc, blob, head_prims[0]["targets"][names.index(shape_name)]["POSITION"])
        changed = False
        for eye_name, eye, eye_mesh, eye_prims, outward in eyes:
            eye_names = eye_mesh.get("extras", {}).get("targetNames") or []
            posed_eye = eye
            if shape_name in eye_names:
                posed_eye = eye + _read_gltf_vec3(doc, blob, eye_prims[0]["targets"][eye_names.index(shape_name)]["POSITION"])
            center = posed_eye.mean(axis=0)
            near = np.linalg.norm(posed - center, axis=1) < 0.16
            outer = ((posed - center) @ outward) > 0.0
            ids = np.flatnonzero(near & outer)
            if len(ids) == 0:
                continue
            outer_eye = posed_eye[((posed_eye - center) @ outward) > 0.0]
            offset = posed[ids] - center
            distance = np.linalg.norm(offset, axis=1)
            direction = offset / np.maximum(distance, 1e-8)[:, None]
            radius = np.max(direction @ (outer_eye - center).T, axis=1) + 0.002
            short = radius - distance
            push = short > 0.001
            if not np.any(push):
                continue
            posed[ids[push]] = posed[ids[push]] + direction[push] * np.minimum(short[push], 0.035)[:, None]
            changed = True
            log(f"  covered {eye_name} lids on {shape_name} verts {int(push.sum())}")
        if changed:
            delta = posed - head
            for prim in head_prims:
                target = prim["targets"][names.index(shape_name)]
                if "POSITION" in target:
                    _write_gltf_vec3(blob, doc, target["POSITION"], delta)
    bin_path.write_bytes(blob)


def overlap_blink(gltf_path: Path) -> None:
    """Close the last gap so the upper and lower lids meet over the eyeball."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {node["name"]: doc["meshes"][node["mesh"]] for node in doc["nodes"] if node.get("mesh") is not None}
    for mesh_name in ("Player_LHerb_Head_1_Geo", "Player_LHerb_Head_1_Eyelash_Geo"):
        mesh = meshes.get(mesh_name)
        if mesh is None:
            continue
        names = mesh.get("extras", {}).get("targetNames") or []
        for prim in mesh["primitives"]:
            for shape_name in ("blink", "blink_left", "blink_right"):
                if shape_name not in names:
                    continue
                target = prim["targets"][names.index(shape_name)]
                if "POSITION" not in target:
                    continue
                delta = _read_gltf_vec3(doc, blob, target["POSITION"])
                _write_gltf_vec3(blob, doc, target["POSITION"], delta * 1.08)
        log(f"  overlapped {mesh_name} blink")
    bin_path.write_bytes(blob)


def seal_blink_slit(gltf_path: Path) -> None:
    """Bring the closed lid rims together so the eyeball does not show through the blink."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {node["name"]: doc["meshes"][node["mesh"]] for node in doc["nodes"] if node.get("mesh") is not None}
    eyes = []
    for eye_name, outward in (
        ("Player_LHerb_Head_1_Geometry_Eye_Left", np.array([1.0, 0.0, 0.0])),
        ("Player_LHerb_Head_1_Geometry_Eye_Right", np.array([-1.0, 0.0, 0.0])),
    ):
        eye_mesh = meshes.get(eye_name)
        if eye_mesh is None:
            continue
        eye, _tris, _prims = _mesh_triangles(doc, blob, eye_mesh)
        eyes.append((eye.mean(axis=0), outward))
    if len(eyes) < 2:
        return
    for mesh_name in ("Player_LHerb_Head_1_Geo", "Player_LHerb_Head_1_Eyelash_Geo"):
        mesh = meshes.get(mesh_name)
        if mesh is None:
            continue
        rest, _tris, prims = _mesh_triangles(doc, blob, mesh)
        names = mesh.get("extras", {}).get("targetNames") or []
        for shape_name, sides in (("blink", (0, 1)), ("blink_left", (0,)), ("blink_right", (1,))):
            if shape_name not in names:
                continue
            posed = rest + _read_gltf_vec3(doc, blob, prims[0]["targets"][names.index(shape_name)]["POSITION"])
            moved = np.linalg.norm(posed - rest, axis=1) > 0.003
            changed = False
            for side in sides:
                center, outward = eyes[side]
                near = np.linalg.norm(rest - center, axis=1) < 0.15
                outer = ((rest - center) @ outward) > 0.02
                ids = np.flatnonzero(near & outer & moved)
                if len(ids) == 0:
                    continue
                upper = ids[rest[ids, 1] >= center[1]]
                lower = ids[rest[ids, 1] < center[1]]
                if len(upper) == 0 or len(lower) == 0:
                    continue
                # The visible slit is the outer rim, not the lid verts that already meet.
                upper_cut = np.percentile((posed[upper] - center) @ outward, 55)
                lower_cut = np.percentile((posed[lower] - center) @ outward, 55)
                upper_rim = upper[((posed[upper] - center) @ outward) >= upper_cut]
                lower_rim = lower[((posed[lower] - center) @ outward) >= lower_cut]
                if len(upper_rim) == 0 or len(lower_rim) == 0:
                    continue
                gap = float(np.median(posed[upper_rim, 1]) - np.median(posed[lower_rim, 1]))
                if gap <= 0.002:
                    continue
                shift = min(0.03, gap * 0.5 + 0.003)
                posed[upper_rim, 1] -= shift
                posed[lower_rim, 1] += shift
                changed = True
                log(f"  sealed {mesh_name} {shape_name} gap {gap:.3f}")
            if not changed:
                continue
            delta = posed - rest
            for prim in prims:
                target = prim["targets"][names.index(shape_name)]
                if "POSITION" in target:
                    _write_gltf_vec3(blob, doc, target["POSITION"], delta)
    bin_path.write_bytes(blob)


def cover_blink_lids(gltf_path: Path) -> None:
    """Keep the closed blink lids outside the eyeball without changing the close axis."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {node["name"]: doc["meshes"][node["mesh"]] for node in doc["nodes"] if node.get("mesh") is not None}
    eyes = []
    for eye_name, outward in (
        ("Player_LHerb_Head_1_Geometry_Eye_Left", np.array([1.0, 0.0, 0.0])),
        ("Player_LHerb_Head_1_Geometry_Eye_Right", np.array([-1.0, 0.0, 0.0])),
    ):
        eye_mesh = meshes.get(eye_name)
        if eye_mesh is None:
            continue
        eye, _tris, _prims = _mesh_triangles(doc, blob, eye_mesh)
        eyes.append((eye, eye.mean(axis=0), outward))
    if len(eyes) < 2:
        return
    for mesh_name in ("Player_LHerb_Head_1_Geo", "Player_LHerb_Head_1_Eyelash_Geo"):
        mesh = meshes.get(mesh_name)
        if mesh is None:
            continue
        rest, _tris, prims = _mesh_triangles(doc, blob, mesh)
        names = mesh.get("extras", {}).get("targetNames") or []
        for shape_name, sides in (("blink", (0, 1)), ("blink_left", (0,)), ("blink_right", (1,))):
            if shape_name not in names:
                continue
            posed = rest + _read_gltf_vec3(doc, blob, prims[0]["targets"][names.index(shape_name)]["POSITION"])
            moved = np.linalg.norm(posed - rest, axis=1) > 0.003
            changed = False
            for side in sides:
                eye, center, outward = eyes[side]
                near = np.linalg.norm(posed - center, axis=1) < 0.16
                ids = np.flatnonzero(near & moved)
                if len(ids) == 0:
                    continue
                outer_eye = eye[((eye - center) @ outward) > 0.0]
                offset = posed[ids] - center
                distance = np.linalg.norm(offset, axis=1)
                direction = offset / np.maximum(distance, 1e-8)[:, None]
                radius = np.max(direction @ (outer_eye - center).T, axis=1) + 0.002
                short = radius - distance
                push = short > 0.0008
                if not np.any(push):
                    continue
                posed[ids[push]] = posed[ids[push]] + direction[push] * np.minimum(short[push], 0.03)[:, None]
                changed = True
            if not changed:
                continue
            delta = posed - rest
            for prim in prims:
                target = prim["targets"][names.index(shape_name)]
                if "POSITION" in target:
                    _write_gltf_vec3(blob, doc, target["POSITION"], delta)
            log(f"  covered {mesh_name} {shape_name}")
    bin_path.write_bytes(blob)


def cover_smile_lids(gltf_path: Path) -> None:
    """Smile keeps the eye open. Push only the lid edge that sinks into the eyeball."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {node["name"]: doc["meshes"][node["mesh"]] for node in doc["nodes"] if node.get("mesh") is not None}
    head_mesh = meshes.get("Player_LHerb_Head_1_Geo")
    if head_mesh is None or "mood_smile" not in (head_mesh.get("extras", {}).get("targetNames") or []):
        return
    head, _tris, head_prims = _mesh_triangles(doc, blob, head_mesh)
    names = head_mesh.get("extras", {}).get("targetNames") or []
    posed = head + _read_gltf_vec3(doc, blob, head_prims[0]["targets"][names.index("mood_smile")]["POSITION"])
    changed = False
    for eye_name, outward in (
        ("Player_LHerb_Head_1_Geometry_Eye_Left", np.array([1.0, 0.0, 0.0])),
        ("Player_LHerb_Head_1_Geometry_Eye_Right", np.array([-1.0, 0.0, 0.0])),
    ):
        eye_mesh = meshes.get(eye_name)
        if eye_mesh is None:
            continue
        eye, _eye_tris, _eye_prims = _mesh_triangles(doc, blob, eye_mesh)
        center = eye.mean(axis=0)
        near = np.linalg.norm(head - center, axis=1) < 0.15
        rim = near & (((head - center) @ outward) > 0.01)
        ids = np.flatnonzero(rim)
        if len(ids) == 0:
            continue
        outer_eye = eye[((eye - center) @ outward) > 0.0]
        rest_depth = _eye_surface_radius(outer_eye, center, head[ids]) - np.linalg.norm(head[ids] - center, axis=1)
        posed_depth = _eye_surface_radius(outer_eye, center, posed[ids]) - np.linalg.norm(posed[ids] - center, axis=1)
        fix = posed_depth > np.maximum(rest_depth, 0.0) + 0.001
        if not np.any(fix):
            continue
        chosen = ids[fix]
        pushed = _push_outside_eye(posed[chosen], center, outer_eye, margin=0.0018)
        move = pushed - posed[chosen]
        length = np.linalg.norm(move, axis=1)
        scale = np.minimum(1.0, 0.012 / np.maximum(length, 1e-8))
        posed[chosen] = posed[chosen] + move * scale[:, None]
        changed = True
        log(f"  covered smile lid on {eye_name} verts {int(fix.sum())}")
    if changed:
        delta = posed - head
        for prim in head_prims:
            target = prim["targets"][names.index("mood_smile")]
            if "POSITION" in target:
                _write_gltf_vec3(blob, doc, target["POSITION"], delta)
        bin_path.write_bytes(blob)


def seat_blink_cards(gltf_path: Path) -> None:
    """Keep each card lash on the lid that closes, including the lid's rotation."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {}
    for node in doc["nodes"]:
        if node.get("mesh") is None:
            continue
        meshes[node["name"]] = doc["meshes"][node["mesh"]]
    head_mesh = meshes.get("Player_LHerb_Head_1_Geo")
    if head_mesh is None:
        return
    head, _tris, head_prims = _mesh_triangles(doc, blob, head_mesh)
    head_names = head_mesh.get("extras", {}).get("targetNames") or []
    cards = (
        ("Player_Eyelash_4_Geo", np.array([1.0, 0.0, 0.0])),
        ("Player_Eyelash_4_Geo_2", np.array([-1.0, 0.0, 0.0])),
    )
    blinks = ("blink", "blink_left", "blink_right")
    for card_name, outward in cards:
        card_mesh = meshes.get(card_name)
        if card_mesh is None:
            continue
        card, _card_tris, card_prims = _mesh_triangles(doc, blob, card_mesh)
        card_names = card_mesh.get("extras", {}).get("targetNames") or []
        side_blinks = blinks if outward[0] > 0.0 else ("blink", "blink_right")
        if outward[0] > 0.0:
            side_blinks = ("blink", "blink_left")
        eye_name = "Player_LHerb_Head_1_Geometry_Eye_Left" if outward[0] > 0.0 else "Player_LHerb_Head_1_Geometry_Eye_Right"
        eye_mesh = meshes.get(eye_name)
        if eye_mesh is None:
            continue
        eye, _eye_tris, _eye_prims = _mesh_triangles(doc, blob, eye_mesh)
        eye_center = eye.mean(axis=0)
        up = np.array([0.0, 1.0, 0.0])
        # Same close axis the eyelid bones use: top lid down, bottom lid up.
        axis = np.cross(outward, up)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        attach = card[np.argmin(np.linalg.norm(head[:, None, :] - card[None, :, :], axis=2).min(axis=0))]
        relative = attach - eye_center
        angle = float(np.arctan2(relative @ up, relative @ outward))
        swing = float(np.clip(0.0 - angle, -1.35, 1.35))
        for shape_name in side_blinks:
            if shape_name not in card_names:
                continue
            seated = _rotate_around_axis(card, eye_center, axis, swing)
            # Keep the rotated card on the outside of the eyeball, then back on the closed lid.
            offset = seated - eye_center
            distance = np.linalg.norm(offset, axis=1)
            outer_eye = eye[((eye - eye_center) @ outward) > 0.0]
            direction = offset / np.maximum(distance, 1e-8)[:, None]
            radius = np.max(direction @ (outer_eye - eye_center).T, axis=1) + 0.002
            short = radius - distance
            if float(np.max(short)) > 0.0:
                seated = seated + outward * float(np.max(short))
            head_shape = shape_name if shape_name in head_names else "blink"
            if head_shape in head_names:
                posed_head = head + _read_gltf_vec3(doc, blob, head_prims[0]["targets"][head_names.index(head_shape)]["POSITION"])
                rest_clear = float(np.median([np.linalg.norm(head - p, axis=1).min() for p in card]))
                posed_clear = float(np.median([np.linalg.norm(posed_head - p, axis=1).min() for p in seated]))
                seated = seated - outward * (posed_clear - rest_clear)
            delta = seated - card
            for prim in card_prims:
                target = prim["targets"][card_names.index(shape_name)]
                if "POSITION" in target:
                    _write_gltf_vec3(blob, doc, target["POSITION"], delta)
            log(f"  seated {card_name} on {shape_name} by {swing:.3f}")
    bin_path.write_bytes(blob)


def _gltf_accessor_offset(doc, index: int) -> tuple[int, int]:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    return offset, acc["count"] * width


def _read_gltf_vec3(doc, blob, index: int) -> np.ndarray:
    offset, count = _gltf_accessor_offset(doc, index)
    return np.frombuffer(blob, dtype=np.float32, count=count, offset=offset).reshape(-1, 3).astype(np.float64)


def _write_gltf_vec3(blob, doc, index: int, values: np.ndarray) -> None:
    offset, count = _gltf_accessor_offset(doc, index)
    data = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if data.size != count:
        raise RuntimeError("Blendshape write size changed")
    blob[offset : offset + data.nbytes] = data.tobytes()


def _mesh_triangles(doc, blob, mesh: dict) -> tuple[np.ndarray, np.ndarray, list]:
    positions = None
    triangles = []
    shape_prims = []
    for prim in mesh["primitives"]:
        pos = _read_gltf_vec3(doc, blob, prim["attributes"]["POSITION"])
        if positions is None:
            positions = pos
        idx = doc["accessors"][prim["indices"]]
        view = doc["bufferViews"][idx["bufferView"]]
        offset = view.get("byteOffset", 0) + idx.get("byteOffset", 0)
        dtype = {5123: np.uint16, 5125: np.uint32}[idx["componentType"]]
        triangles.append(np.frombuffer(blob, dtype=dtype, count=idx["count"], offset=offset).reshape(-1, 3).astype(np.int32))
        shape_prims.append(prim)
    return positions, np.vstack(triangles), shape_prims


def _visible_eye_count(eye: np.ndarray, head: np.ndarray, triangles: np.ndarray, outward: np.ndarray) -> int:
    center = eye.mean(axis=0)
    outer = eye[((eye - center) @ outward) > 0.02]
    v0 = head[triangles[:, 0]]
    v1 = head[triangles[:, 1]]
    v2 = head[triangles[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    visible = 0
    for origin in outer:
        pvec = np.cross(outward, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        ok = np.abs(det) > 1e-10
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        tvec = origin - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qvec = np.cross(tvec, e1)
        v = np.einsum("j,ij->i", outward, qvec) * inv
        t = np.einsum("ij,ij->i", e2, qvec) * inv
        hit = ok & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.0 + 1e-5) & (t > 1e-4)
        if not np.any(hit):
            visible += 1
    return visible


def tuck_squint_eyes(gltf_path: Path) -> None:
    """Mood squints can leave the eyeball outside the lid. Slide that eye back in."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    bin_path = gltf_path.parent / doc["buffers"][0]["uri"]
    blob = bytearray(bin_path.read_bytes())
    meshes = {}
    for node in doc["nodes"]:
        if node.get("mesh") is None:
            continue
        meshes[node["name"]] = doc["meshes"][node["mesh"]]
    head_mesh = meshes.get("Player_LHerb_Head_1_Geo")
    if head_mesh is None:
        return
    head, _head_tris, head_prims = _mesh_triangles(doc, blob, head_mesh)
    head_names = head_mesh.get("extras", {}).get("targetNames") or []
    eyes = (
        ("L", "Player_LHerb_Head_1_Geometry_Eye_Left", np.array([1.0, 0.0, 0.0])),
        ("R", "Player_LHerb_Head_1_Geometry_Eye_Right", np.array([-1.0, 0.0, 0.0])),
    )
    for side, eye_name, outward in eyes:
        eye_mesh = meshes.get(eye_name)
        if eye_mesh is None:
            continue
        eye, _tris, eye_prims = _mesh_triangles(doc, blob, eye_mesh)
        eye_names = eye_mesh.get("extras", {}).get("targetNames") or []
        for shape_index, shape_name in enumerate(eye_names):
            if shape_name not in head_names:
                continue
            # Only the squints the lids fail to cover. Other moods keep the authored eye.
            if shape_name not in ("mood_happy", "mood_confidentchestpuff"):
                continue
            eye_target = eye_prims[0]["targets"][shape_index]
            head_target = head_prims[0]["targets"][head_names.index(shape_name)]
            if "POSITION" not in eye_target or "POSITION" not in head_target:
                continue
            eye_delta = _read_gltf_vec3(doc, blob, eye_target["POSITION"])
            head_delta = _read_gltf_vec3(doc, blob, head_target["POSITION"])
            posed_eye = eye + eye_delta
            posed_head = head + head_delta
            poke, count = _eye_poke(posed_eye, posed_head, outward)
            if poke <= 0.003:
                continue
            # Slide only far enough to put the eyeball back behind the squint.
            limit = min(0.035, poke + 0.004)
            tuck = 0.0
            for step in np.linspace(0.002, limit, 12):
                moved = posed_eye - outward * step
                moved_poke, _moved_count = _eye_poke(moved, posed_head, outward)
                tuck = float(step)
                if moved_poke <= 0.0015:
                    break
            if tuck <= 0.0:
                continue
            eye_delta = eye_delta - outward * tuck
            for prim in eye_prims:
                target = prim["targets"][shape_index]
                if "POSITION" in target:
                    _write_gltf_vec3(blob, doc, target["POSITION"], eye_delta)
            log(f"  tucked {eye_name} on {shape_name} by {tuck:.3f} from poke {poke:.3f}")
    bin_path.write_bytes(blob)


def unique_name(name: str, used: set) -> str:
    return _unique(name, used)


def _significant_shapes(shapes: dict) -> dict:
    keep = {}
    for name, delta in shapes.items():
        if float(np.max(np.linalg.norm(delta, axis=1))) > 0.001:
            keep[name] = delta
    if any(name.startswith("vrc.v_") for name in keep):
        sample = next(iter(keep.values()))
        keep["vrc.v_sil"] = np.zeros_like(sample)
    return keep


def _rigid_joint_index(transform, bone_order, scene) -> int | None:
    current = transform
    seen = set()
    while current and current not in seen:
        seen.add(current)
        if current in bone_order:
            return bone_order.index(current)
        current = scene.father.get(current) or 0
    return None


def _hom(verts):
    return np.concatenate([verts, np.ones((len(verts), 1))], axis=1)


def convert_matrix(m: np.ndarray) -> np.ndarray:
    """Mirror a Unity matrix across X so it lines up with flip_pos/flip_quat locals."""
    s = np.diag([-1.0, 1.0, 1.0, 1.0])
    return s @ m @ s


def gltf_worlds(scene: Scene, actor_t: int, bone_order) -> dict:
    worlds = {actor_t: np.eye(4)}
    pending = list(bone_order)
    guard = 0
    while pending and guard < 10:
        guard += 1
        next_pending = []
        for tid in pending:
            father = scene.father.get(tid) or 0
            if father not in worlds:
                next_pending.append(tid)
                continue
            local = scene.transforms[tid]
            m = trs_matrix(flip_pos(local["pos"]), flip_quat(local["rot"]), local["scale"])
            worlds[tid] = worlds[father] @ m
        pending = next_pending
    if pending:
        raise RuntimeError(f"{len(pending)} bones were not parented to the actor")
    return worlds


def rigid_follow_joint(scene: Scene, mesh_name: str, bone_order) -> int | None:
    """Eyes ship with no weights. Bind them to the bone that should carry them. The tongue uses its jaw index when that data is present."""
    lower = mesh_name.lower()
    bone = None
    if "geometry_eye_left" in lower:
        bone = "eye_L_bnd_jnt"
    elif "geometry_eye_right" in lower:
        bone = "eye_R_bnd_jnt"
    elif "tongue" in lower:
        bone = "jaw_C_bnd_jnt"
    if bone is None:
        return None
    for index, tid in enumerate(bone_order):
        if scene.name_of_go(scene.transforms[tid]["go"]) == bone:
            return index
    log(f"  {mesh_name} has no {bone}; leaving it on the first joint")
    return None


def _write_skinned(writer, item, verts, normals, mesh, shapes, joint_nodes, bone_order, skin_index, scene, designs, custom, used_names, rewind=True, rigid_joint=None):
    name = _unique(item["name"], used_names)
    prims = []
    shape_names = sorted(shapes, key=shape_sort_key)
    targets = []
    for shape in shape_names:
        delta = flip_vec3(shapes[shape]).astype(np.float32)
        targets.append({"POSITION": writer.add_accessor(delta, 5126, "VEC3")})
    v_gltf = flip_vec3(verts).astype(np.float32)
    pos_acc = writer.add_accessor(v_gltf, 5126, "VEC3")
    bone_index = {tid: i for i, tid in enumerate(bone_order)}
    joints = np.zeros((len(verts), 4), dtype=np.uint16)
    weights = np.zeros((len(verts), 4), dtype=np.float32)
    follow = rigid_joint if rigid_joint is not None else rigid_follow_joint(scene, item["name"], bone_order)
    # Eye meshes are weighted to the root or the head, and the tongue can be weighted off the jaw.
    # Bind those meshes to the bones VRChat and the face poses actually use.
    if (
        follow is None
        and rigid_joint is None
        and mesh["indices"] is not None
        and mesh["weights"] is not None
        and rigid_follow_joint(scene, item["name"], bone_order) is None
    ):
        follow = None
    if follow is not None:
        joints[:, 0] = follow
        weights[:, 0] = 1.0
    elif mesh["indices"] is not None:
        for k in range(4):
            src = mesh["indices"][:, k]
            mapped = np.array([bone_index.get(item["bones"][i], 0) if 0 <= i < len(item["bones"]) else 0 for i in src], dtype=np.uint16)
            joints[:, k] = mapped
            weights[:, k] = mesh["weights"][:, k]
        zero = weights.sum(axis=1) <= 1e-8
        weights[zero, 0] = 1.0
        wsum = weights.sum(axis=1, keepdims=True)
        weights /= wsum
    else:
        # A zero-weight skin collapses the mesh on import.
        weights[:, 0] = 1.0
    for sub_i, tris in enumerate(mesh["triangles"]):
        if len(tris) == 0:
            continue
        image, factor = _look(scene, item, sub_i, designs, custom)
        if image is not None and mesh["uvs"] is not None:
            tris = drop_hidden_triangles(tris, mesh["uvs"], image)
        if len(tris) == 0:
            continue
        idx = outward_indices(tris, rewind)
        prim = {
            "attributes": {
                "POSITION": pos_acc,
                "JOINTS_0": writer.add_accessor(joints, 5123, "VEC4"),
                "WEIGHTS_0": writer.add_accessor(weights, 5126, "VEC4"),
            },
            "indices": writer.add_accessor(idx, 5125, "SCALAR"),
            "mode": 4,
        }
        if normals is not None:
            n = flip_vec3(normals).astype(np.float32)
            if not rewind:
                n = -n
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            ln[ln == 0] = 1
            prim["attributes"]["NORMAL"] = writer.add_accessor(n / ln, 5126, "VEC3")
        if mesh["uvs"] is not None:
            uv = np.array(mesh["uvs"], dtype=np.float32)
            uv[:, 1] = 1.0 - uv[:, 1]
            prim["attributes"]["TEXCOORD_0"] = writer.add_accessor(uv, 5126, "VEC2")
        if targets:
            prim["targets"] = targets
        prim["material"] = writer.add_material(f"{name}_{sub_i}", image, factor)
        prims.append(prim)
    mesh_def = {"name": name, "primitives": prims}
    if shape_names:
        mesh_def["extras"] = {"targetNames": shape_names}
        mesh_def["weights"] = [0] * len(shape_names)
    writer.meshes.append(mesh_def)
    node = {"name": name, "mesh": len(writer.meshes) - 1, "skin": skin_index}
    writer.nodes.append(node)
    return len(writer.nodes) - 1


def _write_static(writer, item, mesh, scene, designs, custom, used_names, rewind=True):
    name = _unique(item["name"], used_names)
    prims = []
    v = flip_vec3(mesh["verts"]).astype(np.float32)
    pos_acc = writer.add_accessor(v, 5126, "VEC3")
    for sub_i, tris in enumerate(mesh["triangles"]):
        if len(tris) == 0:
            continue
        image, factor = _look(scene, item, sub_i, designs, custom)
        if image is not None and mesh["uvs"] is not None:
            tris = drop_hidden_triangles(tris, mesh["uvs"], image)
        if len(tris) == 0:
            continue
        idx = outward_indices(tris, rewind)
        prim = {"attributes": {"POSITION": pos_acc}, "indices": writer.add_accessor(idx, 5125, "SCALAR"), "mode": 4}
        if mesh["uvs"] is not None:
            uv = np.array(mesh["uvs"], dtype=np.float32)
            uv[:, 1] = 1.0 - uv[:, 1]
            prim["attributes"]["TEXCOORD_0"] = writer.add_accessor(uv, 5126, "VEC2")
        if mesh["normals"] is not None:
            n = flip_vec3(mesh["normals"][:, :3]).astype(np.float32)
            if not rewind:
                n = -n
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            ln[ln == 0] = 1
            prim["attributes"]["NORMAL"] = writer.add_accessor(n / ln, 5126, "VEC3")
        prim["material"] = writer.add_material(f"{name}_{sub_i}", image, factor)
        prims.append(prim)
    writer.meshes.append({"name": name, "primitives": prims})
    node = {"name": name, "mesh": len(writer.meshes) - 1}
    writer.nodes.append(node)
    return len(writer.nodes) - 1


def _unique(name, used):
    base = sanitize(name)
    candidate = base
    i = 2
    while candidate in used:
        candidate = f"{base}_{i}"
        i += 1
    used.add(candidate)
    return candidate


def _solid_color(color) -> Image.Image:
    # Same encoding as the body bake, so a flat part matches the body instead of
    # going through glTF's linear baseColorFactor and coming out lighter.
    pixel = tuple(int(max(0.0, min(255.0, round(channel * 255.0)))) for channel in color[:3])
    return Image.new("RGB", (4, 4), pixel)


def _look(scene, item, sub_i, designs, custom):
    factor = (1, 1, 1, 1)
    base = None
    mats = item["materials"]
    if sub_i < len(mats):
        base = material_base_texture(scene, mats[sub_i])
    design = designs.get(item["go"])
    if design is not None:
        baked = bake_custom_texture(scene, design, custom, base)
        if baked is not None:
            # The bake already includes the save colours. A factor would tint it again.
            return baked, factor
    if base is not None:
        return base, factor
    return _solid_color(custom["main"]), factor


def _write_animations(writer, scene, selection, clips, node_of, id_of_path, tos):
    for anim_name, (label, tree) in clips.items():
        if label:
            continue  # phoneme, already baked
        decoded = ClipCurves(tree)
        times = sample_times(decoded)
        if len(times) == 0:
            continue
        # Collect per-node tracks
        tracks = {}
        poses = [decoded.pose_at(float(t)) for t in times]
        paths = {}
        for path_hash in poses[0]:
            path = tos.get(path_hash & 0xFFFFFFFF) or tos.get(path_hash)
            if path and path in id_of_path:
                paths[path_hash] = path
        for path_hash, path in paths.items():
            tid = id_of_path[path]
            node = node_of.get(tid)
            if node is None:
                continue
            rest = scene.transforms[tid]
            has_pos = any("pos" in p.get(path_hash, {}) for p in poses)
            has_rot = any("rot" in p.get(path_hash, {}) for p in poses)
            has_scale = any("scale" in p.get(path_hash, {}) for p in poses)
            if has_pos:
                values = []
                for p in poses:
                    pos = p.get(path_hash, {}).get("pos", rest["pos"])
                    values.append(flip_pos(pos))
                tracks.setdefault(node, {})["translation"] = np.array(values, dtype=np.float32)
            if has_rot:
                values = []
                for p in poses:
                    rot = p.get(path_hash, {}).get("rot", rest["rot"])
                    n = math_norm(rot) or 1.0
                    rot = tuple(c / n for c in rot)
                    values.append(flip_quat(rot))
                tracks.setdefault(node, {})["rotation"] = np.array(values, dtype=np.float32)
            if has_scale:
                values = []
                for p in poses:
                    values.append(p.get(path_hash, {}).get("scale", rest["scale"]))
                tracks.setdefault(node, {})["scale"] = np.array(values, dtype=np.float32)
        if not tracks:
            log(f"  no curves mapped for {anim_name}")
            continue
        time_acc = writer.add_accessor(times.astype(np.float32), 5126, "SCALAR")
        channels = []
        samplers = []
        for node, props in tracks.items():
            for prop, values in props.items():
                acc = writer.add_accessor(values, 5126, "VEC4" if prop == "rotation" else "VEC3")
                samplers.append({"input": time_acc, "output": acc, "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": prop}})
        safe = sanitize(Path(anim_name).stem)
        writer.animations.append({"name": safe, "samplers": samplers, "channels": channels})
        log(f"  animation {safe}: {len(times)} frames, {len(channels)} channels")


def load_clips(bundle_dir: Path, index: dict, species: str, head: str):
    folder = SPECIES_ANIM_FOLDER[species]
    head_folder = head.replace("Head", "Head ")
    prefix = f"Assets/_Main/Content/Characters/Assets/Player/{folder}/{head_folder}/Animations/Exported/"
    folded = {key.lower(): key for key in index}
    wanted = [(name, "") for name in BODY_ANIMS] + [(name, label) for name, label in PHONEMES]
    wanted.append(("Emote_Yawn.anim", "yawn"))
    for key in index:
        clip_name = Path(key).name
        if not key.lower().startswith(prefix.lower()):
            continue
        if clip_name.startswith("Mood_") and clip_name.endswith("_Pose.anim"):
            label = "mood_" + clip_name[len("Mood_") : -len("_Pose.anim")].lower()
            wanted.append((clip_name, label))
    loaded_envs = {}
    clips = {}
    for name, label in wanted:
        key = folded.get((prefix + name).lower(), prefix + name)
        bundle = index.get(key)
        if not bundle:
            log(f"  missing animation {key}")
            continue
        if bundle not in loaded_envs:
            loaded_envs[bundle] = UnityPy.load(str(bundle_dir / bundle))
        env = loaded_envs[bundle]
        if key not in env.container:
            log(f"  container missing {key}")
            continue
        clips[name] = (label, env.container[key].read_typetree())
    return clips


def write_readme(out_dir: Path, custom: dict, selection: dict):
    text = f"""# Amber Isle avatar

Species: {selection['species']}
Head: {selection['head']}
Pattern: {custom['pattern']}
Avatar rig in the game: {selection['avatar_name']}

This folder is the raw export. `avatar.gltf` keeps the game skeleton, bone names, and eyelid bones. The eyes are weighted to `eye_L_bnd_jnt` and `eye_R_bnd_jnt`, and the tongue is weighted to `jaw_C_bnd_jnt`.

For Unity and VRChat, run `prepare_unity.py` on this folder. That writes `avatar_unity.fbx` with the Unity bone names. The raw eyelid bones stay, so they can still be animated.

The mesh blendshapes named `vrc.v_*` are visemes. The game authors A, E, I, O, U, and M. The tongue follows the jaw, and the other VRChat visemes are filled from those mouth poses. `vrc.v_sil` is rest. `yawn` is the yawn clip, which also moves the head and body. `mouth_open` opens the jaw and lower mouth only. `blink_left` and `blink_right` rotate each lid over the eye, and `blink` closes both. `mood_*` shapes are the game's mood poses, baked onto every mesh those poses move, including horns, lashes, and accessories.

Colours and decals are baked into the textures from the save. Clothing uses the game textures. This is a personal export of a game you own; don't redistribute the model.
"""
    (out_dir / "README.txt").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Export an Amber Isle character to glTF")
    parser.add_argument("--save", type=Path, default=None, help="Save file. Defaults to the Windows save when it exists.")
    parser.add_argument("--game", type=Path, default=None, help="Game folder. Defaults to the Windows install when it exists.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.save is None:
        args.save = default_save()
    if args.game is None:
        args.game = default_game()
    if not args.save.exists():
        raise SystemExit(f"Save not found: {args.save}")
    bundle_dir = args.game / BUNDLE_DIR_REL
    if not bundle_dir.exists():
        raise SystemExit(f"Game bundles not found: {bundle_dir}")

    custom = load_save(args.save)
    species = custom["selected"].get("Species", "character")
    head = custom["selected"].get("Head", "Head1")
    out_dir = args.out or (Path(__file__).resolve().parent / "out" / f"{species}_{head}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Save {args.save.name}: {species} {head}, pattern {custom['pattern']}")
    for section, uid in custom["selected"].items():
        log(f"  {section} = {uid}")

    log("Loading player prefab...")
    player_bundle = find_player_bundle(bundle_dir)
    env = UnityPy.load(str(player_bundle))
    scene = Scene(env)
    scene.library = AssetLibrary(bundle_dir, env)
    selection = select_character(scene, custom)
    log(f"Actor {scene.name_of_go(selection['actor_go'])}")

    index = anim_index(bundle_dir, Path(__file__).resolve().parent / "cache" / "anim_index.json")
    log("Loading animations...")
    clips = load_clips(bundle_dir, index, species, head)
    gltf = build(scene, selection, custom, clips, out_dir)
    manifest = {
        "species": species,
        "head": head,
        "pattern": custom["pattern"],
        "selected": custom["selected"],
        "colours": {"main": custom["main"], "secondary": custom["secondary"], "tertiary": custom["tertiary"]},
        "avatar": selection["avatar_name"],
        "enabledOptionObjects": selection["on"],
    }
    (out_dir / "character.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_readme(out_dir, custom, selection)
    log(f"Wrote {gltf}")
    log("Run prepare_unity.py to build the Unity/VRChat FBX.")


if __name__ == "__main__":
    main()
