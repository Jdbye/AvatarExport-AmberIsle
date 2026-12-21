# Amber Isle avatar export

Reads your Amber Isle save and the local game files, then writes the equipped player character as a skinned glTF complete with clothing and accessories. This file can be further processed into an fbx file by the second script, ready to import into Unity for use as a VRChat avatar.

# This is vibe coded. You have been warned.
## It was made for personal use and has not been tested with every possible game character, and may or may not work with yours. If it doesn't work for you, feel free to post an issue and provide your save file for debugging.
## Now, onto the AI generated readme.

The game does not store blendshapes. Facial phonemes are bone animations, and the exporter bakes them into VRChat viseme blendshapes (`vrc.v_aa`, `vrc.v_e`, `vrc.v_ih`, `vrc.v_oh`, `vrc.v_ou`, `vrc.v_pp`, plus a rest pose `vrc.v_sil`). The tongue follows the jaw. The game has no separate clips for `vrc.v_ff`, `vrc.v_th`, `vrc.v_dd`, `vrc.v_kk`, `vrc.v_ch`, `vrc.v_ss`, `vrc.v_nn`, or `vrc.v_rr`, so those shapes are filled from the authored mouth poses. The mood poses are baked as `mood_*` shapes on every mesh those poses move. The yawn clip is baked as `yawn`, and `mouth_open` is a jaw-only open. `blink_left` and `blink_right` close each eye. Idle, walk, run, and a few emotes are included as clips. Body colours, the selected pattern, and decals are baked into textures.

Step 1 writes the model with the game skeleton. It does not need Blender.

```powershell
python3 export_avatar.py
python3 export_avatar.py --game "D:\Games\Steam\steamapps\common\Amber Isle" --save "$env:USERPROFILE\AppData\LocalLow\Ambertail Games\Amber Isle\Save_0.sav"
```

On Windows the script automatically detects the Steam install and `Save_0.sav` when those paths exist. `--game` and `--save` allow you to manually specify them them. If the Windows paths are missing, it also checks the same install under `/mnt/d`, then a `GameData` folder and `SaveData\Save_0.sav` next to the script.

Step 2 prepares that rig for Unity and VRChat, then writes an FBX with Blender:

```powershell
python3 prepare_unity.py
python3 prepare_unity.py out\LargeHerbivore_Head1\avatar.gltf
```

The raw glTF weights each eye to its eye bone and the tongue to the jaw. Card lashes follow the eyelid targets, which the game parents to the lower eyelid bones. Step 2 renames the body, eye, and finger bones to the names Unity's avatar mapper looks for, renames the tail bones `Tail00` onward, groups the brow bones under `EyebrowLeft` and `EyebrowRight`, the wrinkle bones under `EyebrowWrinkle`, and the eyelash targets under `EyelashLeft` and `EyelashRight`, merges the in-between bones on the limbs, spine, and neck, merges the last forearm bone into LowerArm so Hand is the first child of LowerArm, starts each foot bone at the ankle, opens a square hip joint into a V, points the hips up and the thighs down, aligns the eye bones with the head, turns the wing bones toward the wings, and lines UpperChest up with Chest. Accessory bones that shared a mesh name are renamed, because Unity Apply copies a pose onto the first transform with that name and was moving the wings, bandana, and bracelet. It merges the face and horn meshes into one `HeadMesh` object. Unity needs the `Head` bone name to stay unique, so the mesh object is `HeadMesh`. It also parents loose accessories onto the animated bones and removes unused sockets. The `global` and `local` bones stay, renamed to `Root` and `Local`, because the body clips animate them. The raw eyelid bones stay, so they can be used for custom animation. Blinking is `blink`, plus `blink_left` and `blink_right`. Node scale is baked to 100%. Mouth and eyebrow bones stay, so they can still be used for custom animation. `--blender` selects the Blender executable. `--no-fbx` writes `avatar_unity.gltf` and skips FBX.

Output goes to `out\<Species>_<Head>\`:

- `avatar.gltf` and `avatar.bin`, the raw model
- `avatar_unity.gltf`, the prepared rig
- `avatar_unity.fbx`, the Unity copy
- `README.txt` and `README_unity.txt`

The dinosaur proportions may not pass Unity's Humanoid check. If Configure fails, import the FBX as Generic. VRChat blinking uses the `blink` blendshape. `blink_left` and `blink_right` are there for eye tracking. The raw eyelid bones remain on the rig for custom animation. Expression blendshapes are on `HeadMesh` and on the body and accessory meshes those poses move, so those matching shapes need to be driven together by animations. Visemes are on `HeadMesh`.

This is a personal export of a game you own. Don't redistribute the model.
