# PlateToAOVs (PTA)

<sub>Formerly *LiveActionAOVs*, renamed to avoid confusion with [LiveActionAOV](https://github.com/lettidude/LiveActionAOV), a different open-source tool with a similar goal (mattes, depth, normals, camera track, splat clean plate). Worth a look too!</sub>

**AOVs from live-action plates, ready for Nuke.** Pick a plate, check who is who, press Generate:
every frame comes out as one multi-layer EXR with

| layer | what | made with |
|---|---|---|
| `N` | camera-space normals | Sapiens2 on people, MoGe-3 on the set, flicker removed with RAFT |
| `depth.Z`, `P` | metric depth and position (camera space) | Video Depth Anything (metric), or Depth Pro 2 / DVD |
| `Pworld` + `<name>_camera.nk` + `.ply` | world position, a layout camera for Nuke, a point cloud | Depth Anything 3 (optional, 1.3) |
| `A`, `alpha_<n>.A` | alpha of what you selected, and one per number | MatAnyone 2, or LTX-2.5 Alpha Gen |
| `albedo` | base color | Cosmos DiffusionRenderer (NVIDIA), or Marigold |
| `people.id` | 0 = nobody, then one number per person or object | SAM 3.1 + SAM 2.1 |

It is a desktop app (PySide6), not a ComfyUI workflow: the models are loaded one at a time and
called directly in Python, so a 24 GB card is enough. For MoGe-3, LTX-2.5 and SAM 3.1, PTA uses
ComfyUI's implementation, imported **as a library** (no server, no web UI).

![PlateToAOVs on a military plate: plate, segmentation, normals, depth, albedo, alpha](docs/military_aovs.jpg)

**Two alpha modes.** *Selection* (MatAnyone 2) mattes exactly what you selected on page 1: here the
two soldiers and their rifles, one layer per number. *Foreground* (LTX) is "automatic": the model
decides by itself what the foreground is. It has no prompt or mask input, so you cannot choose what
it keeps.

![Alpha: plate, Selection (MatAnyone 2), Foreground (LTX)](docs/military_alpha.jpg)

<sub>Plate: [ActionVFX](https://www.actionvfx.com). One frame of a 50-frame shot, every pass in the same EXR.</sub>

## Requirements

- Windows 10 / 11, an NVIDIA GPU with **24 GB** of VRAM, a recent driver. Smaller cards: pick 16, 12
  or 8 GB in *Advanced settings > GPU memory* (long shots then go through in smaller pieces)
- [git](https://git-scm.com), and [uv](https://docs.astral.sh/uv/) or Python 3.13
- ~50 GB of disk for the models (~80 GB with Cosmos); the ones you already have in ComfyUI are reused
- room for the cache next to your plate: ~50 MB per 2K frame (a few GB per shot)

## Install

1. `git clone https://github.com/Mariolepipe/PlateToAOVs.git` (or *Code > Download ZIP*, then extract it).
2. **`setup.bat`** creates the app's own Python environment (`.venv`, your ComfyUI one is not
   touched) with PyTorch 2.12 + CUDA 13.0, then:
   - finds your ComfyUI (desktop app, portable, git clone…) and reuses its `models` folders,
     **or** downloads ComfyUI `v0.39.2` into `vendor/ComfyUI` if you have none;
   - downloads the official code of Sapiens2, Video Depth Anything, SAM 2.1, MatAnyone 2 and
     Materia into `vendor/`;
   - writes what it found to `config.json` (edit it to add model folders; `install/config.example.json`
     shows the format) and puts a **PlateToAOVs** shortcut on your Desktop and in the folder;
   - checks the install at the end (GPU, EXR reading, interface).
3. Start the app with the **PlateToAOVs** shortcut. The **Models** window lists what each pass needs, shows what is already on
   your PC and downloads the rest with one click. It opens at start-up when something is missing,
   and from *Models* at the bottom right of the app.

   ![Models window](docs/ui_6_models.jpg)

   Two models are **gated** (LTX-2.5 and Cosmos): their
   authors want you to accept their license first. Log in on their Hugging Face page (linked in the
   window), accept the license, create a READ token at
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and paste it when the app
   asks: that is how Hugging Face knows the download comes from an account that accepted the
   license. PTA does not save the token (tick *Remember* to let Hugging Face keep it, like ComfyUI does).

### Models

PTA ships no weights, and **the models are not covered by PTA's GPL-3.0 license**. Each one keeps
its own license, which applies to **you** when you download and run it: some are non-commercial,
some are gated, and LTX has a revenue limit. Read them before using PTA on paid work (see also
[License](#license)).

| used for | model | where |
|---|---|---|
| finding people and objects | SAM 3.1 | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) (SAM License) |
| tracking them | SAM 2.1 Hiera Large | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (Apache-2.0) |
| people mask, people normals | Sapiens2 1b seg + normal | [facebook/sapiens2](https://huggingface.co/collections/facebook/sapiens2) (`sapiens2-seg-1b`, `sapiens2-normal-1b`, Sapiens2 License) |
| set normals, camera | MoGe-3 ViT-G | [Comfy-Org/MoGe](https://huggingface.co/Comfy-Org/MoGe) (`moge_3_vitg_fp16`), from [microsoft/MoGe](https://github.com/microsoft/MoGe) (MIT) |
| depth | Video Depth Anything, metric, Large | [depth-anything/Metric-Video-Depth-Anything-Large](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large) (CC-BY-NC-4.0, non-commercial) |
| alpha: Selection | MatAnyone 2 | [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) (S-Lab License, non-commercial) |
| alpha: Foreground | LTX-2.5 distilled int8, Gemma text encoder, VAE | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) ([LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), free under $10M annual revenue, gated) |
| alpha: Foreground | LTX-2.5 IC-LoRA Alpha Gen | [Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen) (LTX-2.x Community License, gated) |
| albedo | Cosmos DiffusionRenderer inverse 7B + tokenizer | [nvidia/Diffusion_Renderer_Inverse_Cosmos_7B](https://huggingface.co/nvidia/Diffusion_Renderer_Inverse_Cosmos_7B), [nvidia/Cosmos-1.0-Tokenizer-CV8x8x8](https://huggingface.co/nvidia/Cosmos-1.0-Tokenizer-CV8x8x8) (NVIDIA Open Model License, gated) |
| albedo (lighter) | Marigold IID appearance | [prs-eth/marigold-iid-appearance-v1-1](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) (CreativeML Open RAIL++-M, downloaded on first use) |

**Optional newer models (1.2, 1.3).** The ones above stay the default. These are offered in the
Models window, and you pick them in the app: Depth Pro 2 or DVD next to the depth pass, Depth Anything 3
with *Camera and point cloud* under it, the tracker in Advanced settings. Each one downloads its own
code into `vendor/` the first time.

| used for | model | where |
|---|---|---|
| depth | Depth Pro 2 (Apple), S / B / L / H+ | [apple/DepthPro2](https://huggingface.co/apple/DepthPro2), weights from Apple's site (Apple research license, non-commercial) |
| depth | DVD 1.1 (Wan 2.1 1.3B as a depth model), relative, brought to MoGe's metres | [FayeHongfeiZhang/DVD](https://huggingface.co/FayeHongfeiZhang/DVD) (CC BY-NC 4.0, non-commercial) + [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) (Apache-2.0) |
| following people (instead of SAM 2.1) | SAM 3.1 multiplex tracker, experimental | [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) (SAM License, gated). Falls back to SAM 2.1 if it cannot load |
| camera, world P, point cloud (1.3) | Depth Anything 3, nested giant-large 1.1, ray pose | [depth-anything/DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1), code [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) (CC BY-NC 4.0 weights, non-commercial) |

### What is in the folder

| | |
|---|---|
| `setup.bat` | installs everything, then makes the **PlateToAOVs** shortcut: the only file you need |
| `pta/` | the app |
| `scripts/` | `run.bat` (same as the shortcut), `run_debug.bat` (with a console, to see everything it prints), `run_cli.bat` (batch mode), `make_shortcut.bat` (the shortcut again), `seamcheck.bat`, `camtest.bat` |
| `install/` | library lists (`requirements.lock.txt` = the tested versions) and an example `config.json` |
| `cosmos/` | plan B for Cosmos: NVIDIA's own code in WSL |
| `docs/`, `tests/` | pictures of this page, tests with fake models |

Written by `setup.bat` and not in git: `.venv/` (the app's Python), `vendor/` (the models' code),
`config.json`, the shortcut.

## Use

The app has two pages, like [Sammie-Roto](https://github.com/Zarxrax/Sammie-Roto).

### 1 · Segmentation

Drop one frame of the plate on the viewer, or click it to browse (EXR, PNG, JPG… or a folder), or a video (.mov, .mp4, .mxf…: turned once into
16-bit PNG frames numbered from 1001, in a `<name>_frames` folder next to it), its color space (sRGB, linear, ACEScg)
and, if you want, the frame range. It loads in the background: you can start right away.

![Start: drop a plate on the viewer; CPU, RAM, GPU and VRAM under the timeline](docs/ui_0_start.jpg)

**Find** (SAM 3.1) finds what you type, in English, comma separated (for example `person`, or
`person, car, house`), then SAM 2.1 tracks each one through the shot. Each one gets a number and a color.

![Find everyone: two people, numbered](docs/ui_1_find.jpg)

**Select with clicks** fixes or adds what Find missed. Pick who in the list next to the button, then
click on the frame: **left click = add, right click = remove**, the result shows at once. On someone
Find already found, a left click adds the part under it (here the rifle of the soldier at the back)
and everyone else stays as found. *New person* / *New object* add what Find did not see. Each frame
you click on becomes a keyframe, and **Propagate** tracks everyone through the shot, forward and
backward from them. Wrong further on? Go there, click, Propagate.

![Select with clicks: a left click adds the rifle to person 1](docs/ui_2_clicks.jpg)

**Same as** merges two numbers into one: one number, one alpha, one `people.id`. Use it for what a
person holds: if Find gives a rifle its own number (`person, rifle`), set it to *Same as* the soldier
holding it. Keep what belongs together on one number, since two numbers that touch are matted
separately.

![Same as: each rifle merged with the soldier who holds it](docs/ui_3_same_as.jpg)

What is not a person (a rifle, a car, a house) is an **object**: tracked and matted the same way, but
with MoGe normals instead of a Sapiens body crop. Untick a number to leave it out, and type a name next
to it if you want: the EXR header `people/names` maps each `people.id` value to its name. **Clear
all** starts again from nothing. Then **Next: AOVs**.

### 2 · AOVs

Tick the passes, press **Generate**. Each step runs on the whole shot and is cached in
`<output>/_cache/`: change a setting and only the steps that depend on it run again. **Cancel** stops
at once (the job runs in its own process). The viewer follows the step being computed; mouse
wheel = zoom, F = fit, arrows = frames, Space = play.

![AOVs page: the normals of the shot, Camera and point cloud under Depth](docs/ui_4_aovs.jpg)

On the Alpha view, **Over plate** shows the alpha in red over the plate, to check its edges.

![Alpha over the plate](docs/ui_5_alpha_over.jpg)

**Output**: `<output>/<name>_aovs.<frame>.exr`, with the plate's frame numbers and padding, half float
by default (depth and P stay full float). Next to it, **`<name>_aovs.nk`**: open it in Nuke (or drag it
into your script) for a backdrop with the Read (*raw data*) and one named Shuffle per pass.

**Camera and point cloud** (under Depth): Depth Anything 3 finds the camera of the shot. You get
`<name>_camera.nk` (an animated Camera3, also in the script above), a `Pworld` layer (world position:
a still point keeps its value in every frame) and `<name>_points.ply` (Houdini, Blender). It is a
layout camera, about 0.5° from a real solve on our tests, not a final track. Without it, the field of
view for P is found once for the whole shot (MoGe, or Depth Pro 2's own focal), or typed in.

**Long shots and smaller GPUs.** The models that see several frames at once (LTX alpha, DVD and
Depth Pro 2 depth, Cosmos albedo) go through the shot in pieces that share frames and are
cross-faded. *Advanced settings > GPU memory* (24 / 16 / 12 / 8 GB) sets every piece size at once, at
the sizes each model takes (8n+1 frames for LTX, 4n+1 for DVD). After such a render, **Check the
joins** draws how much each pass changes from frame to frame with the joins marked: a spike only on
a join is a visible jump. **Clear cache** frees the disk once you have your EXRs.

![Check the joins: LTX alpha in pieces, no jump on the joins (the peak is the actor moving)](docs/ui_8_seamcheck.png)

**While it works.** The bar under the timeline shows CPU, RAM, GPU, VRAM and GPU temperature.
Minimize the window during a render and it folds into a small card in the bottom right corner
(step, progress, time left, VRAM); click it to bring the window back. Close the window and the render
goes on, with an icon next to the clock and a notification when it is done.

![A render: step, frames, time left, and the machine under the timeline](docs/ui_5_running.jpg)

![Minimized during a render: the card in the corner](docs/ui_6_card.jpg)

**Advanced settings** has every knob of the passes you picked (GPU memory, crop margins, MoGe
detail…), with a line of help under the less obvious ones, and a
**developer mode** that shows the inner steps in the viewer (Sapiens body parts, crops, MoGe vs
Sapiens normals, blend mask, stabilization checks…).

![Advanced settings: GPU memory first, then only the settings of the passes you picked](docs/ui_7_advanced.jpg)

**Batch mode**, without the window (scripts, a farm; Find only, no clicks):
`scripts\run_cli.bat --input "C:\shots\plate.####.exr" --colorspace acescg` (`--list-settings` prints every setting).
Double-clicked, it asks for the plate.

## How it works

| step | model | |
|---|---|---|
| plate | | reads the plate and converts it to the display-referred sRGB the models expect |
| people | SAM 3.1 → SAM 2.1 | one number per person or object through the whole shot, checked by you |
| seg | Sapiens2 seg | people and head pixels |
| crops | Sapiens2 normal | normals on one crop per person and per head, at native resolution, blended back |
| moge | MoGe-3 | normals of the set; for depth only when needed (DVD's metres, the field of view of VDA) |
| merge | | Sapiens inside the people, MoGe elsewhere, axis signs matched once for the shot |
| stabilize | RAFT | optical-flow compensated temporal average, with anti-ghosting |
| depth | Video Depth Anything metric / Depth Pro 2 / DVD | stable metric depth |
| camera | Depth Anything 3 | camera of the shot (optional): long shots through keyframes, the frames between interpolated |
| alpha | MatAnyone 2 / LTX-2.5 Alpha Gen | Selection: MatAnyone 2 follows each number from its SAM mask. Foreground: LTX on the whole frame. Or Sapiens2 matting / segmentation |
| albedo | Cosmos DiffusionRenderer | a video model (57 frames at a time), so it is stable; or Marigold |
| write | | multi-layer EXR (several frames at once), FOV metadata, the Nuke script, camera and point cloud |

**Cosmos on Windows.** NVIDIA's code needs Linux. PTA uses [Materia](https://github.com/NicholaiVogel/comfyui-materia)
(Biohazard VFX), a pure-PyTorch port that runs natively. Plan B: the official NVIDIA code in WSL
(`cosmos/install_wsl.bat`, then `cosmos/setup_cosmos.bat`, then Advanced > Cosmos runs > In WSL).

**Known limits.** MoGe struggles with the sky around people (visible in N; you rarely relight the
sky: relight the people through the alpha). MatAnyone 2 was trained on people: on objects it is good
but less refined. Cosmos is slow (10 to 30 min per 57 frames on a 24 GB card) and its progress bar
only moves once per 57-frame chunk: it is working, not stuck. The Foreground mode (LTX) cannot be told what to matte.

## Develop

- `python -m pta.selfcheck` checks an install (GPU, EXR reading, interface); `setup.bat` runs it last.
- `python -m pta.seamcheck <aovs folder>` is the *Check the joins* graph, from the command line.
- `scripts\camtest.bat` compares the camera of a video model (Depth Anything 3, VGGT-Omega, or ViPE
  results) with a Nuke CameraTracker solve: report, curves, camera `.nk`, P EXRs and point cloud.
- `tests/` runs the whole pipeline and the UI with fake models (no weights, CPU):
  `python tests/test_fake_pipeline.py`, `tests/test_people.py`, `tests/test_ui_runner.py`, `tests/test_ui_people.py`.
- Add a pass: a model adapter in `pta/models/`, a `step_<name>` in `pta/pipeline.py` with its line in
  `STEPS` (the settings and upstream steps it depends on), its layers in `step_write`.
- Test a first install on your own PC: `set PTA_FRESH_TEST=1` (and `HF_HOME` to an empty folder)
  before `setup.bat` / `scripts\run.bat`: your ComfyUI and models are not detected, and the app starts with
  fresh settings.
  `PTA_MODEL_DIRS` (`;` separated) replaces the model folders of `config.json`, e.g. an empty folder to
  test the Models window and the Hugging Face token.

## Credits

Built by [Mario Falco](https://github.com/Mariolepipe), with [Claude](https://claude.ai).
Thanks to the authors of SAM 2 and SAM 3 (Meta), Sapiens2 (Meta), MoGe (Microsoft), Video Depth
Anything (ByteDance), MatAnyone 2 (NTU S-Lab), LTX-2.5 (Lightricks), Cosmos DiffusionRenderer (NVIDIA),
Marigold (ETH Zürich), RAFT (Princeton), Depth Pro 2 (Apple), DVD, Depth Anything 3 (ByteDance), [ComfyUI](https://github.com/Comfy-Org/ComfyUI),
[Materia](https://github.com/NicholaiVogel/comfyui-materia), and [Sammie-Roto](https://github.com/Zarxrax/Sammie-Roto)
for the two-page idea. Test plates: [ActionVFX](https://www.actionvfx.com).

## License

- **PTA code:** GPL-3.0 (see `LICENSE`), because the native Cosmos backend uses Materia (GPL-3.0).
- **Models:** not part of this repository and **not** covered by the GPL. Each model has its own
  license (listed in [Models](#models)), and it is **you**, the user, who must follow it when you
  download and run that model, not PTA.
- **LTX (Foreground alpha):** the LTX-2.5 weights and the Alpha Gen IC-LoRA are under the
  [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). It is free,
  including for commercial work, if your company (with its affiliates) makes **less than $10M a
  year**. Above that, you need a paid license from [Lightricks](https://ltx.io/model/licensing).
- **Non-commercial models:** Video Depth Anything (CC-BY-NC-4.0) and MatAnyone 2 (S-Lab License)
  do not allow commercial use, nor do the optional Depth Pro 2 (Apple research license), DVD (CC BY-NC 4.0)
  and Depth Anything 3 (CC BY-NC 4.0, the camera and point cloud). Check with their authors before
  using their output on paid work.
