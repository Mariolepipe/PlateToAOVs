# Changelog

## 1.3.0

**New**
- **Camera and point cloud** (under Depth): Depth Anything 3 (ray pose, 756 px) gives a layout camera
  for Nuke (`<name>_camera.nk`), a world position layer (`Pworld`) and a point cloud (`<name>_points.ply`).
  Tested against Nuke and 3DEqualizer solves on three shots.
- **Nuke script with every render** (`<name>_aovs.nk`): backdrop, Read in raw data, one named Shuffle
  per pass, the camera.
- **GPU memory** (Advanced settings: 24 / 16 / 12 / 8 GB) sets the piece size of every model that sees
  several frames at once, at the sizes each one takes (8n+1, 4n+1). LTX pieces are now cross-faded.
- **Check the joins**: a graph of the frame-to-frame change with the joins marked, after a render in pieces.
- **Resource bar**: CPU, RAM, GPU, VRAM and GPU temperature under the timeline.
- **Working in the background**: minimizing during a render folds the window into a card in the
  corner (step, progress, time left, VRAM); closing it keeps the render going with an icon next to
  the clock and a notification at the end.
- Drop a plate or a video on the viewer.
- Time left for the step being computed; Clear cache button; Copy report (version, GPU, libraries,
  last error) to send when something fails.

**Better**
- Field of view on **auto** by default, found once for the whole shot (P no longer breathes); it was a
  fixed 86°.
- MoGe runs for depth only when needed (Depth Pro 2 uses its own focal and metres).
- EXRs keep the plate's frame padding (`00086400` stays 8 digits) and are written several at a time.
- Plain-language errors, lighter text everywhere, a cleaner Advanced settings window showing only
  the settings of the passes you picked.
- PTA's icon in the Windows taskbar, pinned or not.

**Fixed**
- EXR plates that OpenCV 5 cannot read: OpenCV is kept on 4.x, with an OpenEXR fallback for
  layered, multi-part or unusual EXRs.
- `setup.bat` checks that the app is closed, installs tested library versions (`requirements.lock.txt`)
  and checks the install at the end.
- Marigold downloads next to the other models instead of `C:\Users\...\.cache`.
