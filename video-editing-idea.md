# Video-editing idea: walk toward an actual frame (COLMAP-aligned)

## The idea

We have a 3D Gaussian Splatting scene (a `.ply`) and the COLMAP reconstruction of the
photos it was trained on. Because COLMAP knows the exact pose (position + orientation)
of every real photo, we can:

1. Generate a **walk-through video** that moves the camera through the scene and ends
   **frozen at a real photo's exact pose** (same location, same point of view, same
   looking direction), then cuts to the real photo.
2. Later, with **your own scene** (not `garden`, you can't film there), align your own
   video footage to the same COLMAP frame, so the real video can start from the exact pose
   of a reference photo.

## Two coordinate frames (important)

- COLMAP poses (`sparse/0/images.bin`) are in the **raw COLMAP frame**, stored as
  world-to-camera (`R`, `t`). Camera-to-world = inverse.
- The `.ply` is in the **normalized frame** used for training (notebook Step 4):
  ```
  center = mean of all camera centers          # over all registered images
  scale  = max ||camera_center - center||
  c2w[:3, 3] = (c2w[:3, 3] - center) / scale   # rotation unchanged
  ```
- `center`/`scale` are **recomputed from `sparse/0`**. Only `images.bin` is needed, not the photos.
- COLMAP cameras are OpenCV-style (x right, y down, z forward). WebGL/three.js viewers use
  OpenGL-style (y up, z backward), so flip the Y and Z axes of the camera when sending poses to one.

## Process (walk-to-reference video, done locally)

1. On Kaggle, run the last cell (v9) → download `garden_edit_bundle.zip`.
2. Pick a reference photo → read its pose from `images.bin`, convert to the normalized frame.
3. Build a path from a start pose (e.g. a camera ~25 photos earlier) to the reference pose:
   slerp for rotation, lerp (or a smooth spline) for position, ease-in/ease-out timing.
4. Render each pose (see "Rendering without a GPU" below).
5. Hold the reference pose for the last N frames, then cross-fade/cut to the real photo.
6. Encode the frames to `.mp4` with ffmpeg.

## Rendering without an NVIDIA GPU

gsplat needs CUDA, so it can't run locally. Options:
- **WebGL in the browser (recommended):** works on an Intel integrated GPU. A small local HTML
  page using a Gaussian-splat viewer library (e.g. `@mkkellogg/gaussian-splats-3d`) loads the
  `.ply`, plays the precomputed camera path (JSON from step 3) and records the canvas.
  Make sure the field of view and aspect ratio match the COLMAP intrinsics (`fy`, image size).
- **Render on Kaggle instead:** send the path JSON to the GPU, download only the `.mp4`.
- CPU rendering in Python: possible but very slow with ~2.5M Gaussians. Not worth it.

To keep it light, prune the `.ply` (drop low-opacity / tiny Gaussians) to ~1M splats:
smaller file, smoother on the iGPU.

## Files needed

For the walk-to-reference video:
- `point_cloud.ply`: the trained scene (~600 MB, the only big file).
- `sparse/0/` (`cameras.bin`, `images.bin`, `points3D.bin`): all camera poses + intrinsics,
  and the source of `center`/`scale`. A few MB.
- **One** reference photo (full res): the frame to freeze on and cut to. No need for the full
  image set.

For re-localizing real footage (future, own scene):
- `sparse/0/`: the COLMAP anchor.
- `database.db`: SIFT descriptors for matching new frames (Mip-NeRF 360 does **not** ship it,
  your own COLMAP run does).
- The reference images used for registration.
- `point_cloud.ply`: the scene to render into.

Process: record the video → extract frames → register them into the reconstruction
(`colmap image_registrator`, or feature matching + PnP) → each frame gets a raw-COLMAP
pose → normalize with `center`/`scale` → aligned with the splat scene.

## Local disk budget

- No PyTorch, no CUDA, no gsplat locally. Python needs only `numpy` + `scipy`
  (read the `.bin` files with a ~100-line parser or `pycolmap`).
- `ffmpeg` to encode the frames. Write the frames straight into ffmpeg instead of saving PNGs.
- Total: about 600 MB for the `.ply` (less after pruning), plus a few MB.
