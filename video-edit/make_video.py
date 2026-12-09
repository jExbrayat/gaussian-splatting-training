"""Walk-to-reference video, rendered on the CPU (no GPU needed).

Reads everything straight from garden_edit_bundle.zip (nothing is extracted):
  point_cloud.ply  -> the trained 3D Gaussians (normalized frame)
  sparse/0/*.bin   -> COLMAP poses + intrinsics (raw frame)
  images_4/<ref>   -> the real photo we freeze on

Usage:  .venv/bin/python make_video.py [--ref DSC08140] [--out walk_to_reference.mp4]
"""
import argparse, io, struct, time, zipfile

import imageio_ffmpeg
import numpy as np
from numba import njit, prange
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--zip", default="/mnt/c/Users/jules/Downloads/garden_edit_bundle.zip")
p.add_argument("--ref", default=None, help="reference photo name (default: a held-out test view)")
p.add_argument("--back", type=int, default=24, help="start this many photos before the reference")
p.add_argument("--walk-sec", type=float, default=5.0)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--out", default="walk_to_reference.mp4")
args = p.parse_args()
z = zipfile.ZipFile(args.zip)

# ---------------------------------------------------------------- COLMAP ----
def read_cameras(b):
    n, = struct.unpack_from("<Q", b, 0); o = 8; cams = {}
    for _ in range(n):
        cid, model, w, h = struct.unpack_from("<iiQQ", b, o); o += 24
        npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
        cams[cid] = (model, w, h, struct.unpack_from(f"<{npar}d", b, o)); o += 8 * npar
    return cams

def read_images(b):
    n, = struct.unpack_from("<Q", b, 0); o = 8; ims = []
    for _ in range(n):
        iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack_from("<i7di", b, o); o += 64
        e = b.index(b"\0", o); name = b[o:e].decode(); o = e + 1
        npts, = struct.unpack_from("<Q", b, o); o += 8 + 24 * npts
        ims.append((name, np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid))
    return ims

def qmat(q):
    w, x, y, z_ = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z_*z_), 2*(x*y-w*z_), 2*(x*z_+w*y)],
                     [2*(x*y+w*z_), 1-2*(x*x+z_*z_), 2*(y*z_-w*x)],
                     [2*(x*z_-w*y), 2*(y*z_+w*x), 1-2*(x*x+y*y)]])

cams = read_cameras(z.read("sparse/0/cameras.bin"))
ims = sorted(read_images(z.read("sparse/0/images.bin")), key=lambda t: t[0])
names = [t[0] for t in ims]
c2ws = []
for _, q, t, _ in ims:
    R = qmat(q); m = np.eye(4); m[:3, :3] = R.T; m[:3, 3] = -R.T @ t   # invert w2c
    c2ws.append(m)
c2ws = np.stack(c2ws)

# same normalization as the training notebook (Step 4): raw COLMAP -> splat frame
center = c2ws[:, :3, 3].mean(0)
scale = np.linalg.norm(c2ws[:, :3, 3] - center, axis=1).max() + 1e-6
c2ws[:, :3, 3] = (c2ws[:, :3, 3] - center) / scale

# reference photo: default = a held-out test view (every 8th), so it's an honest render
ref_i = names.index(args.ref + ".JPG") if args.ref else 8 * 12
start_i = max(ref_i - args.back, 0)
ref_name = names[ref_i]
photo = np.asarray(Image.open(io.BytesIO(z.read(f"images_4/{ref_name}"))).convert("RGB"))
H, W = photo.shape[:2]
photo = np.ascontiguousarray(photo[:H - H % 2, :W - W % 2])                 # h264/yuv420p needs even sizes
_, cw, ch, par = cams[ims[ref_i][3]]
fx, fy, cx, cy = par if len(par) == 4 else (par[0], par[0], par[1], par[2])
fx, cx, fy, cy = fx * W / cw, cx * W / cw, fy * H / ch, cy * H / ch   # rescale to images_4
print(f"reference {ref_name} (#{ref_i}), start #{start_i}, {W}x{H}")

# ------------------------------------------------------------- Gaussians ----
t0 = time.time()
raw = z.open("point_cloud.ply").read()
hdr = raw.index(b"end_header\n") + len(b"end_header\n")
N_hdr = int(raw[:hdr].split(b"element vertex ")[1].split(b"\n")[0])
N = min(N_hdr, (len(raw) - hdr) // (59 * 4))           # the bundled file may be truncated
if N < N_hdr:
    print(f"WARNING: ply truncated, only {N}/{N_hdr} Gaussians present")
v = np.frombuffer(raw, dtype=np.float32, offset=hdr, count=N * 59).reshape(N, 59)
del raw
opac = 1 / (1 + np.exp(-v[:, 51]))
keep = opac > 0.02                                     # drop near-invisible splats
v = v[keep]; opac = opac[keep].astype(np.float32)
means = np.ascontiguousarray(v[:, 0:3])
sh = np.empty((len(v), 16, 3), np.float32)             # (N, coeffs, rgb)
sh[:, 0] = v[:, 3:6]
sh[:, 1:] = v[:, 6:51].reshape(-1, 3, 15).transpose(0, 2, 1)   # ply stores channel-major
scales = np.exp(v[:, 52:55])
quats = v[:, 55:59] / np.linalg.norm(v[:, 55:59], axis=1, keepdims=True)
del v
w, x, y, zq = quats.T                                  # 3D covariance = R S S^T R^T
R = np.stack([1-2*(y*y+zq*zq), 2*(x*y-w*zq), 2*(x*zq+w*y),
              2*(x*y+w*zq), 1-2*(x*x+zq*zq), 2*(y*zq-w*x),
              2*(x*zq-w*y), 2*(y*zq+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
M = R * scales[:, None, :]
cov3 = (M @ M.transpose(0, 2, 1)).astype(np.float32)
del R, M, quats, scales
print(f"loaded {len(means)}/{N} Gaussians in {time.time()-t0:.0f}s")

C = [0.28209479177387814, 0.4886025119029199,
     [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396],
     [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435]]

def sh_color(s, d):
    """Evaluate degree-3 spherical harmonics (same convention as gsplat/3DGS)."""
    x, y, z_ = d[:, :1], d[:, 1:2], d[:, 2:3]
    xx, yy, zz, xy, yz, xz = x*x, y*y, z_*z_, x*y, y*z_, x*z_
    c = C[0] * s[:, 0] - C[1] * y * s[:, 1] + C[1] * z_ * s[:, 2] - C[1] * x * s[:, 3]
    c += (C[2][0]*xy*s[:, 4] + C[2][1]*yz*s[:, 5] + C[2][2]*(2*zz-xx-yy)*s[:, 6]
          + C[2][3]*xz*s[:, 7] + C[2][4]*(xx-yy)*s[:, 8])
    c += (C[3][0]*y*(3*xx-yy)*s[:, 9] + C[3][1]*xy*z_*s[:, 10] + C[3][2]*y*(4*zz-xx-yy)*s[:, 11]
          + C[3][3]*z_*(2*zz-3*xx-3*yy)*s[:, 12] + C[3][4]*x*(4*zz-xx-yy)*s[:, 13]
          + C[3][5]*z_*(xx-yy)*s[:, 14] + C[3][6]*x*(xx-3*yy)*s[:, 15])
    return np.clip(c + 0.5, 0, None)

# ------------------------------------------------------------- rasterize ----
@njit(parallel=True, fastmath=True, cache=True)
def composite(u, vv, conic, rad, alpha0, col, H, W):
    """Front-to-back alpha blending. Splats are depth-sorted; each image strip is
    one thread, which walks the splats and blends the pixels they cover."""
    img = np.zeros((H, W, 3), np.float32)
    T = np.ones((H, W), np.float32)
    S = 32
    for s in prange((H + S - 1) // S):
        y0, y1 = s * S, min(s * S + S, H)
        for g in range(len(u)):
            r = rad[g]
            ya, yb = max(int(vv[g] - r), y0), min(int(vv[g] + r) + 1, y1)
            if ya >= yb:
                continue
            xa, xb = max(int(u[g] - r), 0), min(int(u[g] + r) + 1, W)
            a_, b_, c_ = conic[g, 0], conic[g, 1], conic[g, 2]
            for py in range(ya, yb):
                dy = py + 0.5 - vv[g]
                for px in range(xa, xb):
                    t = T[py, px]
                    if t < 1e-4:
                        continue
                    dx = px + 0.5 - u[g]
                    pw = -0.5 * (a_ * dx * dx + c_ * dy * dy) - b_ * dx * dy
                    if pw > 0:
                        continue
                    al = min(0.99, alpha0[g] * np.exp(pw))
                    if al < 1 / 255:
                        continue
                    img[py, px, 0] += t * al * col[g, 0]
                    img[py, px, 1] += t * al * col[g, 1]
                    img[py, px, 2] += t * al * col[g, 2]
                    T[py, px] = t * (1 - al)
    return img

def render(c2w):
    Rw = c2w[:3, :3].T.astype(np.float32)               # world -> camera (OpenCV)
    tw = (-Rw @ c2w[:3, 3]).astype(np.float32)
    pc = means @ Rw.T + tw
    zc = pc[:, 2]
    ok = zc > 0.01
    u = fx * pc[:, 0] / np.where(ok, zc, 1) + cx
    vv = fy * pc[:, 1] / np.where(ok, zc, 1) + cy
    ok &= (u > -W * 0.3) & (u < W * 1.3) & (vv > -H * 0.3) & (vv < H * 1.3)
    idx = np.nonzero(ok)[0]
    idx = idx[np.argsort(zc[idx])]
    pz, px_, py_ = zc[idx], pc[idx, 0], pc[idx, 1]
    J = np.zeros((len(idx), 2, 3), np.float32)          # EWA projection Jacobian
    J[:, 0, 0] = fx / pz; J[:, 0, 2] = -fx * px_ / pz**2
    J[:, 1, 1] = fy / pz; J[:, 1, 2] = -fy * py_ / pz**2
    JW = J @ Rw
    cov2 = JW @ cov3[idx] @ JW.transpose(0, 2, 1)
    a = cov2[:, 0, 0] + 0.3; b = cov2[:, 0, 1]; c = cov2[:, 1, 1] + 0.3   # +0.3 px blur, like gsplat
    det = a * c - b * b
    good = det > 0
    mid = 0.5 * (a + c)
    rad = 3 * np.sqrt(mid + np.sqrt(np.maximum(mid * mid - det, 0.1)))
    good &= rad < max(W, H)
    conic = np.stack([c / det, -b / det, a / det], 1)
    idx, conic, rad = idx[good], conic[good], rad[good]
    d = means[idx] - c2w[:3, 3].astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    col = np.concatenate([sh_color(sh[idx[k:k + 200000]], d[k:k + 200000])
                          for k in range(0, len(idx), 200000)])
    img = composite(u[idx].astype(np.float32), vv[idx].astype(np.float32),
                    conic.astype(np.float32), rad.astype(np.float32), opac[idx],
                    col.astype(np.float32), photo.shape[0], photo.shape[1])
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

# ------------------------------------------------------------ camera path ----
def rot2q(R):
    w = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z_ = np.copysign(np.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z_])

def slerp(q0, q1, t):
    if q0 @ q1 < 0:
        q1 = -q1
    d = np.clip(q0 @ q1, -1, 1); th = np.arccos(d)
    if th < 1e-6:
        return q0
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)

def catmull(P, t):
    """Smooth curve through the key positions P (k,3), t in [0,1]."""
    k = len(P) - 1; s = min(t * k, k - 1e-9); i = int(s); f = s - i
    p0, p1, p2, p3 = P[max(i-1, 0)], P[i], P[i+1], P[min(i+2, k)]
    return 0.5 * (2*p1 + (p2-p0)*f + (2*p0-5*p1+4*p2-p3)*f*f + (3*p1-p0-3*p2+p3)*f**3)

# walk along the real capture path: keyframes every 4 photos from start to reference
keys = list(range(start_i, ref_i, 4)) + [ref_i]
KP = c2ws[keys, :3, 3]
KQ = [rot2q(c2ws[k, :3, :3]) for k in keys]
n_walk = int(args.walk_sec * args.fps)
path = []
for f in range(n_walk):
    t = f / (n_walk - 1)
    t = t * t * (3 - 2 * t)                             # ease in / ease out
    s = t * (len(keys) - 1); i = min(int(s), len(keys) - 2)
    q = slerp(KQ[i], KQ[i + 1], s - i)
    m = np.eye(4); m[:3, :3] = qmat(q); m[:3, 3] = catmull(KP, t)
    path.append(m)
path[-1] = c2ws[ref_i]                                  # land exactly on the photo's pose

# ------------------------------------------------------------------ video ----
writer = imageio_ffmpeg.write_frames(args.out, (photo.shape[1], photo.shape[0]), fps=args.fps, quality=8,
                                     macro_block_size=1)
writer.send(None)
t0 = time.time()
for f, m in enumerate(path):
    frame = render(m)
    writer.send(np.ascontiguousarray(frame))
    print(f"\rframe {f+1}/{n_walk}  {(time.time()-t0)/(f+1):.1f}s/frame", end="", flush=True)
print()
for _ in range(args.fps):                               # freeze on the render
    writer.send(frame)
for k in range(args.fps):                               # cross-fade render -> real photo
    a = (k + 1) / args.fps
    writer.send(((1 - a) * frame + a * photo).astype(np.uint8))
for _ in range(2 * args.fps):                           # hold the real photo
    writer.send(photo)
writer.close()
Image.fromarray(np.concatenate([photo, frame], 1)).save("reference_comparison.jpg")
print("saved", args.out, "and reference_comparison.jpg")
