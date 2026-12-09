# Kaggle notebook client

A small helper that talks to the Kaggle API so notebooks that run on Kaggle's
GPU can be edited from here (pull → edit cells → push → run → fetch output).

Everything runs through `kaggle.sh`, which uses the local venv in `.venv/`.

```bash
./kaggle.sh <command> ...
```

## 1. Install (already done)

Dependencies are installed in `.venv`:

```bash
python3 -m venv .venv
./.venv/bin/pip install kaggle six nbformat
```

(`six` is needed because `kaggle` 2.x has a missing dependency entry.)

## 2. Get Kaggle credentials

The `kaggle` v2 SDK accepts three auth methods. Pick **one**:

### Option A — API token (simplest)

1. Go to <https://www.kaggle.com/settings/api> (you must be signed in).
2. Under **API**, click **Generate New Token** and copy the token string.
3. Save it to a file:

   ```bash
   mkdir -p ~/.kaggle
   echo -n "PASTE_YOUR_TOKEN_HERE" > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```

   Or skip the file and use an env var instead: `export KAGGLE_API_TOKEN=...`.

### Option B — OAuth (no token to manage)

```bash
./kaggle.sh --help >/dev/null 2>&1   # noop, just to confirm venv is ready
./.venv/bin/kaggle auth login          # opens a browser, authorize, done
```

### Option C — legacy `kaggle.json` (still supported)

If your Settings → API page still offers **Create New Token** (downloads a
`kaggle.json` with `username` + `key`):

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

## 3. Verify

```bash
./kaggle.sh check
# Authenticated OK.  username='julesexbrayat'  method='ACCESS_TOKEN'
```

## 4. Edit a notebook (the whole loop)

The notebook is identified as `<owner>/<slug>` — the part after
`kaggle.com/code/` in its URL, e.g. `kaggle.com/code/julesexbrayat/gaussian-splatting`
→ `julesexbrayat/gaussian-splatting`.

```bash
# download source + kernel-metadata.json into work/<slug>/
./kaggle.sh pull julesexbrayat/gaussian-splatting

# list cells with indices + source
./kaggle.sh cells work/gaussian-splatting/gaussian-splatting.ipynb

# replace / add / delete cells
./kaggle.sh set-cell work/gaussian-splatting/gaussian-splatting.ipynb --index 2 --source "print('x')"
./kaggle.sh add-cell work/gaussian-splatting/gaussian-splatting.ipynb --source "print('y')"

# push: save a new version WITHOUT running (Quick Save) — you run it yourself
./kaggle.sh push work/gaussian-splatting

# ...or Save & Run (actually executes on Kaggle, on the configured GPU)
./kaggle.sh push work/gaussian-splatting --run

# force a specific accelerator and set a timeout when running
./kaggle.sh push work/gaussian-splatting --run --accelerator NvidiaTeslaT4 --timeout 43200

# watch progress / fetch results (after a --run)
./kaggle.sh status julesexbrayat/gaussian-splatting
./kaggle.sh logs   julesexbrayat/gaussian-splatting
./kaggle.sh output julesexbrayat/gaussian-splatting
```

## How GPU works

- The notebook's GPU is recorded in `kernel-metadata.json` via two fields:

  ```json
  "enable_gpu": true,
  "machine_shape": "NvidiaTeslaT4"
  ```

- `pull` preserves whatever the notebook currently uses, so a plain `push`
  re-runs on the existing accelerator.
- `push` does **not** run by default — it saves a new version (Quick Save) so
  you can open it in the Kaggle editor and run it yourself. Add `--run` to make
  Kaggle execute it right away.
- `--accelerator` on `push` overrides `machine_shape`. Common values:
  `NvidiaTeslaT4` (GPU T4 x2), `TpuV5E8` (TPU), `NvidiaTeslaP100` (retired, gets
  replaced).
- GPU hours come out of your account's weekly quota. If you only changed text,
  leave off `--run` so you don't burn GPU time.

## Files

- `kaggle_client.py` — the client (CLI + importable functions).
- `kaggle.sh` — thin wrapper that runs it with the venv python.
- `work/` — where pulled notebooks land (create on first `pull`).
