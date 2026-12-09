#!/usr/bin/env python3
"""
Kaggle notebook client.

A thin wrapper around the Kaggle API (kaggle >= 2.x) for editing notebooks that
run on Kaggle's GPU. The usual loop is:

    ./kaggle.sh check                        # verify auth works
    ./kaggle.sh pull  <owner>/<slug>         # download source + kernel-metadata.json
    ./kaggle.sh cells work/<slug>/x.ipynb    # inspect cells (index + source)
    ./kaggle.sh set-cell work/<slug>/x.ipynb --index 3 --source "print('hi')"
    ./kaggle.sh push   work/<slug>                            # save a new version (no run)
    ./kaggle.sh push   work/<slug> --run --accelerator NvidiaTeslaT4   # Save & Run on GPU
    ./kaggle.sh status <owner>/<slug>
    ./kaggle.sh logs   <owner>/<slug>
    ./kaggle.sh output <owner>/<slug>

Notes:
  * "kernel" args use the form <owner>/<slug>, e.g. "janedoe/my-notebook".
  * `push` defaults to Quick Save (saves a new version WITHOUT executing),
    so you can open and run it yourself in the Kaggle editor. Pass `--run`
    to also execute it on Kaggle ("Save & Run").
  * GPU is controlled by two things in kernel-metadata.json:
        "enable_gpu": true  and  "machine_shape": "NvidiaTeslaT4"
    When you `pull` with metadata, both are preserved from the notebook's
    current settings, so a plain `push` re-runs on whatever accelerator is
    already configured. Use `--accelerator` to override.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.join(HERE, "work")


# --------------------------------------------------------------------------- #
# Kaggle API access
# --------------------------------------------------------------------------- #
def get_api():
    """Authenticate and return a KaggleApi instance (lazy import keeps --help clean)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("kaggle package not found. Run:  ./.venv/bin/pip install kaggle six", file=sys.stderr)
        sys.exit(1)

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit:
        print("\n>>> Kaggle auth failed. See README.md for how to set up credentials.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:  # noqa: BLE001 - surface any other auth error clearly
        print(f"\n>>> Kaggle auth failed: {e}", file=sys.stderr)
        sys.exit(1)
    return api


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_check(_args):
    api = get_api()
    user = api.config_values.get("username")
    method = api.config_values.get("auth_method")
    print(f"Authenticated OK.  username={user!r}  method={method!r}")


def cmd_pull(args):
    api = get_api()
    slug = args.kernel.rsplit("/", 1)[-1]
    dest = args.path or os.path.join(WORK_DIR, slug)
    os.makedirs(dest, exist_ok=True)
    result = api.kernels_pull(args.kernel, path=dest, metadata=not args.no_meta)
    print(f"Pulled {args.kernel} -> {result}")


def cmd_push(args):
    api = get_api()
    resp = api.kernels_push(args.folder, timeout=args.timeout, acc=args.accelerator, no_run=not args.run)
    if resp is None:
        print("Kernel push error: see previous output", file=sys.stderr)
        return 1
    if getattr(resp, "error", None):
        print(f"Kernel push error: {resp.error}", file=sys.stderr)
        return 1
    mode = "pushed (Save & Run)" if args.run else "saved without running (Quick Save)"
    if getattr(resp, "versionNumber", None):
        print(f"Kernel version {resp.versionNumber} {mode}.  URL: {resp.url}")
    else:
        print(f"Kernel {mode}.  URL: {resp.url}")
    return 0


def cmd_status(args):
    api = get_api()
    resp = api.kernels_status(args.kernel)
    status = getattr(resp, "status", None)
    msg = getattr(resp, "failure_message", None)
    print(f'{args.kernel} has status "{status}"')
    if msg:
        print(f'Failure message: "{msg}"')


def cmd_logs(args):
    api = get_api()
    print(api.kernels_logs(args.kernel))


def cmd_output(args):
    api = get_api()
    dest = args.path or os.path.join(WORK_DIR, args.kernel.rsplit("/", 1)[-1] + "-output")
    files, _ = api.kernels_output(args.kernel, path=dest, file_pattern=args.pattern, force=args.force)
    print(f"Output saved to {dest}")
    for f in files:
        print("  -", f)


# --- notebook cell editing (nbformat) -------------------------------------- #
def _load_nb(path):
    try:
        import nbformat
    except ImportError:
        print("nbformat not found. Run:  ./.venv/bin/pip install nbformat", file=sys.stderr)
        sys.exit(1)
    return nbformat.read(path, as_version=4)


def _write_nb(nb, path):
    import nbformat

    nbformat.write(nb, path)


def _get_source(args):
    if args.source_file:
        with open(args.source_file, encoding="utf-8") as f:
            return f.read()
    return args.source


def cmd_cells(args):
    nb = _load_nb(args.notebook)
    for i, cell in enumerate(nb.cells):
        print(f"=== [{i}] {cell.cell_type} ===")
        print(cell.source)
        print()


def cmd_set_cell(args):
    nb = _load_nb(args.notebook)
    if not (0 <= args.index < len(nb.cells)):
        print(f"index {args.index} out of range (0..{len(nb.cells) - 1})", file=sys.stderr)
        return 1
    nb.cells[args.index].source = _get_source(args)
    _write_nb(nb, args.notebook)
    print(f"Updated cell {args.index}")


def cmd_add_cell(args):
    import nbformat

    nb = _load_nb(args.notebook)
    source = _get_source(args)
    cell = nbformat.v4.new_code_cell(source) if args.type == "code" else nbformat.v4.new_markdown_cell(source)
    idx = args.index if args.index is not None else len(nb.cells)
    nb.cells.insert(idx, cell)
    _write_nb(nb, args.notebook)
    print(f"Inserted {args.type} cell at index {idx}")


def cmd_del_cell(args):
    nb = _load_nb(args.notebook)
    if not (0 <= args.index < len(nb.cells)):
        print(f"index {args.index} out of range (0..{len(nb.cells) - 1})", file=sys.stderr)
        return 1
    del nb.cells[args.index]
    _write_nb(nb, args.notebook)
    print(f"Deleted cell {args.index}")


def cmd_meta(args):
    p = os.path.join(args.folder, "kernel-metadata.json")
    if not os.path.isfile(p):
        print(f"kernel-metadata.json not found in {args.folder}", file=sys.stderr)
        return 1
    with open(p, encoding="utf-8") as f:
        print(f.read())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="Kaggle notebook client")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="verify authentication").set_defaults(func=cmd_check)

    sp = sub.add_parser("pull", help="download source + kernel-metadata.json")
    sp.add_argument("kernel", help="<owner>/<slug>")
    sp.add_argument("--path", help="destination dir (default: work/<slug>)")
    sp.add_argument("--no-meta", action="store_true", help="skip kernel-metadata.json")
    sp.set_defaults(func=cmd_pull)

    sp = sub.add_parser("push", help="save a new version (does NOT run by default)")
    sp.add_argument("folder", help="dir containing kernel-metadata.json + source")
    sp.add_argument("--accelerator", help="e.g. NvidiaTeslaT4 (GPU T4 x2), TpuV5E8 (TPU)")
    sp.add_argument("--timeout", help="max session runtime in seconds")
    sp.add_argument("--run", action="store_true", help="Save & Run: execute the notebook after saving")
    sp.set_defaults(func=cmd_push)

    sp = sub.add_parser("status", help="show run status")
    sp.add_argument("kernel", help="<owner>/<slug>")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("logs", help="show execution log")
    sp.add_argument("kernel", help="<owner>/<slug>")
    sp.set_defaults(func=cmd_logs)

    sp = sub.add_parser("output", help="download notebook output files")
    sp.add_argument("kernel", help="<owner>/<slug>")
    sp.add_argument("--path", help="destination dir")
    sp.add_argument("--pattern", help="regex to filter filenames")
    sp.add_argument("--force", action="store_true", help="overwrite existing files")
    sp.set_defaults(func=cmd_output)

    sp = sub.add_parser("cells", help="list notebook cells")
    sp.add_argument("notebook", help="path to .ipynb")
    sp.set_defaults(func=cmd_cells)

    sp = sub.add_parser("set-cell", help="replace a cell's source")
    sp.add_argument("notebook")
    sp.add_argument("--index", type=int, required=True)
    sp.add_argument("--source", help="literal source text")
    sp.add_argument("--source-file", help="read source from a file")
    sp.set_defaults(func=cmd_set_cell)

    sp = sub.add_parser("add-cell", help="insert a cell")
    sp.add_argument("notebook")
    sp.add_argument("--type", choices=["code", "markdown"], default="code")
    sp.add_argument("--index", type=int, help="insert position (default: append)")
    sp.add_argument("--source", help="literal source text")
    sp.add_argument("--source-file", help="read source from a file")
    sp.set_defaults(func=cmd_add_cell)

    sp = sub.add_parser("del-cell", help="delete a cell")
    sp.add_argument("notebook")
    sp.add_argument("--index", type=int, required=True)
    sp.set_defaults(func=cmd_del_cell)

    sp = sub.add_parser("meta", help="print kernel-metadata.json")
    sp.add_argument("folder", help="dir containing kernel-metadata.json")
    sp.set_defaults(func=cmd_meta)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "cells":
        args.func(args)
        return 0
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
