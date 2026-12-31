# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Stand-alone local CPU trainer for the DPA 0.5.0 Developer Alpha."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main(args):
    sys.path[:0] = [
        str(p)
        for p in (
            ROOT / "trainer",
            SRC / "plugin",
            SRC / "distribution",
            SRC / "engine-adapters/transformers",
            SRC / "training/adapters",
        )
    ]
    if not args or args[0] in ("help", "-h", "--help"):
        print("""DPA Trainer 0.5.0 Developer Alpha | local HF checkpoints
  ./dpa-trainer setup [--wheelhouse DIR]
  ./dpa-trainer demo NEW_DIR [--bank ru-smoke.dpa]
  ./dpa-trainer inspect MODEL
  ./dpa-trainer train MODEL --data PAIRS.jsonl --output FILE.dpa
  ./dpa-trainer run MODEL --bank FILE.dpa --prompt TEXT
  ./dpa-trainer license""")
        return
    if args == ["license"]:
        print(
            (ROOT / "LICENSE").read_text(),
            (ROOT / "THIRD_PARTY.md").read_text(),
            sep="\n",
        )
        return
    if args[0] == "setup":
        from trainer_setup import setup

        from contextlib import redirect_stdout
        from io import StringIO

        # The shared setup function otherwise prints a host-kit command.
        with redirect_stdout(StringIO()):
            setup(args[1:])
        print("Standalone check: ./dpa-trainer demo ../first-bank")
        return
    os.environ.update(
        DPA_LIB=str(ROOT / "lib/libdpa_plugin.so.0.1.0"),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        USE_HUB_KERNELS="NO",
        TOKENIZERS_PARALLELISM="false",
    )
    if args[0] == "demo":
        parser = argparse.ArgumentParser(prog="dpa-trainer demo")
        parser.add_argument("target", type=Path)
        parser.add_argument("--bank", type=Path)
        opt = parser.parse_args(args[1:])
        if opt.target.resolve().is_relative_to(ROOT):
            parser.error("choose a directory outside the trainer")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from dpa import Plugin
        from ru_demo import create

        create(
            opt.target,
            ROOT / "trainer/ru.jsonl",
            Plugin(os.environ["DPA_LIB"]),
            opt.bank,
        )
        return
    if args[0] in ("inspect", "train", "run"):
        from dpa_hf_cli import main as hf_main

        return hf_main(args)
    raise ValueError("unknown command, run ./dpa-trainer --help")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except ImportError as exc:
        sys.exit(f"{exc}. Run ./dpa-trainer setup or select DPA_PYTHON.")
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"DPA Trainer: {exc}")
