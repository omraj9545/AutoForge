from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from .bundles import load_model, results_bundle
from .common import write_json
from .engine import train
from .inference import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    try:
        result = train(args.work, checkpoint_dir=args.checkpoint_dir)
        results_bundle(args.work)
        if args.checkpoint_dir is not None:
            record = result["example"]
            reference = predict(load_model(args.work / "model.skops"), result, [record])
            print("Prediction check for the AutoForge playground", flush=True)
            print(
                json.dumps({"records": [record], "response": reference}, indent=2),
                flush=True,
            )
    except BaseException as exc:
        write_json(args.work / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
