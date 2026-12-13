"""Standalone export CLI; configuration inspection never imports PyTorch."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from twinquant.exporting.config import ExportConfig, resolve_export


def export_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-root", type=Path, required=True,
                        help="Completed training run containing pipeline.json and qat/training.pt")
    parser.add_argument("--gpus", help="One or two physical GPU IDs; default uses the saved run")
    parser.add_argument("--print-config", action=argparse.BooleanOptionalAction, default=False)
    return parser


def export_main(argv=None):
    parser = export_parser()
    args = parser.parse_args(argv)
    try:
        config = resolve_export(ExportConfig(args.run_root, args.gpus))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({**asdict(config), "output_root": config.output_root}, indent=2, default=str),
          flush=True)
    if args.print_config:
        return 0
    from twinquant.exporting.api import export_model

    return export_model(config).return_code
