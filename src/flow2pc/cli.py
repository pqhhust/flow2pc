import argparse
from dataclasses import asdict
import json
import os
import sys

import yaml

from flow2pc.data.registry import datasets
from flow2pc.pretrain.registry import teachers
from flow2pc.utils.config import load_config
from flow2pc.utils.paths import REPO_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description="Flow2PC method-driven framework")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--config")
    action.add_argument("--list-models", action="store_true")
    action.add_argument("--list-datasets", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validate-only",
        action="store_true",
        help="Resolve config and data metadata without training or writing outputs",
    )
    mode.add_argument(
        "--evaluate",
        choices=("teacher", "student"),
        help="Evaluate existing checkpoints and generate figures without training",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a YAML setting, e.g. --set training.device=cuda:1",
    )
    parser.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Fail fast when Python source-file SHA-256 hashes differ from checkpoint provenance",
    )
    args = parser.parse_args(argv)
    if args.list_models or args.list_datasets:
        registry = teachers if args.list_models else datasets
        listing = registry.describe()
        if args.list_datasets:
            from flow2pc.data.metric_registry import dataset_names

            for name in dataset_names():
                if name not in listing:
                    listing[name] = {
                        "status": "implemented",
                        "description": "MFM dataset; available with teacher.name: mfm",
                    }
                else:
                    listing[name]["description"] += " Also available for MFM."
        print(json.dumps(listing, indent=2))
        return 0
    previous_strict = os.environ.get("FLOW2PC_STRICT_PROVENANCE")
    if args.strict_provenance:
        os.environ["FLOW2PC_STRICT_PROVENANCE"] = "1"
    try:
        config = load_config(args.config, args.set)
        if isinstance(config, dict) and "experiment" in config:
            if args.evaluate:
                raise ValueError("Experiment configs already evaluate teacher/student pairs; omit --evaluate")
            if args.validate_only:
                if config["experiment"] in ("e1_1", "e1_2"):
                    from flow2pc.experiments.e1_1.runner import _resolve_selection

                    resolved_sel = _resolve_selection(config)
                elif config["experiment"] in ("e2_1", "e2_2", "e2_3"):
                    from flow2pc.experiments.e2_1.runner import _resolve_selection

                    resolved_sel = _resolve_selection(config)
                else:
                    from flow2pc.experiments.selection import select_student

                    resolved_sel = select_student(config)

                print(json.dumps({"config": config, "selection": resolved_sel,
                                  "validation": "metadata only; no model, GPU or dataset loaded"}, indent=2))
            else:
                from flow2pc.experiments import run

                print(json.dumps(run(config), indent=2))
            return 0
        if args.evaluate:
            if isinstance(config, tuple):
                raise ValueError(
                    "--evaluate uses ALI-CFM/OTP-FM checkpoint configs; "
                    "for MFM/MMFM use a stage: evaluate config instead"
                )
            from flow2pc.evaluation.entrypoint import run as evaluate_checkpoint

            print(json.dumps(evaluate_checkpoint(config, args.evaluate), indent=2))
            return 0
        if isinstance(config, tuple):
            stage, resolved = config
            if args.validate_only:
                print(json.dumps({
                    "stage": stage,
                    "resolved": asdict(resolved) if stage == "distill" else resolved,
                }, indent=2))
                return 0
            previous = os.getcwd()
            try:
                os.chdir(REPO_ROOT)
                if stage == "pretrain":
                    if resolved.get("method") == "mmfm":
                        from flow2pc.pretrain.models.mmfm.trainer import run
                    else:
                        from flow2pc.pretrain.models.mfm.trainer import run
                elif stage == "distill":
                    from flow2pc.distill.runner import run
                else:
                    if resolved.get("role", "student") == "teacher":
                        from flow2pc.evaluation.pretrain_phase1 import evaluate_teacher

                        result = evaluate_teacher(
                            resolved["backend"], resolved["checkpoint"], resolved.get("output_dir"),
                            device=resolved.get("device", "cpu"), saved_settings=resolved.get("params"),
                            geopath_checkpoint=resolved.get("geopath_checkpoint"),
                            data_root=resolved.get("data_root"), source_root=resolved.get("source_root"),
                            expected_data_sha256=resolved.get("data_sha256"),
                            expected_source_identity=resolved.get("source_identity"))
                    else:
                        from flow2pc.evaluation.metric_flow import evaluate_checkpoint

                        result = evaluate_checkpoint(
                            resolved["checkpoint"], role="student",
                            output_dir=resolved.get("output_dir"),
                            device=resolved.get("device", "cpu"),
                            settings=resolved.get("params"),
                            runtime_audit=resolved.get("runtime_audit", False))
                    print(json.dumps(result, indent=2))
                    return 0
                print(json.dumps({"output_dir": str(run(resolved))}, indent=2))
            finally:
                os.chdir(previous)
            return 0
        if config["stage"] == "distill":
            from flow2pc.distill.runner import prepare, run

            if args.validate_only:
                inspected = dict(
                    config, distillation={**config["distillation"], "device": "cpu"}
                )
                teacher, dataset, sampler = prepare(inspected)
                print(
                    json.dumps(
                        {
                            "config": config,
                            "dataset": dataset.contract(),
                            "sampler": sampler if isinstance(sampler, str) else sampler.contract,
                            "teacher_frozen": not any(
                                p.requires_grad for p in teacher.parameters()
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            print(json.dumps({"checkpoint": str(run(config))}, indent=2))
            return 0
        from flow2pc.pretrain.runner import prepare, run

        if args.validate_only:
            _, dataset = prepare(config)
            print(
                json.dumps({"config": config, "dataset": dataset.contract()}, indent=2)
            )
        else:
            print(json.dumps({"checkpoint": str(run(config))}, indent=2))
        return 0
    except (
        ValueError,
        NotImplementedError,
        OSError,
        ImportError,
        yaml.YAMLError,
    ) as error:
        print(f"flow2pc: {error}", file=sys.stderr)
        return 2
    finally:
        if args.strict_provenance:
            if previous_strict is None:
                os.environ.pop("FLOW2PC_STRICT_PROVENANCE", None)
            else:
                os.environ["FLOW2PC_STRICT_PROVENANCE"] = previous_strict


if __name__ == "__main__":
    raise SystemExit(main())
