"""Shared experiment schema, resolved without Torch, data loads or output writes."""

from pathlib import Path
from importlib import import_module

from flow2pc.experiments import EXPERIMENTS


def resolve(raw, base):
    from flow2pc.utils.config import mapping, resolve_path

    mapping(raw, "experiment config", {
        "stage", "experiment", "teacher", "dataset", "selection", "device",
        "evaluation", "output", "logging",
    }, {"stage", "experiment", "teacher", "dataset", "selection", "output"})
    if raw["stage"] != "evaluate" or raw["experiment"] not in EXPERIMENTS:
        raise ValueError("Expected stage: evaluate and a registered experiment")
    if not isinstance(raw["dataset"], str) or not raw["dataset"]:
        raise ValueError("dataset must be an explicit profile name")
    teacher = mapping(raw["teacher"], "teacher", {
        "name", "checkpoint", "legacy_metadata", "generator_checkpoint", "data_root",
    }, {"name", "checkpoint"})
    four_teacher_exp = raw["experiment"] in ("e1_1", "e1_2", "e2_1", "e2_2", "e2_3")
    allowed_teachers = (
        ("mfm", "mmfm", "otpfm", "alicfm")
        if four_teacher_exp
        else ("alicfm", "otpfm")
    )
    if teacher["name"] not in allowed_teachers:
        raise ValueError("Experiments currently support ALI-CFM and OTP-FM")
    if raw["experiment"] == "e2_3" and teacher["name"] not in ("mfm", "mmfm"):
        raise ValueError("This E2.3 phase supports MFM and MMFM only")
    for key in ("checkpoint", "legacy_metadata", "generator_checkpoint", "data_root"):
        if key in teacher:
            teacher[key] = resolve_path(teacher[key], base, f"teacher.{key}")
    if teacher["name"] != "alicfm" and "legacy_metadata" in teacher:
        raise ValueError("Only ALI-CFM supports explicit historical metadata")
    required_selection = () if four_teacher_exp else ("student_roots",)
    selection = mapping(raw["selection"], "selection", {
        "student_roots", "metric", "pinned_checkpoint", "pinned_checkpoint_sha256",
    }, required_selection)
    if "student_roots" in selection:
        roots = selection["student_roots"]
        if not isinstance(roots, list) or not roots:
            raise ValueError("selection.student_roots must be a nonempty list")
        selection["student_roots"] = [resolve_path(p, base, "student_roots") for p in roots]
    elif four_teacher_exp:
        if "pinned_checkpoint" not in selection:
            raise ValueError(
                f"{raw['experiment'].upper()} selection requires selection.student_roots or selection.pinned_checkpoint"
            )
        selection["student_roots"] = []
    if "pinned_checkpoint" in selection:
        selection["pinned_checkpoint"] = resolve_path(selection["pinned_checkpoint"], base, "selection.pinned_checkpoint")
    if "pinned_checkpoint_sha256" in selection:
        checksum = selection["pinned_checkpoint_sha256"]
        if ("pinned_checkpoint" not in selection or not isinstance(checksum, str)
                or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum)):
            raise ValueError("pinned_checkpoint_sha256 requires a pinned checkpoint and its lowercase SHA256")
    if selection.setdefault("metric", "auto") not in (
        "auto", "student_ode_emd_heldout", "student_ode_emd_mean", "validation_selection_score",
        "validation_objective",
        "direct_pc_emd_heldout", "direct_pc_emd_mean", "direct_pc_w2_heldout", "direct_pc_w2_mean",
    ):
        raise ValueError("Select by a saved validation score, student ODE W1, or direct-PC W1/W2")
    raw.setdefault("device", "auto" if raw["experiment"] in ("e2_1", "e2_2", "e2_3") else "cpu")
    if not isinstance(raw["device"], str):
        raise ValueError("device must be a device string")
    if four_teacher_exp:
        from flow2pc.experiments.e2_1.config import validate_e2_1_device_string

        raw["device"] = validate_e2_1_device_string(raw["device"])
    output = mapping(raw["output"], "output", {"dir"}, {"dir"})
    output["dir"] = resolve_path(output["dir"], base, "output.dir")
    logging = mapping(raw.setdefault("logging", {}), "logging", {"mode", "project", "entity", "name"})
    if logging.setdefault("mode", "online") not in ("online", "offline", "disabled"):
        raise ValueError("Invalid logging.mode")
    if logging.setdefault("project", "flow2pc") != "flow2pc":
        raise ValueError("These experiments log to project flow2pc")
    logging.setdefault("name", f"{raw['dataset']}-{teacher['name']}-{raw['experiment']}")
    module = import_module(EXPERIMENTS[raw["experiment"]] + ".config")
    raw["evaluation"] = module.resolve(raw.get("evaluation", {}))
    if raw["experiment"] == "e4":
        if raw["dataset"] not in ("beijing", "st"):
            raise ValueError("E4 pilot supports Beijing/ST Euclidean states; other datasets need an explicit domain/shift policy")
        if selection["metric"] != "validation_selection_score":
            raise ValueError("E4 selects frozen students by saved validation velocity score")
        expected_dim = 1 if raw["dataset"] == "beijing" else 2
        if len(raw["evaluation"]["direction"]) != expected_dim:
            raise ValueError("E4 shift direction dimension differs from the selected dataset")
    if raw["evaluation"].get("source_split") == "analytic_knot" and raw["dataset"] != "knot":
        raise ValueError("Analytic knot evaluation is available only for dataset: knot")
    # Never let evaluation overwrite its input student or teacher directory.
    out = Path(output["dir"])
    if any(out == Path(root) or out.is_relative_to(Path(root)) for root in selection["student_roots"]):
        raise ValueError("Experiment output must be outside the student search roots")
    if four_teacher_exp and "pinned_checkpoint" in selection:
        pinned_path = Path(selection["pinned_checkpoint"])
        pinned_run = pinned_path.parent.parent if pinned_path.parent.name == "checkpoints" else None
        if out == pinned_path or (pinned_run is not None and (out == pinned_run or out.is_relative_to(pinned_run))):
            raise ValueError("Experiment output must be outside the pinned student directory")
    path = Path(teacher["checkpoint"])
    if four_teacher_exp:
        if "legacy_metadata" in teacher:
            teacher_run = path.parent
        elif path.parent.name in ("checkpoints", "flow_model", "geopath_model"):
            teacher_run = path.parent.parent
        else:
            teacher_run = None
        if out == path or (teacher_run is not None and (out == teacher_run or out.is_relative_to(teacher_run))):
            raise ValueError("Experiment output must be outside the frozen teacher directory")
    else:
        teacher_run = path.parent if "legacy_metadata" in teacher else path.parent.parent
        if out == teacher_run or out.is_relative_to(teacher_run):
            raise ValueError("Experiment output must be outside the frozen teacher directory")
    return raw
