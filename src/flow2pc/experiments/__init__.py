"""Evaluation-only research experiments; imports never start model work."""

from importlib import import_module

EXPERIMENTS = {
    "e1_1": "flow2pc.experiments.e1_1",
    "e1_2": "flow2pc.experiments.e1_2",
    "e2_1": "flow2pc.experiments.e2_1",
    "e2_2": "flow2pc.experiments.e2_2",
    "e2_3": "flow2pc.experiments.e2_3",
    "e3_1": "flow2pc.experiments.e3_1",
    "e3_2": "flow2pc.experiments.e3_2",
    "e4": "flow2pc.experiments.e4",
}


def run(config):
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit

    # Set the allocator ceiling before importing runners or loading models.
    apply_worker_memory_limit(config["device"])
    module = import_module(EXPERIMENTS[config["experiment"]] + ".runner")
    return module.run(config)
