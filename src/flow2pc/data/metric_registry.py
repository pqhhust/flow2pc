"""Dataset registration and metadata shared by training and evaluation."""


from importlib import import_module

from flow2pc.data.metric_base import DatasetSpec, DatasetBundle


class _Registry:
    def __init__(self, kind):
        self.kind = kind
        self._entries = {}

    def register(self, name, factory):
        if name in self._entries:
            raise ValueError(f"Duplicate {self.kind}: {name}")
        self._entries[name] = factory

    def names(self):
        return tuple(self._entries)

    def get(self, name):
        if name not in self._entries:
            raise ValueError(
                f"Unknown {self.kind}: {name}; available: {', '.join(self.names())}"
            )
        factory = self._entries[name]
        if isinstance(factory, str):
            module, attr = factory.split(":")
            factory = getattr(import_module(module), attr)
        return factory


_DATASETS = _Registry("dataset")


def register_dataset(name, factory, **capabilities):
    _DATASETS.register(name, DatasetSpec(factory, **capabilities))


def dataset_names():
    return _DATASETS.names()


def dataset_spec(name):
    return _DATASETS.get(name.lower())


def resolve_factory(factory):
    if isinstance(factory, str):
        from importlib import import_module

        module, attr = factory.split(":")
        return getattr(import_module(module), attr)
    return factory


def validate_combination(*args, **kwargs):
    from flow2pc.utils.mfm_mmfm_config import validate_combination as validate
    return validate(*args, **kwargs)


def load_dataset(config, context=None):
    return _load_dataset(config, context, dataset_spec(config["name"]))


def _load_dataset(config, context, spec):
    import torch
    from torch.utils.data import DataLoader

    result = resolve_factory(spec.factory)(config, context or {})
    if isinstance(result, DatasetBundle):
        return result
    shuffle = config.get("shuffle", True)
    loader = DataLoader(
        result,
        batch_size=config.get("batch_size", 128),
        shuffle=shuffle,
        num_workers=config.get("num_workers", 0),
        drop_last=shuffle,
    )
    info = getattr(result, "source_info", {})
    times = info.get("times")
    if times is None:
        # Snapshot indices retain their positions on the original time grid.
        K = config.get("K", result.K)
        times = torch.linspace(0, 1, K)
    return DatasetBundle(
        loader, (result.D,), spec.pipeline, times=times, source_info=info
    )


for _name in ("afhq", "arch", "cite", "eb", "lidar", "multi", "sphere"):
    register_dataset(_name, "flow2pc.data.metric_common:load_registered", pipeline="metric")

register_dataset("mfm_snapshots", "flow2pc.data.mfm_snapshots:load", pipeline="metric")
