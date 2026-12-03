"""Optional density supervision using training populations; PC mathematics is unchanged."""

import math

import torch

from flow2pc.distill.sampling import velocity_mse


def source_nll_per_dimension(student, values, model_time=0.0):
    """Mean -log q(x,t)/D in saved model coordinates, without PC sampling."""
    parameter = next(student.parameters())
    values = values.to(parameter)
    if (values.ndim != 2 or not len(values) or values.shape[1] != student.dim
            or not torch.isfinite(values).all()):
        raise ValueError("Source NLL requires finite source cells with the student dimension")
    time = values.new_tensor(model_time)
    if time.ndim != 0 or not torch.isfinite(time):
        raise ValueError("Source NLL requires one finite model-normalized time")
    log_prob = student.log_prob(values, time)
    if log_prob.shape != (len(values),) or not torch.isfinite(log_prob).all():
        raise FloatingPointError("Nonfinite or invalid source PC log probabilities")
    return -log_prob.mean() / student.dim


def source_validation_cells(training, validation, settings, seed):
    """Choose reserved source cells, or explicitly omit this diagnostic.

    Transport protocols have no reserved source rows. Disabling this optional
    diagnostic neither creates a split nor substitutes training/test cells.
    Source training and velocity-based checkpoint selection stay unchanged.
    """
    if not len(training):
        raise ValueError("Source-NLL pilot requires nonempty initial train cells")
    if not settings.get("source_nll_validation", True):
        return None
    if not len(validation):
        raise ValueError("Source-NLL pilot requires nonempty initial train and val cells; no test fallback")
    return density_validation_cells(validation, settings, seed)


def density_validation_cells(validation, settings, seed):
    """Subset a declared validation population, with no train/test fallback.

    The caller explicitly determines whether these are reserved observed rows
    or held-out-time populations reused for retrospective checkpoint selection.
    """
    if not len(validation):
        raise ValueError("Density validation needs a nonempty explicitly declared population; no fallback")
    limit = settings.get("validation_batches", 4) * settings.get("validation_batch_size", 128)
    order = torch.randperm(len(validation), generator=torch.Generator().manual_seed(seed + 40000))
    return validation[order[:limit]]


def observed_density_batch(pools, model_times, observed, heldout, count, rng):
    """Uniform observed training time, then uniform real rows with replacement.

    This matches pdtung's training_observed_nll protocol. It does not use held-out
    populations, teacher-generated particles, or the velocity-query RNG stream.
    """
    observed = list(observed)
    if (not observed or len(set(observed)) != len(observed)
            or set(observed) & set(heldout)
            or any(type(i) is not int or not 0 <= i < len(pools) for i in observed)
            or len(model_times) != len(pools)):
        raise ValueError("Observed NLL requires distinct, valid, non-heldout time indices")
    if count < 1 or any(not len(pools[i]) for i in observed):
        raise ValueError("Observed NLL requires nonempty observed training populations")
    index = observed[int(torch.randint(len(observed), (), generator=rng))]
    rows = torch.randint(len(pools[index]), (count,), generator=rng)
    return pools[index][rows.to(pools[index].device)], model_times[index], index


@torch.no_grad()
def validate_observed_density(student, populations, model_times, batch_size):
    """Equal-time mean NLL on the explicitly declared validation populations."""
    scores = {str(i): validate_source_density(student, values, model_times[i], batch_size)
              for i, values in populations.items()}
    if not scores:
        raise ValueError("Density validation needs explicitly declared nonempty populations")
    return sum(scores.values()) / len(scores), scores


def combined_validation_loss(velocity_mse, observed_nll, weight):
    """Select within a fixed-lambda run using its full validation objective."""
    if (type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
            or not math.isfinite(velocity_mse)):
        raise ValueError("Combined validation requires finite velocity MSE and nonnegative weight")
    if weight == 0:
        return float(velocity_mse)
    if observed_nll is None or not math.isfinite(observed_nll):
        raise ValueError("Combined validation requires finite NLL on its declared validation populations")
    score = velocity_mse + weight * observed_nll
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite combined validation objective")
    return float(score)


def anchored_velocity_loss(student, teacher, batch, *, weight=0.0, source=None, model_time=0.0):
    """Return total, velocity MSE and optional per-coordinate source NLL.

    Weight zero follows the existing velocity-only path exactly: no density
    evaluation, PC sampling, source draw or additional stochastic operation.
    """
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("source_nll_weight must be finite and nonnegative")
    velocity = velocity_mse(student, teacher, batch)
    if weight == 0:
        return velocity, velocity, None
    if source is None:
        raise ValueError("Positive source_nll_weight requires source training cells")
    nll = source_nll_per_dimension(student, source, model_time)
    total = velocity + weight * nll
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite anchored distillation objective")
    return total, velocity, nll


@torch.no_grad()
def validate_source_density(student, source, model_time, batch_size):
    """Score fixed reserved source cells; never fit/tune on temporal test data."""
    if not len(source):
        raise ValueError("Source-density validation requires reserved initial-time cells")
    total = sum(float(source_nll_per_dimension(student, batch, model_time)) * len(batch)
                for batch in source.split(batch_size))
    return total / len(source)


def observed_nll_per_dimension(student, values, time):
    """Mean negative log density per coordinate in teacher-input space."""
    if values.ndim != 2 or not len(values) or values.shape[1] < 1:
        raise ValueError("Observed NLL requires a nonempty [batch, dimension] tensor")
    if not torch.isfinite(values).all():
        raise ValueError("Observed NLL received nonfinite observations")
    model_time = torch.as_tensor(time, dtype=values.dtype, device=values.device)
    if model_time.numel() != 1 or not torch.isfinite(model_time).all():
        raise ValueError("Observed NLL requires one finite model time")
    log_prob = student.log_prob(values, model_time.reshape(()))
    if log_prob.shape != (len(values),) or not torch.isfinite(log_prob).all():
        raise FloatingPointError("Invalid observed log probability")
    return -log_prob.mean() / values.shape[1]


def training_observed_nll(student, data, batch_size, device, generator):
    """Uniform over observed times, then uniform over rows; preserve global RNG."""
    observed = list(data.observed_indices)
    if (not observed or len(set(observed)) != len(observed)
            or set(observed) & set(data.heldout_indices)):
        raise ValueError("Observed NLL requires distinct, non-heldout time indices")
    if batch_size < 1 or any(not len(data.train_marginals[i]) for i in observed):
        raise ValueError("Observed NLL requires nonempty observed training marginals")
    position = int(torch.randint(len(observed), (), generator=generator))
    index = observed[position]
    source = data.train_marginals[index]
    rows = torch.randint(len(source), (batch_size,), generator=generator)
    values = source[rows.to(source.device)].flatten(1).to(device)
    return observed_nll_per_dimension(student, values, data.times[index]), index
