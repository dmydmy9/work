"""Fit an operating-regime correction using only C training rows."""

import numpy as np


SETTINGS_PATH = '[["key","settings"],["index",0]]'
METADATA_KEY = "c_regime_kernel_v1"
RUL_CAP_KEY = "c_fitted_rul_caps_v1"
HEALTH_KEY = "c_shared_sensor_health_v1"
SMALL_KERNEL_FEATURES = 96
LARGE_KERNEL_FEATURES = 384
HEALTH_FEATURES = 192
HEALTH_STRENGTH = .50
DEFAULT_HEALTH_STRENGTH = {"up": HEALTH_STRENGTH, "down": HEALTH_STRENGTH}
POSITIVE_TAPER = (100., 180.)
NEGATIVE_TAPER = (80., 160.)


def linear_basis(model, x):
    _, normalized_rul = model.forward(model.normalized(x))
    return np.column_stack((np.ones(len(x)), normalized_rul[:, 0]))


def kernel_basis(x, center, scale, active, frequencies, phase):
    local = np.clip((x[:, active] - center) / scale, -6, 6)
    kernel = np.cos(local @ frequencies + phase)
    return kernel * np.sqrt(2 / kernel.shape[1])


def regime_basis_parameters(regime, training_rows, sensor_count, feature_count, deviation):
    # Reconstruct the fit-time PCG64 sequence without storing dense random matrices.
    sequence = np.random.SeedSequence([661, int(regime) & 0xffffffff])
    generator = np.random.Generator(np.random.PCG64(sequence))
    generator.integers(training_rows, size=(1024, 2))
    frequencies = generator.normal(0, deviation, size=(sensor_count, feature_count))
    return frequencies, generator.uniform(0, 2 * np.pi, feature_count)


def fit_regime_kernel(model, x, truth, *, width=.7, penalty=.004, strength=1., tail_weight=0.):
    paths = model.meta["paths"]
    regimes = np.rint(x[:, paths.index(SETTINGS_PATH)]).astype(int)
    sensors = np.asarray([index for index, path in enumerate(paths) if '["key","sensors"]' in path])
    if not len(sensors):
        raise ValueError("C sensor paths missing")
    residual = truth - model.predict(x)
    linear = linear_basis(model, x)
    corrections = {}
    for regime in np.unique(regimes):
        selected = regimes == regime
        if selected.sum() < 256:
            continue
        rows = x[selected]
        sensor_values = rows[:, sensors]
        quantiles = np.quantile(sensor_values, (.25, .50, .75), axis=0)
        spread = quantiles[2] - quantiles[0]
        varies = spread > 1e-9
        if not varies.any():
            continue
        active = sensors[varies]
        center, scale = quantiles[1, varies], spread[varies]
        rng = np.random.default_rng(np.random.SeedSequence([661, int(regime) & 0xffffffff]))
        indices = rng.integers(len(rows), size=(1024, 2))
        sample = np.clip((sensor_values[:, varies] - center) / scale, -6, 6)[indices]
        median = float(np.median(np.linalg.norm(sample[:, 0] - sample[:, 1], axis=1)))
        # Keep the smaller basis for sparsely sampled operating regimes.
        feature_count = LARGE_KERNEL_FEATURES if len(rows) >= 4 * LARGE_KERNEL_FEATURES else SMALL_KERNEL_FEATURES
        deviation = 1 / max(median * width, 1e-3)
        frequencies, phase = regime_basis_parameters(regime, len(rows), len(active), feature_count, deviation)
        design = np.column_stack((linear[selected], kernel_basis(rows, center, scale, active, frequencies, phase)))
        ridge = len(design) * penalty * np.eye(design.shape[1])
        coefficients = np.linalg.solve(design.T @ design + ridge, design.T @ residual[selected])
        if tail_weight:
            # Apply one bounded reweighting from the original fit. Estimate using fitting errors only.
            error = np.clip(design @ coefficients, -60, 60) - residual[selected]
            asymmetric = np.where(error > 0, error / 10, -error / 13)
            weights = 1 + tail_weight * np.expm1(np.clip(asymmetric - 3, 0, np.log(9)))
            weighted_design = design.T * weights
            coefficients = np.linalg.solve(weighted_design @ design + ridge, weighted_design @ residual[selected])
        corrections[str(regime)] = {"active": active.tolist(), "center": center.tolist(), "scale": scale.tolist(),
                                    "pcg64_basis_v1": [len(rows), feature_count, deviation],
                                    "coefficients": coefficients.tolist()}
    return {"strength": strength, "regimes": corrections}


def compile_regime_kernel(model, metadata=None):
    if metadata is None:
        metadata = model.meta.get(METADATA_KEY)
    if metadata is None:
        return None
    strength = metadata["strength"]
    if type(strength) not in (int, float) or not 0 < strength <= 1:
        raise ValueError("invalid C regime correction strength")
    compiled = {}
    paths = model.meta["paths"]
    for key, data in metadata["regimes"].items():
        active = data["active"]
        if (not active or len(set(active)) != len(active) or any(type(i) is not int or not 0 <= i < len(paths)
                or '["key","sensors"]' not in paths[i] for i in active)):
            raise ValueError("invalid C regime correction sensor indices")
        width = len(active)
        if "pcg64_basis_v1" in data:
            training_rows, size, deviation = data["pcg64_basis_v1"]
            if (type(training_rows) is not int or not 256 <= training_rows <= np.iinfo(np.int64).max
                    or type(size) is not int or size not in (SMALL_KERNEL_FEATURES, LARGE_KERNEL_FEATURES)
                    or type(deviation) not in (int, float) or not np.isfinite(deviation) or deviation <= 0):
                raise ValueError("invalid C kernel basis specification")
            frequencies, phase = regime_basis_parameters(int(key), training_rows, width, size, deviation)
        else:
            frequencies, phase = data["frequencies"], data["phase"]
        arrays = [np.asarray(value, dtype=np.float64) for value in
                  (data["center"], data["scale"], frequencies, phase, data["coefficients"])]
        feature_count = arrays[3].size
        if feature_count not in (SMALL_KERNEL_FEATURES, LARGE_KERNEL_FEATURES):
            raise ValueError("invalid C regime kernel dimension")
        expected = ((width,), (width,), (width, feature_count), (feature_count,), (feature_count + 2,))
        if any(values.shape != shape or not np.isfinite(values).all() for values, shape in zip(arrays, expected, strict=True)):
            raise ValueError("invalid C regime correction weights")
        if (arrays[1] <= 0).any() or int(key) in compiled:
            raise ValueError("invalid C regime correction normalization or regime key")
        compiled[int(key)] = (np.asarray(active, dtype=np.intp), *arrays)
    return strength, paths.index(SETTINGS_PATH), compiled


def predict_regime_kernel(model, x, compiled):
    if compiled is None:
        return apply_rul_caps(model, x, model.predict(x))
    strength, settings, corrections = compiled
    regimes = np.rint(x[:, settings]).astype(int)
    linear = linear_basis(model, x)
    predicted = np.maximum(0, linear[:, 1] * model.meta["target_scale"] + model.meta["target_mean"])
    for regime in np.unique(regimes):
        if regime not in corrections:
            continue
        active, center, scale, frequencies, phase, coefficients = corrections[regime]
        selected = regimes == regime
        design = np.column_stack((linear[selected], kernel_basis(x[selected], center, scale, active, frequencies, phase)))
        predicted[selected] += strength * np.clip(design @ coefficients, -60, 60)
    return apply_rul_caps(model, x, np.maximum(0, predicted))


def fit_rul_caps(paths, x, targets):
    regimes = np.rint(x[:, paths.index(SETTINGS_PATH)]).astype(int)
    return {"global": float(np.quantile(targets, .95)),
            "regimes": {str(key): float(np.quantile(targets[regimes == key], .95))
                        for key in np.unique(regimes) if np.count_nonzero(regimes == key) >= 256}}


def validate_rul_caps(model):
    caps = model.meta.get(RUL_CAP_KEY)
    if caps is None:
        return
    if not isinstance(caps, dict) or set(caps) != {"global", "regimes"} or not isinstance(caps["regimes"], dict):
        raise ValueError("invalid C fitted RUL caps")
    values = [caps["global"], *caps["regimes"].values()]
    if any(type(value) not in (int, float) or not np.isfinite(value) or value < 0 for value in values):
        raise ValueError("invalid C fitted RUL cap values")
    if any(str(int(key)) != key for key in caps["regimes"]):
        raise ValueError("invalid C fitted RUL cap regime")


def apply_rul_caps(model, x, predictions):
    caps = model.meta.get(RUL_CAP_KEY)
    if caps is None:
        return predictions
    settings = model.meta["paths"].index(SETTINGS_PATH)
    regimes = np.rint(x[:, settings]).astype(int)
    maximum = np.full(len(x), caps["global"])
    for key, cap in caps["regimes"].items():
        maximum[regimes == int(key)] = cap
    return np.minimum(predictions, maximum)


def health_design(sensors, regimes, normalization, forecasts, frequencies, phase):
    values = np.zeros_like(sensors)
    for regime, (center, scale, active) in normalization.items():
        rows = regimes == regime
        values[rows] = np.clip((sensors[rows] - center) / scale, -5, 5) * active
    health = np.column_stack((values, values.mean(axis=1)))
    return np.column_stack((np.ones(len(values)), health, forecasts / 100,
                            np.cos(health @ frequencies + phase) / np.sqrt(HEALTH_FEATURES / 2)))


def health_basis(sensor_count):
    generator = np.random.default_rng(101)
    return (generator.normal(0, .40, size=(sensor_count + 1, HEALTH_FEATURES)),
            generator.uniform(0, 2 * np.pi, HEALTH_FEATURES))


def fit_health_correction(model, x, targets, engines):
    """Pool residual information across regimes with train-only sensor landmarks."""
    paths = model.meta["paths"]
    sensors = [i for i, path in enumerate(paths) if '["key","sensors"]' in path]
    readings = x[:, sensors]
    regimes = np.rint(x[:, paths.index(SETTINGS_PATH)]).astype(int)
    normalization = {}
    for key in np.unique(regimes):
        rows = regimes == key
        local, labels = readings[rows], targets[rows]
        late, early = labels <= 30, labels >= 120
        if min(np.count_nonzero(late), np.count_nonzero(early)) < 32:
            continue
        low, high = np.quantile(local, [.25, .75], axis=0)
        center = np.median(local[late], axis=0)
        change = np.median(local[early], axis=0) - center
        active = abs(change) > np.maximum(.20 * (high - low), 1e-8)
        scale = np.where(active, np.sign(change) * np.maximum(abs(change), (high - low) / 2), 1.)
        normalization[int(key)] = center, scale, active
    frequencies, phase = health_basis(len(sensors))
    base = predict_regime_kernel(model, x, compile_regime_kernel(model))
    design = health_design(readings, regimes, normalization, base, frequencies, phase)
    _, engine_index, counts = np.unique(engines, return_inverse=True, return_counts=True)
    weighted = design.T * np.sqrt(np.median(counts) / counts[engine_index])
    coefficients = np.linalg.solve(weighted @ design + .002 * len(design) * np.eye(design.shape[1]),
                                   weighted @ (targets - base))
    return {"by_regime": {str(key): [item.tolist() for item in values] for key, values in normalization.items()},
            "coefficients": coefficients.tolist(), "positive_taper": POSITIVE_TAPER, "negative_taper": NEGATIVE_TAPER,
            "strength": DEFAULT_HEALTH_STRENGTH.copy()}


def compile_health_correction(model):
    metadata = model.meta.get(HEALTH_KEY)
    if metadata is None:
        return None
    paths = model.meta["paths"]
    sensors = [i for i, path in enumerate(paths) if '["key","sensors"]' in path]
    settings = paths.index(SETTINGS_PATH)
    normalized = {int(key): tuple(np.asarray(item, dtype=np.float64) for item in values)
                  for key, values in metadata["by_regime"].items()}
    for center, scale, active in normalized.values():
        if (any(value.shape != (len(sensors),) or not np.isfinite(value).all() for value in (center, scale, active))
                or (scale == 0).any() or not np.isin(active, [0, 1]).all()):
            raise ValueError("invalid C shared health normalization")
    coefficients = np.asarray(metadata["coefficients"], dtype=np.float64)
    if coefficients.shape != (len(sensors) + HEALTH_FEATURES + 3,) or not np.isfinite(coefficients).all():
        raise ValueError("invalid C shared health weights")
    local = {int(key): np.asarray(data, dtype=np.float64)
             for key, data in metadata.get("regime_coefficients", {}).items()}
    if not local.keys() <= normalized.keys() or any(data.shape != coefficients.shape or not np.isfinite(data).all()
                                                    for data in local.values()):
        raise ValueError("invalid C regime health weights")
    tapers = (metadata.get("negative_taper"), metadata.get("positive_taper"))
    for taper, expected in zip(tapers, (NEGATIVE_TAPER, POSITIVE_TAPER), strict=True):
        if taper is not None and tuple(taper) != expected:
            raise ValueError("invalid C sensor correction taper")
    strength = metadata.get("strength", DEFAULT_HEALTH_STRENGTH)
    if (not isinstance(strength, dict) or set(strength) != set(DEFAULT_HEALTH_STRENGTH)
            or any(type(value) not in (float, int) or not 0 <= value <= 1 for value in strength.values())):
        raise ValueError("invalid C sensor correction strength")
    return settings, sensors, normalized, (*health_basis(len(sensors)), coefficients), tapers, (strength["down"], strength["up"]), local


def fit_regime_health_coefficients(model, x, targets, engines):
    settings, sensors, normalization, (frequencies, phase, _), _, _, _ = compile_health_correction(model)
    regimes = np.rint(x[:, settings]).astype(int)
    base = predict_regime_kernel(model, x, compile_regime_kernel(model))
    coefficients = {}
    for regime in normalization:
        rows = regimes == regime
        if np.count_nonzero(rows) < 160 or len(np.unique(engines[rows])) < 5:
            continue
        design = health_design(x[rows][:, sensors], regimes[rows], normalization, base[rows], frequencies, phase)
        _, index, counts = np.unique(engines[rows], return_inverse=True, return_counts=True)
        weighted = design.T * np.sqrt(np.median(counts) / counts[index])
        rate = .0005 if len(counts) >= 24 else .002
        penalty = rate * len(design) * np.eye(design.shape[1])
        coefficients[str(regime)] = np.linalg.solve(weighted @ design + penalty,
                                                     weighted @ (targets[rows] - base[rows])).tolist()
    return coefficients


def apply_health_correction(x, forecasts, compiled):
    if compiled is None:
        return forecasts
    settings, sensors, normalization, (frequencies, phase, coefficients), tapers, strengths, local = compiled
    regimes = np.rint(x[:, settings]).astype(int)
    supported = np.isin(regimes, list(normalization))
    if not supported.any():
        return forecasts
    base = forecasts[supported]
    design = health_design(x[supported][:, sensors], regimes[supported], normalization, base, frequencies, phase)
    correction = design @ coefficients
    for regime, values in local.items():
        rows = regimes[supported] == regime
        if rows.any():
            correction[rows] = design[rows] @ values
    correction = np.clip(correction, -45, 45)
    limited = np.zeros_like(correction)
    for effect, taper, strength in zip((np.minimum(correction, 0), np.maximum(correction, 0)), tapers, strengths, strict=True):
        if taper is not None:
            start, stop = taper
            effect *= np.clip((stop - base) / (stop - start), 0, 1)
        limited += effect * strength
    forecasts[supported] = np.maximum(0, base + limited)
    return forecasts
