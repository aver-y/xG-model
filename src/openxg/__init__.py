"""OpenXG: an open, calibrated expected-goals model."""

__version__ = "0.1.0"


def predict_shot(*args, **kwargs) -> float:
    """xG of one shot with a released model; see ``openxg.predict.predict_shot``."""
    from openxg.predict import predict_shot as _predict_shot

    return _predict_shot(*args, **kwargs)


def predict_shots(*args, **kwargs):
    """xG for a table of shots with a released model; see ``openxg.predict.predict_shots``."""
    from openxg.predict import predict_shots as _predict_shots

    return _predict_shots(*args, **kwargs)
