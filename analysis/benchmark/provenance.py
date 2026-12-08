"""Preprocessing compatibility checks shared by training, evaluation and reports."""
from . import protocol as P


def current_result(model_key, record):
    if model_key not in P.MIN_PROBE_SCHEMA_BY_MODEL:
        return True
    schema = record.get("result_schema_version", record.get("source_probe_schema_version", 1))
    return (int(schema) >= P.MIN_PROBE_SCHEMA_BY_MODEL[model_key]
            and record.get("normalization_profile") == P.NORMALIZATION_PROFILE_BY_MODEL[model_key])


def require_current(model_key, record):
    if not current_result(model_key, record):
        raise RuntimeError(f"{model_key}: stale preprocessing result; retrain it with the current preprocessing")
