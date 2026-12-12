"""Typed error hierarchy and canonical HTTP error mapping."""

from __future__ import annotations


class StudioError(Exception):
    """Base error with canonical HTTP status code and machine-readable error code."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class UnsupportedParameterError(StudioError):
    status_code = 422
    error_code = "unsupported_parameter"


class AdapterSecurityError(StudioError):
    status_code = 400
    error_code = "adapter_security_error"


class ProviderNotConfiguredError(StudioError):
    status_code = 404
    error_code = "provider_not_configured"


class AdapterNotFoundError(StudioError):
    status_code = 404
    error_code = "adapter_not_found"


class UpstreamProviderError(StudioError):
    status_code = 502
    error_code = "upstream_provider_error"


class AmbiguousSubmissionError(StudioError):
    status_code = 502
    error_code = "ambiguous_submission"


class WorkerUnavailableError(StudioError):
    status_code = 503
    error_code = "worker_unavailable"


class QueueFullError(StudioError):
    status_code = 503
    error_code = "queue_full"


class UpstreamTimeoutError(StudioError):
    status_code = 504
    error_code = "upstream_timeout"


class DatasetValidationError(StudioError):
    status_code = 400
    error_code = "dataset_validation_error"


class VLMJudgeError(StudioError):
    status_code = 502
    error_code = "vlm_judge_error"
