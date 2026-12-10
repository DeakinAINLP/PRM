"""Select the server backend for model scoring when --device is not supplied."""


def resolve_device(torch, requested):
    if requested != "auto":
        return requested
    for backend in ("npu", "cuda"):
        runtime = getattr(torch, backend, None)
        if runtime is not None and runtime.is_available():
            return f"{backend}:0"
    return "cpu"
