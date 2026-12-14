"""Compatibility shim for torch_geometric on Python 3.15+ where typing._eval_type requires type_params."""
import inspect
import typing

_eval_sig = inspect.signature(typing._eval_type)
if (
    "type_params" in _eval_sig.parameters
    and _eval_sig.parameters["type_params"].default is inspect.Parameter.empty
):
    _orig_eval_type = typing._eval_type

    def _compat_eval_type(t, globalns, localns, type_params=(), **kwargs):
        return _orig_eval_type(t, globalns, localns, type_params, **kwargs)

    typing._eval_type = _compat_eval_type
