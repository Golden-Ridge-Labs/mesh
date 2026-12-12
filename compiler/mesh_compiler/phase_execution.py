"""Logical complex tensor boundaries for compiler-selected coefficient layouts."""
from __future__ import annotations

import ctypes
from dataclasses import replace
from typing import Any, Callable, Mapping

import torch

from .codec_optimizer import _resolve_sd_key
from .graph_lowering_dp import SolvedTileGraph
from .solved_graph_executor import allow_frontend


def _has_imaginary(t: torch.Tensor) -> bool:
    if not t.is_complex():
        return False
    if t.device.type == "cpu":
        return bool(torch.count_nonzero(t.imag))
    z = t.resolve_conj().contiguous()
    if z.device.type not in {"cpu", "cuda"}:
        z = z.cpu()
    args = (ctypes.c_void_p(z.data_ptr()), ctypes.c_size_t(z.numel()), z.element_size() // 2)
    if z.is_cuda:
        from .sm120_backend import load_sm120_ops_lib
        with torch.cuda.device(z.device):
            flag = torch.empty((), dtype=torch.int32, device=z.device)
            stream = torch.cuda.current_stream(z.device)
            result = load_sm120_ops_lib().mesh_phase_support(
                *args, ctypes.c_void_p(flag.data_ptr()), ctypes.c_void_p(stream.cuda_stream))
    else:
        from .metal_solved_exec import _load_metal_graph_exec_lib
        result = _load_metal_graph_exec_lib().mesh_phase_support(*args)
    if result < 0:
        raise RuntimeError("Phase support scan failed")
    return bool(result)


class PhaseExecution:
    def __init__(self, plan: SolvedTileGraph, params: Mapping[str, torch.Tensor],
                 make_executor: Callable[..., Any]) -> None:
        self.plan = plan
        self.make_executor = make_executor
        self.alternate = None
        assert plan.source_graph is not None
        self.values = plan.source_graph.values
        self.dense = plan.phase_port
        self.scalar = plan.scalar_specialization.phase_port
        with allow_frontend("phase_parameter_storage"):
            self.keys = {_resolve_sd_key(w, params, None) for w in plan.weight_edges if self.values[w].phase_dtype}
            self.fixed_dense = any(_has_imaginary(params[k]) for k in self.keys)
            port = self.dense if self.fixed_dense else self.scalar
            self.channels = port.channels
            self.params = {k: port.encode(v.detach()).clone() if k in self.keys else v for k,v in params.items()}

    def physical(self, channels: int) -> tuple[SolvedTileGraph, dict[str, torch.Tensor]]:
        graph = self.plan.scalar_specialization if channels == self.scalar.channels else replace(self.plan, scalar_specialization=None)
        assert graph is not None
        with allow_frontend("phase_weight_coordinates"):
            params = self.params if channels == self.channels else {k: (graph.phase_port.encode(v) if k in self.keys else v) for k, v in self.params.items()}
        return graph, params

    def prepare(self, inputs: tuple[torch.Tensor, ...]) -> tuple[Any, tuple[torch.Tensor, ...], int]:
        with allow_frontend("phase_input_storage"):
            ports = [(self.values[name], t) for name, t in zip(self.plan.input_edges, inputs, strict=True)]
            for v, t in ports:
                if tuple(t.shape) != v.shape:
                    raise ValueError(f"Expected logical shape {v.shape} for {v.name}, got {tuple(t.shape)}")
            dynamic = not self.fixed_dense and any(_has_imaginary(t) for v, t in ports if v.phase_dtype)
            port = self.dense if dynamic or self.fixed_dense else self.scalar
            channels = port.channels
            encoded = tuple(port.encode(t) if v.phase_dtype else t for v, t in ports)
        if dynamic and self.alternate is None:
            graph, params = self.physical(channels)
            self.alternate = self.make_executor(graph, params)
        return self.alternate if dynamic else None, encoded, channels

    def decode(self, result: Any, channels: int) -> Any:
        outputs = result if isinstance(result, tuple) else (result,)
        decoded = []
        with allow_frontend("phase_output_storage"):
            for name, t in zip(self.plan.output_edges, outputs, strict=True):
                value = self.values[name]
                if value.phase_dtype:
                    port = self.scalar if channels == self.scalar.channels else self.dense
                    t = port.decode(t, value)
                decoded.append(t)
        return tuple(decoded) if isinstance(result, tuple) else decoded[0]

    def close(self) -> None:
        if self.alternate is not None:
            self.alternate.close()
            self.alternate = None
