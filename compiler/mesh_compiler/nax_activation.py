# SPDX-License-Identifier: Apache-2.0
"""Activation stream ABI and AIR encoder for per-stratum NAX contractions."""

from __future__ import annotations

from .codec_types import ExecCodomain, ScaleGranularity, StratumKind

from collections.abc import Callable
from math import lcm

from .abi_schema import ATOM_SPECS, AtomId
from .air_emitter import AirKernelSpec
from .codec_micro_ir import CodecTransducerSpec, TransducerStratum
from .tile_air_lowering import (
    TensorAtom,
    _AirFuncEmitter,
    _emit_row_quant_or_fwht_tail,
    _emit_va_deref_bf16,
    _load_bf16_elem_f32_coh,
    _emit_wg_max_f32,
    _emit_wg_sum_f32,
    _f32_llvm_hex,
)

STREAM_AIR_TYPE = {
    ExecCodomain.I8: "i8", ExecCodomain.I32: "i32", ExecCodomain.BF16: "bfloat",
    ExecCodomain.F16: "half", ExecCodomain.F32: "float",
}
STREAM_BYTES = {
    ExecCodomain.I8: 1, ExecCodomain.I32: 4, ExecCodomain.BF16: 2,
    ExecCodomain.F16: 2, ExecCodomain.F32: 4,
}
StreamLayout = tuple[str, ExecCodomain, tuple[int, ...]]
StreamLayouts = tuple[StreamLayout, ...]
SourceArgs = tuple[tuple[str, str, str], ...]
Expression = Callable[[_AirFuncEmitter, str, str], str]

_INT8_QMAX = int(ATOM_SPECS[AtomId.INT8_SYM].quant_max_level)


def permutation_streams(spec: CodecTransducerSpec) -> StreamLayouts:
    streams = {p.stream: len(p.indices) for st in spec.strata if st.stratum_kind != StratumKind.ZERO for p in st.permutations}
    return tuple((name, ExecCodomain.I32, (length,)) for name, length in streams.items())


def block_major_data(spec, st, rows, cacheline_bytes):
    # Disjoint row intervals consume at least one line per row. Even at
    # worst alignment, a contiguous slab must use strictly fewer lines.
    bk = st.scale_block_k
    line = cacheline_bytes
    if not (st.weight_bits == 8 and not st.sparse_count and line and bk and st.stratum_kind == StratumKind.DIRECT_I8
            and st.k_len >= line + bk and bk < line
            and (rows * bk + 2 * (line - 1)) // line < rows):
        return False
    for term in spec.products:
        a, w = spec.strata[term.a_stratum], spec.strata[term.w_stratum]
        if (a is st or w is st) and (term.radix_spec or a.scale_block_k != w.scale_block_k):
            return False
    return True


def _streams(st: TransducerStratum, rows: int, spec: CodecTransducerSpec) -> StreamLayouts:
    prefix = "a_" + st.stream_path
    k = st.k_len
    if st.stratum_kind == StratumKind.BF16:
        return ((prefix + "data", ExecCodomain.BF16, (rows, k)),)
    if st.stratum_kind == StratumKind.FP16 and st.scale_fmt and not st.scale_block_k:
        return ((prefix + "data", ExecCodomain.F16, (rows, k)), (prefix + "rscale", ExecCodomain.F32, (rows,)))
    if st.stratum_kind == StratumKind.FP16 and not st.scale_block_k:
        return ((prefix + "data", ExecCodomain.F16, (rows, k)),)
    if st.stratum_kind == StratumKind.FP16:
        return ((prefix + "data", ExecCodomain.F16, (rows, k)), (prefix + "scale", st.activation_scale_type(spec), (rows, (k+st.scale_block_k-1)//st.scale_block_k)))
    if oz := st.ozaki_spec:
        channels = oz.active_phase_channels
        width = (k + channels - 1) // channels
        blocks = width // st.scale_block_k
        planes = 3 if oz.unsigned_intra_block and channels == 1 else 1
        return (
            (prefix + "data", ExecCodomain.I8, (len(oz.moduli) * channels, rows, width)),
            (prefix + "rscale", ExecCodomain.F32, (planes, blocks, rows)),
        )
    radix = st.activation_radix_spec
    pack = radix.row_pack if radix else 1
    block = st.scale_block_k
    affine = (
        st.radix_spec and st.radix_spec.unsigned_intra_block and st.residual_of is None
    )
    shape = ((2,) if affine else ()) + (rows,) + (((k + block - 1) // block,) if block else ())
    lanes = 8 // st.residual_bits
    return (
        (prefix + "data", ExecCodomain.I8, ((rows + pack - 1) // pack, (k+lanes-1)//lanes)),
        (prefix + ("scale" if block else "rscale"), st.activation_scale_type(spec), shape),
    )


def _coarse_streams(
    spec: CodecTransducerSpec, st: TransducerStratum, rows: int
) -> StreamLayouts:
    rad = st.radix_spec
    if st.residual_of is None or rad is None:
        return ()
    base = spec.strata[st.residual_of]
    prefix = "a_" + base.stream_path + "coarse_"
    _, scale = _streams(st, rows, spec)
    shape = ((rows + rad.row_pack - 1) // rad.row_pack, st.k_len)
    return (
        (prefix + "data", ExecCodomain.I8, shape),
        (prefix + ("scale" if st.scale_block_k else "rscale"), ExecCodomain.F32, scale[2]),
    )


def activation_streams(spec: CodecTransducerSpec, rows: int) -> StreamLayouts:
    return activation_layout(spec, rows)[0]


def activation_layout(spec: CodecTransducerSpec, rows: int):
    """Shared encoder and contraction ABI for the same activation image."""
    from math import prod
    streams = tuple(
        stream
        for st in spec.strata if st.stratum_kind != StratumKind.ZERO and st.shared_activation is None
        for stream in (*_streams(st, rows, spec), *_coarse_streams(spec, st, rows))
    )

    direct = [s for s in spec.strata if s.stratum_kind == StratumKind.DIRECT_I8
              and s.shared_activation is None and s.residual_of is None]
    shared = any(a.k_start + a.k_len == b.k_start and min(a.weight_bits, b.weight_bits) < 8
                 for a, b in zip(direct, direct[1:]))
    if 2*len(streams) + 1 <= 31 and not shared:
        return streams, ()
    offset = 0
    views = []
    for key, ty, shape in sorted(streams, key=lambda item: item[1].value):
        offset = (offset + 15) & -16
        views.extend((
            f"  %ptr_{key} = getelementptr inbounds i8, i8 addrspace(1)* %a_packed, i64 {offset}",
            f"  %{key} = bitcast i8 addrspace(1)* %ptr_{key} to {STREAM_AIR_TYPE[ty]} addrspace(1)*",
        ))
        offset += prod(shape) * STREAM_BYTES[ty]
    return (("a_packed", ExecCodomain.I8, (offset,)),), tuple(views)


def _encoding_stages(spec: CodecTransducerSpec):
    # The residual encoder owns the base output as well as both packed cross terms.
    fused_bases = {st.residual_of for st in spec.strata if st.residual_of is not None}
    return (st for index, st in enumerate(spec.strata) if index not in fused_bases and st.shared_activation is None and st.stratum_kind != StratumKind.ZERO)


def _stage_groups(st: TransducerStratum, simd_width: int) -> int:
    if st.ozaki_spec:
        return 1
    width = simd_width if st.stratum_kind in (StratumKind.BF16, StratumKind.FP16) and not st.scale_fmt else (st.scale_block_k or st.k_len)
    return (st.k_len + width - 1) // width


def activation_grid_columns(spec: CodecTransducerSpec, simd_width: int) -> int:
    return sum(_stage_groups(st, simd_width) for st in _encoding_stages(spec))


def row_activation_layout(spec, cu) -> tuple[int, int | None]:
    """Return row SIMD groups and retained values per lane, or None for independent blocks."""
    stages = tuple(_encoding_stages(spec))
    if len(stages) != 1:
        return 1, None
    st = stages[0]
    if (st.stratum_kind not in (StratumKind.DIRECT_I8, StratumKind.FP16)
            or not st.scale_fmt or st.residual_of is not None or st.activation_radix_spec
            or _stage_groups(st, cu.warp_size) != 1):
        return 1, None
    limit = min(cu.warp_size, cu.warp_schedulers, cu.max_threads_per_tg // cu.warp_size,
                cu.max_warps_per_cu, (st.k_len + cu.warp_size - 1) // cu.warp_size)
    # Source, data and scale pointers plus row and lane indices. At the
    # reduction peak each retained value has a column and an absolute value.
    fixed = (3 * 8 + 2 * 4 + cu.reg_word_bytes - 1) // cu.reg_word_bytes
    for groups in range(limit, 0, -1):
        partial_bytes = groups * 4 if groups > 1 else 0
        values = _lane_block_values(st, groups * cu.warp_size)
        retained = fixed + (values * 3 * 4 + cu.reg_word_bytes - 1) // cu.reg_word_bytes
        if values and cu.resident_tgs(groups, retained, partial_bytes):
            return groups, values
        # Streaming keeps one input vector, the loop index and running max.
        lanes = 4 if groups > 1 and st.k_len % 4 == 0 else 1
        streaming = fixed + ((lanes + 2) * 4 + cu.reg_word_bytes - 1) // cu.reg_word_bytes
        if cu.resident_tgs(groups, streaming, partial_bytes):
            return groups, 0
    from .codec_algebra import NoFeasiblePlanError
    raise NoFeasiblePlanError(f"No resident activation row group on {cu.reg_file_words} register words and {cu.max_warps_per_cu} warps")


def row_simdgroups(spec, cu):
    return row_activation_layout(spec, cu)[0]


def _lane_block_values(st: TransducerStratum, simd_width: int) -> int:
    block = st.scale_block_k or (st.k_len if st.scale_fmt else 0)
    if st.residual_bits < 8 or st.activation_radix_spec or not block or st.k_len % block or block % simd_width:
        return 0
    return block // simd_width


def activation_encode_work(
    spec: CodecTransducerSpec, rows: int, cu
) -> tuple[int, int, int]:
    """Count logical source gathers, permutation loads and scalar arithmetic in the encoding passes.

    Arithmetic counts one reciprocal/divide, round, clamp or conversion per scalar
    instruction. Row reductions count their binary combines.
    """
    groups, cache_values = row_activation_layout(spec, cu)
    reads = perm_reads = ops = 0
    for st in _encoding_stages(spec):
        k = st.k_len
        cached = _lane_block_values(st, cu.warp_size * groups)
        if cache_values is not None and cached > cache_values:
            cached = 0
        rs = st.activation_radix_spec
        pack = rs.row_pack if rs else 1
        if rs and st.residual_of is not None:
            pack = lcm(pack, st.radix_spec.row_pack)
        physical_rows = (rows + pack - 1) // pack * pack
        elements = physical_rows * k
        bk = st.scale_block_k or k
        blocks = physical_rows * ((k + bk - 1) // bk)
        quant = 3  # divide, round-to-nearest-even, clamp
        digit_pack = (
            3  # convert to integer, multiply by radix power, add to packed byte
        )
        if st.stratum_kind == StratumKind.BF16:
            nreads, work = elements, elements
        elif st.stratum_kind == StratumKind.FP16:
            nreads = elements if cached else 2 * elements
            work = 4 * elements + blocks
        elif oz := st.ozaki_spec:
            cp = oz.active_phase_channels
            width = (k + cp - 1) // cp
            blocks = rows * (width // bk)
            nreads = 2 * elements
            centered = int(oz.unsigned_intra_block and cp == 1)
            # Abs/max or extrema and sum; scale; quantization; centered modular reduction.
            reduction = (3 if centered else 2) * elements
            scale = (8 if centered else 3) * blocks
            to_int = (3 + centered) * elements
            residue_count = rows * width * cp * len(oz.moduli)
            barrett = 9  # bias, mul_hi, multiply, subtract, two compares/subtracts/selects minus shared subtract
            ntt = (2 * cp - 1) if cp > 1 else 0
            work = reduction + scale + to_int + residue_count * (barrett + ntt)
        elif st.residual_of is not None or st.radix_spec is None:
            nreads = elements if cached else 2 * elements
            work = elements * 2 + blocks
            if st.residual_of is None:
                work += elements * (quant + 1)
            else:
                # Quantize/reconstruct base once, subtract it, then quantize both cross-term operands.
                work += blocks + elements * (2 * quant + 4)
                if st.residual_bits < 8:
                    work += elements * (3 + 2 * (st.residual_bits == 2))
                if rs:
                    work += blocks * 2 + elements * (quant + 2 * digit_pack)
        else:
            rs = st.radix_spec
            affine = int(rs.unsigned_intra_block)
            nreads = elements * (2 + affine)
            work = elements * (2 + affine + quant + digit_pack) + blocks
        reads += nreads
        perm_reads += nreads * len(st.permutations)
        ops += work
    return reads, perm_reads, ops


def activation_source_index(em, row, col, layout):
    row_stride, col_stride, offset = layout
    idx = em.linear_offset_i64([(row, row_stride), (col, col_stride)])
    return em.i64_add_const(idx, offset) if offset else idx


def emit_activation_seam(
    name: str,
    spec: CodecTransducerSpec,
    rows: int,
    *,
    simd_width: int,
    eval_col: Expression | None = None,
    source_args: SourceArgs = (("buf_r", "bfloat", "X"),),
    coherent_in_va: bool = False,
    subgroups: int = 1,
    row_groups: int = 1,
    cache_values: int | None = None,
    cacheline_bytes: int = 0,
    source_layout: tuple[int, int, int] | None = None,
) -> tuple[AirKernelSpec, str]:
    """Map independent scale reductions and copy spans to SIMD groups."""
    em = _AirFuncEmitter(name, strict_ieee=True)
    ret = em.extract_group_and_guard(2, (("block_group", None), ("row_idx", rows)))
    em.emit(f"  %lane = urem i32 %tid, {simd_width}")
    em.emit(f"  %sg = udiv i32 %tid, {simd_width}")
    group_col = em.i32_add(em.i32_mul("%block_group", subgroups), "%sg")
    zero, one = _f32_llvm_hex(0), _f32_llvm_hex(1)
    lane, width, partial = "%lane", simd_width, ""
    if row_groups > 1:
        lane, width, group_col = "%tid", simd_width * row_groups, "0"
        partial = em.add_tg_array("partial_max", row_groups)
    lane0 = em.i32_cmp("eq", lane, 0)
    contiguous = (eval_col is None and source_args[0][1] == "float" and
                  (source_layout is None or source_layout == (spec.k_dim, 1, 0)))
    if eval_col is None:
        _, src_ty, src_name = source_args[0]
        if coherent_in_va:
            _emit_va_deref_bf16(em)
            source_args = (("buf_r", "i64", src_name),)

        def eval_col(builder, row, col):
            idx = activation_source_index(
                builder, row, col, source_layout or (spec.k_dim, 1, 0)
            )
            if coherent_in_va:
                return _load_bf16_elem_f32_coh(builder, "%X_raw", idx, "src")
            ptr = builder.op(
                "src",
                f"getelementptr {src_ty}, {src_ty} addrspace(1)* %{src_name}, i64 {idx}",
            )
            value = builder.op("value", f"load {src_ty}, {src_ty} addrspace(1)* {ptr}")
            return (
                value
                if src_ty == "float"
                else builder.op("x", f"fpext {src_ty} {value} to float")
            )

    def store(name, ty, idx, value):
        ptr = em.op("dst", f"getelementptr {ty}, {ty} addrspace(1)* %{name}, i64 {idx}")
        em.emit(f"  store {ty} {value}, {ty} addrspace(1)* {ptr}")

    def quant(x, scale, limit):
        divisor = em.f32_sel(em.f32_cmp("oeq", scale, zero), one, scale)
        rounded = em.air_f32("fast_rint", em.f32_div(x, divisor))
        return em.air_fclamp(rounded, _f32_llvm_hex(-limit), _f32_llvm_hex(limit))

    def reduce(length, terms):
        # terms are (SIMD operation, initial value, local element expression)
        def accumulate(i, accs):
            return tuple(
                (em.f32_add if op == "sum" else em.air_fmax)(a, value(i))
                for a, (op, _, value) in zip(accs, terms)
            )

        vals = em.emit_for_loop(
            lane,
            length,
            width,
            accumulate,
            carried=tuple(
                (f"r{i}", "float", init) for i, (_, init, _) in enumerate(terms)
            ),
        )
        return tuple(
            (_emit_wg_sum_f32 if op == "sum" else _emit_wg_max_f32)(em, v, row_groups, partial, "red")
            for v, (op, _, _) in zip(vals, terms)
        )

    def encode_stratum(st: TransducerStratum, group: str):
        streams = _streams(st, rows, spec)
        data, _, _ = streams[0]
        k = st.k_len

        def read(row, local):
            col = em.i32_add(local, st.k_start) if st.k_start else local
            for p in reversed(st.permutations):
                pi = em.i32_sub(col, p.k_start) if p.k_start else col
                ptr = em.op(
                    "perm_ptr",
                    f"getelementptr i32, i32 addrspace(1)* %{p.stream}, i32 {pi}",
                )
                pi = em.op("perm", f"load i32, i32 addrspace(1)* {ptr}")
                col = em.i32_add(pi, p.k_start) if p.k_start else pi
            return eval_col(em, row, col)

        if len(streams) == 1:
            ty = STREAM_AIR_TYPE[streams[0][1]]

            def write_float(i, _):
                v = em.op("bf", f"fptrunc float {read('%row_idx', i)} to {ty}")
                store(
                    data, ty, em.linear_offset_i64([("%row_idx", k), (i, 1)]), v
                )

            col = em.i32_add(em.i32_mul(group, simd_width), "%lane")
            if k % simd_width:
                em.emit_if(em.i32_cmp("ult", col, k), lambda: write_float(col, ()))
            else:
                write_float(col, ())
            return

        scale_name, scale_ty, _ = streams[1]
        if oz := st.ozaki_spec:
            layout = oz.layout(k)
            padded = layout.width * layout.channels
            done = em.lbl("ozaki_done")

            def oz_read(i, tag):
                if padded == k:
                    return read("%row_idx", i)
                return em.emit_if_val(
                    em.i32_cmp("ult", i, k), lambda: read("%row_idx", i), zero
                )

            _emit_row_quant_or_fwht_tail(
                em,
                cols=padded,
                nsg=1,
                rbase=em.linear_offset_i64([("%row_idx", padded)]),
                out_buf="%" + data,
                scale_buf="%" + scale_name,
                scale_idx=em.zext32("%row_idx"),
                sbase=None,
                out_atom=TensorAtom.INT8_SYM,
                do_fwht=False,
                do_qi8=True,
                scale_mode=ScaleGranularity.PER_ROW,
                q_a_max=_INT8_QMAX,
                outlier_split_k=0,
                rad_hoist_mask=None,
                use_tg_cache=False,
                eval_col=oz_read,
                eval_pair_vec=None,
                ret_blk=done,
                tg_pfx=data,
                ozaki_cfg=layout,
                rows_tot=rows,
            )
            em.label(done)
            return

        rs = st.activation_radix_spec
        pack, base, limit = (
            (rs.row_pack, rs.base_a, rs.q_a_max) if rs else (1, 1, _INT8_QMAX)
        )
        bits = st.residual_bits
        if bits < 8:
            limit = (1 << (bits-1)) - 1
        is_residual = st.residual_of is not None
        coarse_rs = st.radix_spec if is_residual else None
        group_pack = lcm(pack, coarse_rs.row_pack) if coarse_rs else pack
        block = st.scale_block_k or k
        blocks = (k + block - 1) // block
        packed_rows = (rows + group_pack - 1) // group_pack

        base_st = spec.strata[st.residual_of] if is_residual else st
        if is_residual:
            base_data, base_scale_stream = _streams(base_st, rows, spec)
        if coarse_rs:
            coarse_data, coarse_scale_stream = _coarse_streams(spec, st, rows)

        def write_group():
            def encode_block(b, _):
                start = em.i32_mul(b, block)
                remaining = em.i32_sub(str(k), start)
                length = em.i32_sel(
                    em.i32_cmp("ult", remaining, block), remaining, block
                )
                def data_index(target, row, i):
                    if block_major_data(spec, target, rows, cacheline_bytes):
                        off = em.i64_mul(em.zext32(start), rows)
                        within = em.i64_mul(em.zext32(row), em.zext32(length))
                        return em.i64_add(em.i64_add(off, within), em.zext32(i))
                    return em.linear_offset_i64([(row, k), (start, 1), (i, 1)])

                per_lane = _lane_block_values(st, width)
                if cache_values is not None and per_lane > cache_values:
                    per_lane = 0
                vector = row_groups > 1 and contiguous and not st.permutations and not st.k_start and k % 4 == 0
                pairs = st.stratum_kind == StratumKind.FP16 and per_lane and per_lane % 2 == 0
                span = 4 if vector and per_lane % 4 == 0 else (2 if pairs else 1)
                lane_columns = tuple(
                    em.i32_add(em.i32_mul(lane, span), (i//span)*span*width + i%span)
                    for i in range(per_lane)
                )

                def load4(row, col):
                    idx = em.linear_offset_i64([(row, k), (col, 1)])
                    ptr = em.op("src", f"getelementptr float, float addrspace(1)* %{source_args[0][2]}, i64 {idx}")
                    ptr = em.op("vec", f"bitcast float addrspace(1)* {ptr} to <4 x float> addrspace(1)*")
                    vec = em.op("x4", f"load <4 x float>, <4 x float> addrspace(1)* {ptr}, align 4")
                    return [em.op("x", f"extractelement <4 x float> {vec}, i32 {j}") for j in range(4)]

                digits = []
                base_fields = []

                def prepare_digit(digit):
                    row = em.i32_add(em.i32_mul("%row_idx", group_pack), digit)
                    valid = em.i32_cmp("ult", row, rows)
                    safe_row = em.i32_sel(valid, row, 0)
                    x = lambda i, r=safe_row: read(r, em.i32_add(start, i))
                    row_sum = zero
                    if lane_columns:
                        if span == 4:
                            values = dict(zip(lane_columns, (v for i in lane_columns[::4] for v in load4(row, i))))
                        else:
                            values = {i: x(i) for i in lane_columns}
                        x = values.__getitem__
                        peaks = [em.air_f32("fast_fabs", v) for v in values.values()]
                        while len(peaks) > 1:
                            peaks = [em.air_fmax(a, b) for a, b in zip(peaks[::2], peaks[1::2])] + (
                                peaks[-1:] if len(peaks) % 2 else [])
                        maximum = _emit_wg_max_f32(em, peaks[0], row_groups, partial, "max")
                    elif vector:
                        def peak(i, acc):
                            value, = acc
                            for v in load4(row, em.i32_mul(i, 4)):
                                value = em.air_fmax(value, em.air_f32("fast_fabs", v))
                            return (value,)
                        local, = em.emit_for_loop(lane, k // 4, width, peak, carried=(("peak", "float", zero),))
                        maximum = _emit_wg_max_f32(em, local, row_groups, partial, "max")
                    else:
                        (maximum,) = reduce(
                            length, (("max", zero, lambda i: em.air_f32("fast_fabs", x(i))),),
                        )
                    scale = maximum if st.stratum_kind == StratumKind.FP16 else em.f32_div(
                        maximum, _f32_llvm_hex(_INT8_QMAX if is_residual else limit))
                    if is_residual:
                        if base_scale_stream[1] is ExecCodomain.F16:
                            stored = em.op("base_half", f"fptrunc float {scale} to half")
                            scale = em.op("base_f", f"fpext half {stored} to float")
                        base_scale = scale
                        coarse_scale = (
                            em.f32_div(
                                em.f32_mul(scale, _f32_llvm_hex(_INT8_QMAX)),
                                _f32_llvm_hex(coarse_rs.q_a_max),
                            )
                            if coarse_rs
                            else None
                        )
                        base_fields.append((base_scale, coarse_scale, row))
                        scale = em.f32_div(scale, _f32_llvm_hex(8 if bits == 2 else 2 * limit + 1))
                    if scale_ty is ExecCodomain.F16:
                        stored = em.op("scale_half", f"fptrunc float {scale} to half")
                        scale = em.op("scale_f", f"fpext half {stored} to float")
                    threshold = scale
                    if rs and rs.unsigned_intra_block and not is_residual:
                        (row_sum,) = reduce(length, (("sum", zero, x),))
                    scale_idx = em.linear_offset_i64([(row, blocks), (b, 1)])

                    def write_scale():
                        store(scale_name, STREAM_AIR_TYPE[scale_ty], scale_idx, stored if scale_ty is ExecCodomain.F16 else scale)
                        if rs and rs.unsigned_intra_block and st.residual_of is None:
                            store(
                                scale_name,
                                "float",
                                em.i64_add_const(scale_idx, rows * blocks),
                                row_sum,
                            )
                        if is_residual:
                            store(
                                base_scale_stream[0],
                                STREAM_AIR_TYPE[base_scale_stream[1]],
                                scale_idx,
                                em.op("bs", f"fptrunc float {base_scale} to half") if base_scale_stream[1] is ExecCodomain.F16 else base_scale,
                            )
                            if coarse_rs:
                                store(coarse_scale_stream[0], "float", scale_idx, coarse_scale)

                    em.emit_if(em.i1_and(valid, lane0), write_scale)
                    digits.append((x, threshold, valid))

                for digit in range(group_pack):
                    prepare_digit(digit)

                def fold_digit(acc, value, threshold, valid, limit, multiplier):
                    q = em.op(
                        "q", f"fptosi float {quant(value, threshold, limit)} to i32"
                    )
                    term = em.i32_mul(em.i32_sel(valid, q, 0), multiplier, flags="")
                    return em.i32_add(acc, term, flags="")

                def write(i, _):
                    if st.stratum_kind == StratumKind.FP16:
                        load_x, scale, _ = digits[0]
                        divisor = em.f32_sel(em.f32_cmp("oeq", scale, zero), one, scale)
                        value = em.f32_div(load_x(i), divisor)
                        store(data, "half", data_index(st, "%row_idx", i), em.op("half_q", f"fptrunc float {value} to half"))
                        return
                    packed = ["0"] * (group_pack // pack)
                    coarse_pack = coarse_rs.row_pack if coarse_rs else group_pack
                    coarse_packed = ["0"] * (group_pack // coarse_pack)
                    for digit, (load_x, threshold, valid) in enumerate(digits):
                        value = load_x(i)
                        if base_fields:
                            base_scale, coarse_scale, row = base_fields[digit]
                            q_base = quant(value, base_scale, _INT8_QMAX)
                            base_value = em.f32_mul(base_scale, q_base)
                            base_idx = data_index(base_st, row, i)
                            em.emit_if(
                                valid,
                                lambda idx=base_idx, q=q_base: store(
                                    base_data[0],
                                    "i8",
                                    idx,
                                    em.op("base_q", f"fptosi float {q} to i8"),
                                ),
                            )
                            value = em.f32_sub(value, base_value)
                            if coarse_rs:
                                group, lane = divmod(digit, coarse_pack)
                                coarse_packed[group] = fold_digit(
                                    coarse_packed[group], base_value, coarse_scale, valid,
                                    coarse_rs.q_a_max, coarse_rs.base_a**lane,
                                )
                        group, lane = divmod(digit, pack)
                        packed[group] = fold_digit(packed[group], value, threshold, valid, limit, base**lane)

                    def store_groups(name, groups, lane_pack):
                        first = em.i32_mul("%row_idx", len(groups))
                        for group, value in enumerate(groups):
                            row = em.i32_add(first, group)
                            idx = data_index(st, row, i)
                            byte = em.op("packed", f"trunc i32 {value} to i8")
                            if len(groups) > 1 and rows % group_pack:
                                em.emit_if(
                                    em.i32_cmp("ult", row, (rows + lane_pack - 1) // lane_pack),
                                    lambda: store(name, "i8", idx, byte),
                                )
                            else:
                                store(name, "i8", idx, byte)

                    store_groups(data, packed, pack)
                    if coarse_rs:
                        store_groups(coarse_data[0], coarse_packed, coarse_pack)

                if bits < 8:
                    lanes = 8 // bits
                    def pack_byte(j, _):
                        x, step, _ = digits[0]
                        scale, _, row = base_fields[0]
                        byte = "0"
                        for lane in range(lanes):
                            i = em.i32_add(em.i32_mul(j, lanes), lane)
                            def encode(i=i):
                                value = x(i)
                                q = quant(value, scale, _INT8_QMAX)
                                store(base_data[0], "i8", data_index(base_st, row, i),
                                      em.op("base_q", f"fptosi float {q} to i8"))
                                delta = em.f32_sub(value, em.f32_mul(scale, q))
                                if bits == 2:
                                    divisor = em.f32_sel(em.f32_cmp("oeq", step, zero), one, step)
                                    mid = em.f32_sub(em.f32_div(delta, divisor), one)
                                    rounded = em.air_f32("fast_rint", em.f32_mul(mid, _f32_llvm_hex(0.5)))
                                    result = em.air_fclamp(rounded, _f32_llvm_hex(-2), one)
                                else:
                                    result = quant(delta, step, limit)
                                return em.op("res_q", f"fptosi float {result} to i32")
                            digit = encode() if k % lanes == 0 else em.emit_if_val(
                                em.i32_cmp("ult", i, length), encode, "0", ty="i32")
                            masked = em.op("mask", f"and i32 {digit}, {(1<<bits)-1}")
                            byte = em.i32_add(byte, em.i32_mul(masked, 1 << (bits*lane)))
                        idx = em.linear_offset_i64([(row, (k+lanes-1)//lanes), (b, block//lanes), (j, 1)])
                        store(data, "i8", idx, em.op("packed", f"trunc i32 {byte} to i8"))
                    count = em.op("bytes", f"udiv i32 {em.i32_add(length, lanes-1)}, {lanes}")
                    em.emit_for_loop("%lane", count, simd_width, pack_byte)
                elif span == 4:
                    load_x, scale, _ = digits[0]
                    half = st.stratum_kind == StratumKind.FP16
                    ty = "half" if half else "i8"
                    divisor = em.f32_sel(em.f32_cmp("oeq", scale, zero), one, scale)

                    def store4(col, values):
                        packed = "undef"
                        for j, x in enumerate(values):
                            if half:
                                v = em.op("half_q", f"fptrunc float {em.f32_div(x, divisor)} to half")
                            else:
                                v = em.op("byte", f"fptosi float {quant(x, scale, limit)} to i8")
                            packed = em.op("pack", f"insertelement <4 x {ty}> {packed}, {ty} {v}, i32 {j}")
                        idx = data_index(st, "%row_idx", col)
                        dst = em.op("dst", f"getelementptr {ty}, {ty} addrspace(1)* %{data}, i64 {idx}")
                        ptr = em.op("dst4", f"bitcast {ty} addrspace(1)* {dst} to <4 x {ty}> addrspace(1)*")
                        em.emit(f"  store <4 x {ty}> {packed}, <4 x {ty}> addrspace(1)* {ptr}, align 4")

                    if lane_columns:
                        for j in range(0, per_lane, 4):
                            store4(lane_columns[j], map(load_x, lane_columns[j:j+4]))
                    else:
                        def write4(i, _):
                            col = em.i32_mul(i, 4)
                            store4(col, load4("%row_idx", col))
                        em.emit_for_loop(lane, k // 4, width, write4)
                elif pairs:
                    load_x, scale, _ = digits[0]
                    divisor = em.f32_sel(em.f32_cmp("oeq", scale, zero), one, scale)
                    def pair(x, y):
                        first = em.op("pair", f"insertelement <2 x float> undef, float {x}, i32 0")
                        return em.op("pair", f"insertelement <2 x float> {first}, float {y}, i32 1")
                    scales = pair(divisor, divisor)
                    for i, j in zip(lane_columns[::2], lane_columns[1::2]):
                        values = pair(load_x(i), load_x(j))
                        unit = em.op("unit", f"fdiv <2 x float> {values}, {scales}")
                        packed = em.op("packed", f"fptrunc <2 x float> {unit} to <2 x half>")
                        idx = data_index(st, "%row_idx", i)
                        dst = em.op("dst", f"getelementptr half, half addrspace(1)* %{data}, i64 {idx}")
                        ptr = em.op("pair_dst", f"bitcast half addrspace(1)* {dst} to <2 x half> addrspace(1)*")
                        em.emit(f"  store <2 x half> {packed}, <2 x half> addrspace(1)* {ptr}, align 2")
                elif lane_columns:
                    for i in lane_columns:
                        write(i, ())
                else:
                    em.emit_for_loop(lane, length, width, write)

            encode_block(group, ())

        em.emit_if(em.i32_cmp("ult", "%row_idx", packed_rows), write_group)

    outputs, views = activation_layout(spec, rows)
    for line in views:
        em.emit(line)
    first = 0
    for st in _encoding_stages(spec):
        count = _stage_groups(st, simd_width)
        group = em.i32_sub(group_col, first, flags="") if first else group_col
        em.emit_if(em.i32_cmp("ult", group, count), lambda: encode_stratum(st, group))
        first += count
    em.br(ret)
    args = (
        *source_args,
        *(("buf_r", STREAM_AIR_TYPE[ty], n) for n, ty, _ in permutation_streams(spec)),
        *(("buf_w", STREAM_AIR_TYPE[ty], n) for n, ty, _ in outputs),
        ("tid", "", "tid"),
        ("group_u2", "", "group"),
    )
    return em.finish_kernel(args, ret, max_wg=simd_width * subgroups)
