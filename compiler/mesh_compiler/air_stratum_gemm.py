"""AIR lowering of a packed per-stratum bilinear contraction."""

from __future__ import annotations

from .scheduled_tile_ir import (
    residual_product_basis, schedule_stratum_contraction, stratum_accumulator_layout,
)
from .physical_types import OperandSide, StreamBinding

from .codec_types import ExecCodomain, StratumKind

from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, Any

from .air_emitter import (
    _BK_FULL,
    _DESC_TY,
    _NAX_OP_RUN,
    _NAX_TG_DV_RUN,
    _NAX_TG_RUN_I8,
    AirKernelSpec,
    _ct_run,
    _ct_desc_copy,
    _ct_setup,
    _CtCfg,
    _emit_coord_ptrs,
    _emit_nax_epilogue_f32,
    _emit_strided_allocas,
    _emit_tensor_init_2d,
    _emit_tensor_meta_setup,
    _extract_air_layout_2d,
    _f32_llvm_hex,
    _format_air_sig,
    _log2_exact,
)
from .codec_algebra import INT8_SCALE_LAYOUTS, RadixSpec, StreamLutCode

if TYPE_CHECKING:
    from .air_emitter import AirModuleBuilder
    from .codec_micro_ir import CodecTransducerSpec
    from .tile_morphism_ir import CtaTraversalSpec


def _radix_places(rad: RadixSpec) -> list[tuple[int, int, int]]:
    return sorted(
        (rad.base_a**u * rad.base_w**v, u, v) for u in range(rad.row_pack) for v in range(rad.col_pack)
    )


class _Body:
    def __init__(self):
        self.workgroup_barrier = False
        self.lines = []
        self.serial = 0
        self.block = "entry"

    def emit(self, ir):
        self.lines.append(ir)

    def value(self, ir):
        self.serial += 1
        v = f"%v{self.serial}"
        self.emit(f"  {v} = {ir}")
        return v

    def label(self, name):
        self.block = name
        self.emit(f"{name}:")

    def jump(self, name):
        self.emit(f"  br label %{name}")

    def loop(self, tag, start, limit, step, body, *, unroll_full=False):
        pred = self.block
        self.jump(tag)
        self.label(tag)
        i = self.value(f"phi i32 [ {start}, %{pred} ], [ %{tag}_next, %{tag}_latch ]")
        ok = self.value(f"icmp ult i32 {i}, {limit}")
        self.emit(f"  br i1 {ok}, label %{tag}_body, label %{tag}_end")
        self.label(f"{tag}_body")
        advance = body(i)
        self.jump(f"{tag}_latch")
        self.label(f"{tag}_latch")
        self.emit(f"  %{tag}_next = add nuw i32 {i}, {advance if step is None else step}")
        self.emit(f"  br label %{tag}" + (", !llvm.loop !99" if unroll_full else ""))
        self.label(f"{tag}_end")

    def ptr(self, ty, space, base, index):
        return self.value(f"getelementptr inbounds {ty}, {ty} addrspace({space})* {base}, i32 {index}")

    def load(self, ty, space, ptr):
        return self.value(f"load {ty}, {ty} addrspace({space})* {ptr}")

    def barrier(self):
        self.workgroup_barrier = True
        self.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")


def _crt_fraction(b, vals, moduli):
    """Return the exact centered Garner integer divided by the modulus product."""
    from . import air_garner
    words = ["0"] * air_garner.layout(moduli)[1]
    for j, val in enumerate(vals):
        words = air_garner.step(b.value, moduli, j, val, words)
    return air_garner.fraction(b.value, moduli, words, _f32_llvm_hex)


def _radix_digits(b, remainder, rad):
    digits = {}
    for place, u, v in reversed(_radix_places(rad)):
        if place == 1:
            digits[u, v] = remainder
            continue
        quotient = b.value(f"sdiv i32 {remainder}, {place}")
        rem = b.value(f"srem i32 {remainder}, {place}")
        up = b.value(f"icmp sgt i32 {rem}, {place // 2}")
        down = b.value(f"icmp slt i32 {rem}, {-(place // 2)}")
        inc = b.value(f"zext i1 {up} to i32")
        dec = b.value(f"sext i1 {down} to i32")
        adjustment = b.value(f"add i32 {inc}, {dec}")
        digits[u, v] = b.value(f"add i32 {quotient}, {adjustment}")
        adjust_place = b.value(f"mul i32 {adjustment}, {place}")
        remainder = b.value(f"sub i32 {rem}, {adjust_place}")
    return digits


@cache
def reconstruction_op_counts(radix: RadixSpec | None, moduli: tuple[int, ...]) -> tuple[int, int]:
    body = _Body()
    if radix is not None:
        _radix_digits(body, "%dot", radix)
    elif moduli:
        _crt_fraction(body, tuple(f"%r{i}" for i in range(len(moduli))), moduli)
    float_ops = sum(line.partition(" = ")[2].startswith(("fmul ", "sitofp ", "uitofp ", "fadd float ", "fsub float ")) for line in body.lines)
    return len(body.lines) - float_ops, float_ops


def _emit_unpack(b, stream, st, bits, data, buf, k, offset, width, origin, extent, wg, label):
    """One packed load per thread, with contiguous lane stores in shared memory."""
    lanes = 8 // bits
    shift = lanes.bit_length() - 1
    lut = None
    if isinstance(st.codec, StreamLutCode):
        lut = stream(st.stream_prefix + "lut", "i8", StreamBinding(OperandSide.W, st.stream_path + "lut"))

    def decode(packed, lane):
        high = b.value(f"shl i8 {packed}, {8-bits*(lane+1)}")
        if lut:
            code = b.value(f"lshr i8 {high}, {8-bits}")
            entry = b.value(f"zext i8 {code} to i32")
            return b.load("i8", 1, b.ptr("i8", 1, lut, entry))
        digit = b.value(f"ashr i8 {high}, {8-bits}")
        if bits == 2 and st.residual_of is not None:
            digit = b.value(f"shl i8 {digit}, 1")
            digit = b.value(f"or i8 {digit}, 1")
        return digit

    def load_byte(row, col):
        row = b.value(f"add nuw i32 {origin}, {row}")
        start = b.value(f"mul nuw i32 {row}, {(k+lanes-1)//lanes}")
        idx = b.value(f"add nuw i32 {start}, {col}")
        return b.load("i8", 1, b.ptr("i8", 1, data, idx))

    first_byte = b.value(f"lshr i32 {offset}, {shift}")
    if isinstance(width, int) and width % (4 * lanes) == 0:
        stride = width // (4 * lanes)
        dst = b.value(f"bitcast i8 addrspace(3)* {buf} to i32 addrspace(3)*")

        def expand(row, col, i):
            row = b.value(f"add nuw i32 {origin}, {row}")
            start = b.value(f"mul nuw i32 {row}, {(k+lanes-1)//lanes}")
            idx = b.value(f"add nuw i32 {start}, {first_byte}")
            byte_offset = b.value(f"shl i32 {col}, 2")
            idx = b.value(f"add nuw i32 {idx}, {byte_offset}")
            src = b.ptr("i8", 1, data, idx)
            ptr = b.value(f"bitcast i8 addrspace(1)* {src} to i32 addrspace(1)*")
            word = b.value(f"load i32, i32 addrspace(1)* {ptr}, align 1")
            base = b.value(f"mul nuw i32 {i}, {lanes}")
            for group in range(lanes):
                value = "undef"
                for lane in range(4):
                    digit = group * 4 + lane
                    if digit % lanes == 0:
                        byte = b.value(f"lshr i32 {word}, {8 * (digit // lanes)}")
                        packed = b.value(f"trunc i32 {byte} to i8")
                    val = decode(packed, digit % lanes)
                    value = b.value(f"insertelement <4 x i8> {value}, i8 {val}, i32 {lane}")
                result = b.value(f"bitcast <4 x i8> {value} to i32")
                dest = b.ptr("i32", 3, dst, b.value(f"add nuw i32 {base}, {group}"))
                b.emit(f"  store i32 {result}, i32 addrspace(3)* {dest}, align 4")

        if stride & (stride - 1):
            def expand_row(row):
                start = b.value(f"mul nuw i32 {row}, {stride}")
                def expand_word(col):
                    expand(row, col, b.value(f"add nuw i32 {start}, {col}"))
                b.loop(label + "_word", "%tid", stride, wg, expand_word, unroll_full=True)
            b.loop(label, 0, extent, 1, expand_row)
        else:
            def expand_word(i):
                row = b.value(f"lshr i32 {i}, {stride.bit_length()-1}")
                col = b.value(f"and i32 {i}, {stride-1}")
                expand(row, col, i)
            count = extent * stride if isinstance(extent, int) else b.value(f"mul nuw i32 {extent}, {stride}")
            b.loop(label, "%tid", count, wg, expand_word, unroll_full=isinstance(count, int))
    else:
        # Partial packed bytes at either end of a ragged window.
        end = b.value(f"add nuw i32 {offset}, {width}")
        rounded = b.value(f"add nuw i32 {end}, {lanes-1}")
        limit = b.value(f"lshr i32 {rounded}, {shift}")
        start = b.value(f"add nuw i32 {first_byte}, %tid")
        def expand_row(row):
            base_idx = b.value(f"mul nuw i32 {row}, {width}")
            def expand_tail(col):
                packed = load_byte(row, col)
                first = b.value(f"shl i32 {col}, {shift}")
                rel = b.value(f"sub i32 {first}, {offset}")
                for lane in range(lanes):
                    pos = b.value(f"add i32 {rel}, {lane}")
                    valid = b.value(f"icmp ult i32 {pos}, {width}")
                    store = f"{label}_lane{lane}"
                    b.emit(f"  br i1 {valid}, label %{store}, label %{store}_done")
                    b.label(store)
                    idx = b.value(f"add nuw i32 {base_idx}, {pos}")
                    dest = b.ptr("i8", 3, buf, idx)
                    b.emit(f"  store i8 {decode(packed, lane)}, i8 addrspace(3)* {dest}")
                    b.jump(store + "_done")
                    b.label(store + "_done")
            b.loop(label, start, limit, wg, expand_tail)
        b.loop(label + "_row", 0, extent, 1, expand_row)


def emit_stratum_gemm(
    builder: AirModuleBuilder,
    name: str,
    ts: CodecTransducerSpec,
    m: int | None,
    n: int,
    bm: int,
    bn: int,
    nsg: int,
    epilogue: Any,
    sram_bytes: int | None,
    simd_width: int | None,
    accum_out: bool = False,
    scale_const: float | None = None,
    layout_o: Any = None,
    coherent_out: bool = False,
    coherent_out_volatile: bool = True,
    cta_traversal: CtaTraversalSpec | None = None,
    output_float: bool = False,
    native_k: int | None = None,
    cacheline_bytes: int = 0,
) -> AirKernelSpec:
    from .nax_activation import STREAM_AIR_TYPE, block_major_data

    if m is None:
        raise ValueError("Per-stratum contraction requires solved extents")
    if simd_width is None or simd_width <= 0:
        raise ValueError("Per-stratum contraction requires the target SIMD width")
    kinds = {st.stratum_kind for st in ts.strata}
    if unsupported := kinds - {StratumKind.ZERO, StratumKind.BF16, StratumKind.FP16, StratumKind.DIRECT_I8, StratumKind.MR, StratumKind.OZAKI}:
        raise ValueError(f"No packed NAX operands for strata {sorted(unsupported)}")
    b = _Body()
    wg = simd_width * nsg
    dc, tc = builder.cap.dtype_codes, builder.cap.tensor_dtype_codes
    args = {}
    defs = []
    allocas = []

    bindings = {}

    def stream(key, ty, binding):
        bindings[key] = binding
        if key in args and args[key] != ty:
            raise ValueError(f"Incompatible packed stream {key}")
        args[key] = ty
        return "%" + key

    def scratch(key, count):
        sym = f"@{name}_{key}"
        defs.append(f"{sym} = internal addrspace(3) global [{count} x float] undef, align 16")
        return (
            f"getelementptr inbounds ([{count} x float], [{count} x float] addrspace(3)* {sym}, i32 0, i32 0)"
        )

    owner, exchanges = stratum_accumulator_layout(ts)
    schedule = schedule_stratum_contraction(
        ts, m=m, n=n, bm=bm, bn=bn, sram_bytes=sram_bytes, mma_k=native_k)
    owner_widths = set()
    for product in schedule.products:
        if not product.exchange_tile:
            block = product.scale_block_k
            step = min(product.k_chunk, product.k_window or block)
            owner_widths.add(step if product.k_len % step == 0 and block % step == 0 else _BK_FULL)
    owner_k = next(iter(owner_widths)) if len(owner_widths) == 1 else _BK_FULL
    if owner != ExecCodomain.I8 or not native_k or owner_k % native_k:
        owner_k = _BK_FULL
    single_chunked = len(schedule.products) == 1 and schedule.products[0].k_chunk < schedule.products[0].scale_block_k
    owner_b = "i4" if any(p.device_i4 for p in schedule.products) else owner.value
    acc_ct = _CtCfg(bm, bn, owner_k, dc[owner.value], dc[owner_b], dc["f32" if owner != ExecCodomain.I8 else "i32"],
                    mode=int(owner != ExecCodomain.I8 or single_chunked))
    words = schedule.sram_bytes // 4
    if sram_bytes is not None and 4 * words > sram_bytes:
        raise ValueError("Per-stratum accumulator and scales exceed solved threadgroup memory")
    workspace = scratch("workspace", words) if words else None
    b.emit("  %tsz = call i64 @mesh_tensor_size() #11")
    for tag in ("A", "B"):
        b.emit(f"  %t{tag}_raw = alloca i8, i64 %tsz, align 8")
        b.emit(_emit_strided_allocas(tag))
        b.emit(_emit_tensor_meta_setup(tag, None, None))
    b.emit("  %coord = alloca [2 x i32], align 4")
    b.emit(_emit_coord_ptrs())
    b.emit("  %sgsz = call i32 @air.get_simdgroup_size.i32() #11")
    b.emit(f"  %nt = mul nuw i32 %sgsz, {nsg}")
    axes = {}
    gx, gy = (b.value(f"extractelement <2 x i32> %group, i32 {axis}") for axis in range(2))
    gm, gn = schedule.grid_m, schedule.grid_n
    embedded = cta_traversal is not None and (cta_traversal.m_tiles, cta_traversal.n_tiles) == (gm, gn)
    if embedded:
        pos = b.value(f"mul nuw i32 {gy}, {gm}")
        pos = b.value(f"add nuw i32 {pos}, {gx}")
        b.emit(cta_traversal.emit_air_invert_sigma(pos, tm_out="%gx", tn_out="%gy", pfx="stratum_sw"))
        gx, gy = "%gx", "%gy"
    for g, side, tile, dim in ((gx, "a", bm, m), (gy, "w", bn, n)):
        origin = b.value(f"mul nuw i32 {g}, {tile}")
        ext = tile
        if dim % tile:
            rem = b.value(f"sub nuw i32 {dim}, {origin}")
            short = b.value(f"icmp ult i32 {rem}, {tile}")
            ext = b.value(f"select i1 {short}, i32 {rem}, i32 {tile}")
        axes[side] = (origin, ext, tile, dim)

    acc_desc = f"@{name}_acc_desc"
    acc_size = f"@{name}_acc_size"
    defs.extend((acc_ct.desc_const(acc_desc), acc_ct.sz_fn(acc_size, _log2_exact(nsg))))
    allocas.extend(
        (
            f"  %acc_desc = alloca {_DESC_TY}, align 4",
            f"  %acc_size = call i64 {acc_size}() #11",
            "  %acc_raw = alloca i8, i64 %acc_size, align 4",
        )
    )
    b.emit(_ct_setup(acc_ct, "%acc_raw", "%acc_desc", acc_desc, "%nt", "%acc_base", "%acc_ne", "acc"))
    acc_count = b.value("zext i16 %acc_ne to i32")

    uniform = len(schedule.products) == 1 and schedule.products[0].aliases_owner and schedule.products[0].direct_scale
    native_int = uniform and owner == ExecCodomain.I8
    publish_scale = None
    if owner == ExecCodomain.I8 and not native_int:
        b.emit(f"  %acc_values = alloca float, i32 {acc_count}, align 4")

    def acc_ptr(tag, i16):
        if owner == ExecCodomain.I8 and not native_int:
            idx = b.value(f"zext i16 {i16} to i32")
            return b.value(f"getelementptr inbounds float, float* %acc_values, i32 {idx}")
        ptr = f"%{tag}_acc_el"
        b.emit(acc_ct.ptr(ptr, "%acc_raw", i16))
        dtype = "i32" if native_int else "float"
        return b.value(f"bitcast i8* {ptr} to {dtype}*")

    def init_acc(i):
        ptr = acc_ptr("zero", b.value(f"trunc i32 {i} to i16"))
        b.emit(f"  store float 0.0, float* {ptr}, align 4")

    def visit_acc(tag, action):
        def element(i):
            i16 = b.value(f"trunc i32 {i} to i16")
            valid = f"%{tag}_valid"
            b.emit(acc_ct.valid(valid, "%acc_raw", i16, "%nt"))
            b.emit(f"  br i1 {valid}, label %{tag}_coord, label %{tag}_skip")
            b.label(tag + "_coord")
            b.emit(acc_ct.coord("%acc_raw", i16, "%coord_i8", dc["i32"], "%nt"))
            col = b.value("load i32, i32* %coord_0")
            row = b.value("load i32, i32* %coord_1")
            rm = b.value(f"icmp ult i32 {row}, {axes['a'][1]}")
            cn = b.value(f"icmp ult i32 {col}, {axes['w'][1]}")
            inside = b.value(f"and i1 {rm}, {cn}")
            b.emit(f"  br i1 {inside}, label %{tag}_inside, label %{tag}_skip")
            b.label(tag + "_inside")
            action(row, col, acc_ptr(tag, i16))
            b.jump(tag + "_skip")
            b.label(tag + "_skip")

        b.loop(tag + "_el", 0, acc_count, 1, element)

    if not native_int:
        b.loop("init", 0, acc_count, 1, init_acc)

    def emit_product(pi, product, group):
        nonlocal publish_scale
        ast, wst = ts.strata[product.a_stratum], ts.strata[product.w_stratum]
        rad = product.radix_spec
        oz = ast.ozaki_spec
        if oz and oz.active_phase_channels != 1:
            raise ValueError("Scalar-output stratum requires real Ozaki channels")
        k = ast.k_len
        if k != wst.k_len or ast.k_start != wst.k_start:
            raise ValueError("Bilinear operand supports differ")
        ra, rw = (rad.row_pack, rad.col_pack) if rad else (1, 1)
        if bm % ra or bn % rw:
            raise ValueError("Selected tile does not contain integral packed cells")
        atom = {StratumKind.BF16: ExecCodomain.BF16, StratumKind.FP16: ExecCodomain.F16}.get(ast.stratum_kind, ExecCodomain.I8)
        ty, result = ({"bf16": "bfloat", "f16": "half"}[atom.value], "float") if atom != ExecCodomain.I8 else ("i8", "i32")
        scheduled = schedule.products[pi]
        chunk = scheduled.k_chunk
        chunked = chunk < scheduled.scale_block_k
        b_type = "i4" if scheduled.device_i4 else atom.value
        ct = _CtCfg(bm // ra, bn // rw, _BK_FULL if exchanges[pi] else owner_k, dc[atom.value], dc[b_type], dc["f32" if atom != ExecCodomain.I8 else "i32"], mode=int(chunked))
        tag = f"p{pi}"
        desc, raw, base = f"%{tag}_desc", f"%{tag}_raw", f"%{tag}_base"
        global_desc, szfn = f"@{name}_{tag}_desc", f"@{name}_{tag}_size"
        same_owner = not exchanges[pi]
        has_scales = atom == ExecCodomain.I8 or ast.scale_fmt is not None
        direct = scheduled.direct_scale
        native_accumulate = scheduled.aliases_owner
        if native_accumulate:
            desc, raw, base = "%acc_desc", "%acc_raw", "%acc_base"
        else:
            defs.extend((ct.desc_const(global_desc), ct.sz_fn(szfn, _log2_exact(nsg))))
            allocas.append(f"  {desc} = alloca {_DESC_TY}, align 4")
            size = f"%{tag}_size"
            allocas.append(f"  {size} = call i64 {szfn}() #11")
            allocas.append(f"  {raw} = alloca i8, i64 {size}, align 4")
            b.emit(_ct_setup(ct, raw, desc, global_desc, "%nt", base, f"%{tag}_nel", tag))
        block = scheduled.scale_block_k
        step = min(block, scheduled.k_window or block)
        gain = b.load("float", 1, stream(wst.gain_stream, "float", StreamBinding(OperandSide.W, wst.gain_path))) if wst.gain_stream else None
        blocks = scheduled.n_scale_blocks
        planes = scheduled.scale_planes
        batch = scheduled.stage.scale_batch
        exchange = workspace if not same_owner else None
        scale_base = bm * bn if exchange else 0
        operands = {}
        scale_buffers = {}
        block_major = set()
        for term in group:
            for side, si, pack, coarse in ((OperandSide.A, term.a_stratum, ra, term.a_coarse),
                                           (OperandSide.W, term.w_stratum, rw, term.w_coarse)):
                key = (side, si, coarse)
                if key in operands:
                    continue
                st = ts.strata[si]
                path = st.stream_path
                if coarse:
                    path += "coarse_"
                prefix = f"{side}_{path}"
                data_name = prefix + "data"
                shape = None
                if not coarse and block_major_data(ts, st, axes[side][3], cacheline_bytes):
                    block_major.add(key)
                    if side == OperandSide.W:
                        shape = block, k, n
                        data_name = f"w_blockmajor_{block}_{k}_{n}_{path}data"
                data = stream(data_name, ty, StreamBinding(side, path + "data", shape))
                scale = scale_ty = None
                if has_scales:
                    scale_ty = (
                        "half"
                        if side == OperandSide.W and st.scale_fmt is not None and INT8_SCALE_LAYOUTS[st.scale_fmt][1] is ExecCodomain.F16 and not coarse
                        else "float"
                    )
                    if side == OperandSide.A:
                        scale_ty = STREAM_AIR_TYPE[st.activation_scale_type(ts)]
                    suffix = "scale" if st.scale_block_k and not oz else "rscale"
                    scale = stream(prefix + suffix, scale_ty, StreamBinding(side, path + suffix))
                origin, ext, _, _ = axes[side]
                physical_origin = b.value(f"udiv i32 {origin}, {pack}")
                if isinstance(ext, int):
                    physical_ext = (ext + pack - 1) // pack
                else:
                    rounded = b.value(f"add nuw i32 {ext}, {pack - 1}")
                    physical_ext = b.value(f"udiv i32 {rounded}, {pack}")
                operands[key] = (data, scale, scale_ty, physical_origin, physical_ext)
                if has_scales and not direct:
                    scale_buffers[key] = b.ptr("float", 3, workspace, scale_base)
                    scale_base += planes * axes[side][2] * batch
        term_keys = [(("a", term.a_stratum, term.a_coarse), ("w", term.w_stratum, term.w_coarse)) for term in group]

        def direct_scale(key, coord):
            _, scale, sty, _, _ = operands[key]
            row = b.value(f"add nuw i32 {axes[key[0]][0]}, {coord}")
            value = b.load(sty, 1, b.ptr(sty, 1, scale, row))
            return b.value(f"fpext half {value} to float") if sty == "half" else value

        moduli = oz.moduli if oz else (None,)
        tiles = [(raw, base)]
        for mi in range(1, len(moduli) * len(group)):
            craw = f"%{tag}_raw{mi}"
            allocas.append(f"  {craw} = alloca i8, i64 {size}, align 4")
            b.emit(ct.init(craw, "%nt"))
            cbase = f"%{tag}_base{mi}"
            b.emit(ct.ptr(cbase, craw, -1))
            tiles.append((craw, cbase))

        if chunked:
            overwrite = f"%{tag}_overwrite"
            first_desc = f"@{name}_{tag}_overwrite"
            defs.append(replace(ct, mode=0).desc_const(first_desc))
            allocas.append(f"  {overwrite} = alloca {_DESC_TY}, align 4")
            b.emit(_ct_desc_copy(overwrite, first_desc, tag + "_overwrite"))

        def coordinates(i):
            b.emit(ct.coord(raw, i, "%coord_i8", dc["i32"], "%nt"))
            return b.value("load i32, i32* %coord_0"), b.value("load i32, i32* %coord_1")

        # A balanced full tile has one statically indexed fragment per lane.
        # Specialize that layout but retain the checked walk for padded fragments.
        coords = {}
        if (not native_accumulate and same_owner and blocks > 1 and not (rad or oz or wst.sparse_count)
                and bm * bn % wg == 0 and m % bm == n % bn == 0):
            count = bm * bn // wg
            dense = b.value(f"icmp eq i16 %{tag}_nel, {count}")
            b.emit(f"  br i1 {dense}, label %{tag}_indices, label %{tag}_ready")
            pred = b.block
            b.label(tag + "_indices")
            indices = [coordinates(i) for i in range(count)]
            b.jump(tag + "_ready")
            b.label(tag + "_ready")
            for i, pair in enumerate(indices):
                coords[i] = tuple(b.value(f"phi i32 [ {v}, %{tag}_indices ], [ undef, %{pred} ]") for v in pair)

        def window(offset):
            remaining = b.value(f"sub nuw i32 {k}, {offset}")
            tail = b.value(f"icmp ult i32 {remaining}, {step}")
            width = b.value(f"select i1 {tail}, i32 {remaining}, i32 {step}")
            if step != block:
                within = b.value(f"urem i32 {offset}, {block}")
                until_boundary = b.value(f"sub nuw i32 {block}, {within}")
                cut = b.value(f"icmp ult i32 {until_boundary}, {width}")
                width = b.value(f"select i1 {cut}, i32 {until_boundary}, i32 {width}")
            if k % step == 0 and block % step == 0:
                width = step
            bi = b.value(f"udiv i32 {offset}, {block}")

            def preload_side(key):
                side = key[0]
                _, scale, sty, _, _ = operands[key]
                origin, ext, tile, dim = axes[side]

                def preload(i):
                    if oz:
                        local = b.value(f"urem i32 {i}, {ext}")
                        lane_block = b.value(f"udiv i32 {i}, {ext}")
                    else:
                        local = b.value(f"udiv i32 {i}, {preload_count}")
                        lane_block = b.value(f"urem i32 {i}, {preload_count}")
                    row = b.value(f"add nuw i32 {origin}, {local}")
                    read_block = b.value(f"add nuw i32 {bi}, {lane_block}")
                    for plane in range(planes):
                        if oz:
                            off = b.value(f"add nuw i32 {read_block}, {plane * blocks}")
                            idx = b.value(f"mul nuw i32 {off}, {dim}")
                            idx = b.value(f"add nuw i32 {idx}, {row}")
                        else:
                            idx = b.value(f"mul nuw i32 {row}, {blocks}")
                            idx = b.value(f"add nuw i32 {idx}, {read_block}")
                            idx = b.value(f"add nuw i32 {idx}, {plane * blocks * dim}")
                        value = b.load(sty, 1, b.ptr(sty, 1, scale, idx))
                        if sty == "half":
                            value = b.value(f"fpext half {value} to float")
                        slab = b.value(f"mul nuw i32 {lane_block}, {tile}")
                        pos = b.value(f"add nuw i32 {slab}, {local}")
                        pos = b.value(f"add nuw i32 {pos}, {plane * tile * batch}")
                        p = b.ptr("float", 3, scale_buffers[key], pos)
                        b.emit(f"  store float {value}, float addrspace(3)* {p}")

                count = (ext * preload_count if isinstance(ext, int) and isinstance(preload_count, int)
                         else b.value(f"mul nuw i32 {ext}, {preload_count}"))
                b.loop(f"{tag}_{side}{key[1]}_sc", "%tid", count, wg, preload, unroll_full=isinstance(count, int))

            if has_scales and not direct:
                group_span = batch * block
                grouped = step < group_span
                if grouped:
                    within = b.value(f"urem i32 {offset}, {group_span}")
                    boundary = b.value(f"icmp eq i32 {within}, 0")
                    b.emit(f"  br i1 {boundary}, label %{tag}_sc_load, label %{tag}_sc_ready")
                    b.label(tag + "_sc_load")
                preload_count = batch
                if blocks % batch:
                    left = b.value(f"sub nuw i32 {blocks}, {bi}")
                    short = b.value(f"icmp ult i32 {left}, {batch}")
                    preload_count = b.value(f"select i1 {short}, i32 {left}, i32 {batch}")
                for key in operands:
                    preload_side(key)
                if not scheduled.stage.stages_unpack:
                    b.barrier()
                if grouped:
                    b.jump(tag + "_sc_ready")
                    b.label(tag + "_sc_ready")
                slab = b.value(f"urem i32 {bi}, {batch}")

            unpacked = {}
            block_offset, block_width = offset, width

            def accumulate(sub_off, first_chunk=False):
                offset, width = block_offset, block_width
                if chunked:
                    offset = b.value(f"add nuw i32 {block_offset}, {sub_off}")
                    if isinstance(block_width, int) and block_width % chunk == 0:
                        width = chunk
                    else:
                        left = b.value(f"sub nuw i32 {block_width}, {sub_off}")
                        short = b.value(f"icmp ult i32 {left}, {chunk}")
                        width = b.value(f"select i1 {short}, i32 {left}, i32 {chunk}")
                cursor = scale_base
                for key, (data, _, _, origin, extent) in operands.items():
                    st = ts.strata[key[1]]
                    bits = st.weight_bits if key[0] == OperandSide.W else st.residual_bits
                    if bits == 8 or scheduled.device_i4:
                        continue
                    buf = b.ptr("float", 3, workspace, cursor)
                    cursor += (axes[key[0]][2] * chunk + 3) // 4
                    buf = b.value(f"bitcast float addrspace(3)* {buf} to i8 addrspace(3)*")
                    unpacked[key] = buf
                    _emit_unpack(b, stream, st, bits, data, buf, k, offset, width, origin, extent,
                                 wg, f"{tag}_{key[0]}{key[1]}_expand{int(first_chunk)}")
                if unpacked:
                    b.barrier()

                for mi, (craw, cbase) in enumerate(tiles):
                    term_index, modulus_index = divmod(mi, len(moduli))
                    run = _NAX_OP_RUN[(atom.value, b_type)]
                    for key, tag_ab in zip(term_keys[term_index], ("A", "B")):
                        side = key[0]
                        data, _, _, row0, extent = operands[key]
                        if key in unpacked:
                            b.emit(_emit_tensor_init_2d(tag_ab, unpacked[key], width, extent, 1, width, tc[atom.value], space="local"))
                            run = _NAX_TG_DV_RUN[(atom.value, atom.value)] if side == OperandSide.A else _NAX_TG_RUN_I8
                            continue
                        pack = ra if side == OperandSide.A else rw
                        dim = axes[side][3]
                        row64 = b.value(f"zext i32 {row0} to i64")
                        offset64 = b.value(f"zext i32 {offset} to i64")
                        stride = k
                        if key in block_major:
                            stride = block_width
                            block_offset64 = b.value(f"zext i32 {block_offset} to i64")
                            slab_start = b.value(f"mul nuw i64 {block_offset64}, {dim}")
                            width64 = b.value(f"zext i32 {block_width} to i64")
                            row_start = b.value(f"mul nuw i64 {row64}, {width64}")
                            sub64 = b.value(f"zext i32 {sub_off} to i64")
                            row_start = b.value(f"add nuw i64 {row_start}, {sub64}")
                            off = b.value(f"add nuw i64 {slab_start}, {row_start}")
                        else:
                            r = b.value(f"add nuw i64 {row64}, {modulus_index * ((dim + pack - 1) // pack)}")
                            off = b.value(f"mul nuw i64 {r}, {k}")
                            off = b.value(f"add nuw i64 {off}, {offset64}")
                        if scheduled.device_i4 and side == OperandSide.W:
                            off = b.value(f"lshr i64 {off}, 1")
                        ptr = b.value(f"getelementptr inbounds {ty}, {ty} addrspace(1)* {data}, i64 {off}")
                        if ty != "i8":
                            ptr = b.value(f"bitcast {ty} addrspace(1)* {ptr} to i8 addrspace(1)*")
                        b.emit(_emit_tensor_init_2d(tag_ab, ptr, width, extent, 1, stride, tc[b_type if side == OperandSide.W else atom.value]))
                    b.emit(_ct_run(run, overwrite if first_chunk else desc, "%tA_raw", "%tB_raw", cbase, "%nt"))
                if chunked:
                    b.barrier()

            if chunked:
                accumulate(0, True)
                b.loop(tag + "_chunk", chunk, width, chunk, accumulate)
            else:
                accumulate(0)
            if native_accumulate:
                if unpacked and not chunked:
                    b.barrier()
                return width

            def fold(i):
                col, row = coords[i] if i in coords else coordinates(i)
                suffix = f"_{i}" if i in coords else ""
                vals = []
                for mi, (craw, _) in enumerate(tiles):
                    ptr = f"%{tag}_cp{mi}{suffix}"
                    b.emit(ct.ptr(ptr, craw, i))
                    p = b.value(f"bitcast i8* {ptr} to {result}*")
                    vals.append(b.value(f"load {result}, {result}* {p}"))
                dot = vals[0]
                if oz:
                    dot = _crt_fraction(b, vals, moduli)
                digits = _radix_digits(b, dot, rad) if rad else {}

                def sc(key, coord, tile, plane):
                    if direct:
                        return direct_scale(key, coord)
                    plane_block = b.value(f"add nuw i32 {slab}, {plane * batch}")
                    base = b.value(f"mul nuw i32 {plane_block}, {tile}")
                    idx = b.value(f"add nuw i32 {coord}, {base}")
                    return b.load("float", 3, b.ptr("float", 3, scale_buffers[key], idx))

                for u in range(ra):
                    for v in range(rw):
                        lr = b.value(f"mul nuw i32 {row}, {ra}")
                        lr = b.value(f"add nuw i32 {lr}, {u}")
                        lc = b.value(f"mul nuw i32 {col}, {rw}")
                        lc = b.value(f"add nuw i32 {lc}, {v}")
                        if m % bm or n % bn:
                            in_m = b.value(f"icmp ult i32 {lr}, {axes['a'][1]}")
                            in_n = b.value(f"icmp ult i32 {lc}, {axes['w'][1]}")
                            ok = b.value(f"and i1 {in_m}, {in_n}")
                            lbl = f"{tag}_uv{u}_{v}"
                            b.emit(f"  br i1 {ok}, label %{lbl}, label %{lbl}_end")
                            b.label(lbl)
                        val = dot
                        if len(group) > 1:
                            cached = {key: sc(key, lr if key[0] == "a" else lc, axes[key[0]][2], 0)
                                      for key in operands}
                            for j, (ak, wk) in enumerate(term_keys):
                                scaled = b.value(f"fmul float {cached[ak]}, {cached[wk]}")
                                integer_dot = b.value(f"sitofp i32 {vals[j]} to float")
                                contribution = b.value(f"fmul float {integer_dot}, {scaled}")
                                val = contribution if j == 0 else b.value(f"fadd float {val}, {contribution}")
                        elif has_scales:
                            if atom == ExecCodomain.I8 and not oz:
                                val = b.value(f"sitofp i32 {digits.get((u, v), dot)} to float")
                            for plane in range(planes):
                                sa, sw = sc(term_keys[0][0], lr, bm, plane), sc(term_keys[0][1], lc, bn, plane)
                                pair = b.value(f"fmul float {sa}, {sw}")
                                if plane and rad:
                                    within_block = b.value(f"urem i32 {offset}, {block}")
                                    first = b.value(f"icmp eq i32 {within_block}, 0")
                                    pair = b.value(f"select i1 {first}, float {pair}, float 0.0")
                                op = "fadd" if plane else "fmul"
                                val = b.value(f"{op} float {val}, {pair}")
                        if wst.sparse_count:
                            path = wst.sparse_path
                            indices = stream("w_" + path + "sp_idx", "i8", StreamBinding(OperandSide.W, path + "sp_idx"))
                            values = stream("w_" + path + "sp_val", "float", StreamBinding(OperandSide.W, path + "sp_val"))
                            wr = b.value(f"add nuw i32 {axes['w'][0]}, {lc}")
                            wb = b.value(f"mul nuw i32 {wr}, {blocks}")
                            wb = b.value(f"add nuw i32 {wb}, {bi}")
                            start = b.value(f"mul nuw i32 {wb}, {wst.sparse_count}")
                            ar = b.value(f"add nuw i32 {axes['a'][0]}, {lr}")
                            ak = b.value(f"mul nuw i32 {ar}, {k}")
                            ak = b.value(f"add nuw i32 {ak}, {offset}")
                            for slot in range(wst.sparse_count):
                                pos = b.value(f"add nuw i32 {start}, {slot}")
                                idx = b.load("i8", 1, b.ptr("i8", 1, indices, pos))
                                weight = b.load("float", 1, b.ptr("float", 1, values, pos))
                                idx = b.value(f"zext i8 {idx} to i32")
                                col_a = b.value(f"add nuw i32 {ak}, {idx}")
                                q = b.load("i8", 1, b.ptr("i8", 1, operands[term_keys[0][0]][0], col_a))
                                q = b.value(f"sitofp i8 {q} to float")
                                act = b.value(f"fmul float {q}, {sa}")
                                correction = b.value(f"fmul float {act}, {weight}")
                                val = b.value(f"fadd float {val}, {correction}")
                        if gain is not None:
                            val = b.value(f"fmul float {val}, {gain}")
                        if same_owner:
                            ptr = acc_ptr(tag + "_gain" + suffix, i)
                            prev = b.value(f"load float, float* {ptr}, align 4")
                            total = b.value(f"fadd float {prev}, {val}")
                            b.emit(f"  store float {total}, float* {ptr}, align 4")
                        else:
                            pos = b.value(f"mul nuw i32 {lr}, {bn}")
                            pos = b.value(f"add nuw i32 {pos}, {lc}")
                            p = b.ptr("float", 3, exchange, pos)
                            b.emit(f"  store float {val}, float addrspace(3)* {p}")
                        if m % bm or n % bn:
                            b.jump(lbl + "_end")
                            b.label(lbl + "_end")

            def valid_fold(i):
                valid = f"%{tag}_ok"
                b.emit(ct.valid(valid, raw, i, "%nt"))
                b.emit(f"  br i1 {valid}, label %{tag}_valid, label %{tag}_skip")
                b.label(tag + "_valid")
                fold(i)
                b.jump(tag + "_skip")
                b.label(tag + "_skip")

            if coords:
                b.emit(f"  br i1 {dense}, label %{tag}_dense, label %{tag}_ragged")
                b.label(tag + "_dense")
                for i in coords:
                    fold(i)
                b.jump(tag + "_folded")
                b.label(tag + "_ragged")
            b.loop(tag + "_el", 0, f"%{tag}_nel32", 1, lambda i: valid_fold(b.value(f"trunc i32 {i} to i16")))
            if coords:
                b.jump(tag + "_folded")
                b.label(tag + "_folded")
            if not same_owner:
                b.barrier()

                def gather(lr, lc, ptr):
                    pos = b.value(f"mul nuw i32 {lr}, {bn}")
                    pos = b.value(f"add nuw i32 {pos}, {lc}")
                    val = b.load("float", 3, b.ptr("float", 3, exchange, pos))
                    prev = b.value(f"load float, float* {ptr}, align 4")
                    total = b.value(f"fadd float {prev}, {val}")
                    b.emit(f"  store float {total}, float* {ptr}, align 4")

                visit_acc(tag + "_gather", gather)
            if not same_owner:
                b.barrier()
            elif unpacked and not chunked:
                b.barrier()
            elif has_scales and not direct:
                final_product = pi + len(group) == len(ts.products)
                if final_product and group_span >= k:
                    return width
                if grouped or final_product:
                    end = b.value(f"add nuw i32 {offset}, {width}")
                    within = b.value(f"urem i32 {end}, {group_span}")
                    boundary = b.value(f"icmp eq i32 {within}, 0")
                    if final_product:
                        more = b.value(f"icmp ult i32 {end}, {k}")
                        sync = b.value(f"and i1 {boundary}, {more}")
                    else:
                        last = b.value(f"icmp eq i32 {end}, {k}")
                        sync = b.value(f"or i1 {boundary}, {last}")
                    b.emit(f"  br i1 {sync}, label %{tag}_sc_release, label %{tag}_sc_done")
                    b.label(tag + "_sc_release")
                b.barrier()
                if grouped or final_product:
                    b.jump(tag + "_sc_done")
                    b.label(tag + "_sc_done")
            return width

        if not native_accumulate:
            b.emit(f"  %{tag}_nel32 = zext i16 %{tag}_nel to i32")
        if direct:
            window("0")
            def scaled(lr, lc, dot):
                sa = direct_scale(term_keys[0][0], lr)
                sw = direct_scale(term_keys[0][1], lc)
                factor = b.value(f"fmul float {sa}, {sw}")
                return b.value(f"fmul float {dot}, {factor}")
            if uniform:
                publish_scale = scaled
            elif native_accumulate:
                def rescale(lr, lc, el):
                    dot = b.value(f"load float, float* {el}, align 4")
                    value = scaled(lr, lc, dot)
                    b.emit(f"  store float {value}, float* {el}, align 4")
                visit_acc(tag + "_scale", rescale)
        else:
            b.loop(tag + "_k", 0, k, None, window)

    if residual_product_basis(ts):
        emit_product(0, ts.products[0], ts.products)
    else:
        for pi, product in enumerate(ts.products):
            emit_product(pi, product, (product,))

    out_ty, out_bits = ("float", "i32") if output_float else ("bfloat", "i16")

    support = ts.output_row_support
    logical_n = support.n if support else n
    sr, sc, offset = _extract_air_layout_2d(layout_o, def_sr=logical_n)
    if support:
        live = set(support.active_n_rows)
        order = (*support.active_n_rows, *(i for i in range(logical_n) if i not in live))
        array = f"[{logical_n} x i32]"
        data = ", ".join(f"i32 {i}" for i in order)
        defs.append(f"@{name}_rows = internal addrspace(2) constant {array} [{data}], align 4")

        def logical_column(index):
            p = b.value(f"getelementptr inbounds {array}, {array} addrspace(2)* @{name}_rows, i32 0, i32 {index}")
            return b.load("i32", 2, p)

        def clear(i):
            row = b.value(f"udiv i32 {i}, {logical_n-n}")
            r = b.value(f"add i32 {row}, {axes['a'][0]}")
            col = b.value(f"urem i32 {i}, {logical_n-n}")
            c = logical_column(b.value(f"add i32 {col}, {n}"))
            ro = b.value(f"mul i32 {r}, {sr}")
            co = b.value(f"mul i32 {c}, {sc}")
            idx = b.value(f"add i32 {ro}, {co}")
            ptr = b.ptr(out_bits, 1, zero_base, b.value(f"add i32 {idx}, {offset}"))
            b.emit(f"  store {out_bits} 0, {out_bits} addrspace(1)* {ptr}")

        zero_base = b.value(f"bitcast {out_ty} addrspace(1)* %Y to {out_bits} addrspace(1)*")
        base = b.value(f"mul i32 {gy}, {wg}")
        start = b.value(f"add i32 {base}, %tid")
        limit = b.value(f"mul i32 {axes['a'][1]}, {logical_n-n}")
        b.loop("clear_dead", start, limit, wg * gn, clear)

    def publish(lr, lc, acc_el):
        r = b.value(f"add nuw i32 {lr}, {axes['a'][0]}")
        c = b.value(f"add nuw i32 {lc}, {axes['w'][0]}")
        if native_int:
            dot = b.value(f"load i32, i32* {acc_el}, align 4")
            val = b.value(f"sitofp i32 {dot} to float")
        else:
            val = b.value(f"load float, float* {acc_el}, align 4")
        if publish_scale is not None:
            val = publish_scale(lr, lc, val)
        if support:
            c = logical_column(c)
        r64 = b.value(f"zext i32 {r} to i64")
        c64 = b.value(f"zext i32 {c} to i64")
        row_off = b.value(f"mul i64 {r64}, {sr}")
        col_off = b.value(f"mul i64 {c64}, {sc}")
        idx = b.value(f"add i64 {row_off}, {col_off}")
        idx = b.value(f"add i64 {idx}, {offset}")
        ptr = b.value(f"getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %Y, i64 {idx}")
        if accum_out:
            old = b.load(out_ty, 1, ptr)
            if not output_float:
                old = b.value(f"fpext bfloat {old} to float")
            val = b.value(f"fadd float {val}, {old}")
        if scale_const is not None:
            val = b.value(f"fmul float {val}, {_f32_llvm_hex(scale_const)}")
        b.emit(_emit_nax_epilogue_f32(val, False, epilogue, "final", "%final_value"))
        y = "%final_value" if output_float else b.value("fptrunc float %final_value to bfloat")
        if coherent_out:
            bits = b.value(f"bitcast {out_ty} {y} to {out_bits}")
            dest = b.value(f"bitcast {out_ty} addrspace(1)* {ptr} to {out_bits} addrspace(1)*")
            op = "system_coherent.volatile" if coherent_out_volatile else "system_coherent"
            attr = 9 if coherent_out_volatile else 14
            b.emit(f"  call void @air.store.{op}.{out_bits}.p1{out_bits}({out_bits} {bits}, {out_bits} addrspace(1)* {dest}) #{attr}")
        else:
            b.emit(f"  store {out_ty} {y}, {out_ty} addrspace(1)* {ptr}")

    visit_acc("publish", publish)
    b.emit("  ret void")
    # AIR has 31 device bindings. Canonical weight streams are views
    # into one allocation. Block-major layouts can have separate storage.
    from .nax_activation import activation_layout
    packed = ()
    _, activation_views = activation_layout(ts, m)
    views = list(activation_views)
    if len(args) + 1 > 31:
        packed = tuple(key for key in args if bindings[key].side == OperandSide.W and bindings[key].block_shape is None)
        for i, key in enumerate(packed):
            ty = args.pop(key)
            views.extend((
                f"  %slot{i} = getelementptr inbounds i64, i64 addrspace(1)* %packed_offsets, i64 {i}",
                f"  %off{i} = load i64, i64 addrspace(1)* %slot{i}, align 8",
                f"  %view{i} = getelementptr inbounds i8, i8 addrspace(1)* %packed_weight, i64 %off{i}",
                f"  %{key} = bitcast i8 addrspace(1)* %view{i} to {ty} addrspace(1)*",
            ))
        args.update(packed_weight="i8", packed_offsets="i64")
    if activation_views:
        args = {key: ty for key, ty in args.items() if key not in bindings or bindings[key].side != OperandSide.A}
        args["a_packed"] = "i8"
    args = tuple(("buf_r", ty, key) for key, ty in args.items()) + (
        ("buf_rw" if accum_out else "buf_w", out_ty, "Y"),
        ("tid", "", "tid"),
        ("group_u2", "", "group"),
    )
    ir = "\n".join(
        [
            *defs,
            f"define void @{name}({_format_air_sig(args)}) local_unnamed_addr #0 {{",
            "entry:",
            *allocas,
            *views,
            *b.lines,
            "}",
            "",
        ]
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=args, workgroup_barrier=b.workgroup_barrier, embedded_traversal=embedded, packed_weight_streams=tuple(bindings[key].stream for key in packed), stream_bindings=tuple(bindings.get(key) for _, _, key in args)), ir)
