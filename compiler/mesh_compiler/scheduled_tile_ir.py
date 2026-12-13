"""Scheduled contraction geometry and work, independent of instruction syntax."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from typing import TYPE_CHECKING, NamedTuple

from .codec_types import ExecCodomain, StratumKind
from .codec_algebra import INT8_SCALE_LAYOUTS, MixedRadixPack, RadixSpec, StreamLutCode
from .hardware_model import HwOperand

if TYPE_CHECKING:
    from .codec_algebra import OzakiLayout
    from .codec_micro_ir import CodecTransducerSpec, TransducerStratum
    from .hardware_model import NodeArch


def persistent_state_words(cu, cap, ring_in, ring_out):
    # CTRL, PTR_TAB, active ring pointers, sequence and barrier sense.
    pointers = 2 + bool(ring_in) + bool(ring_out)
    return ceil((pointers * cap.pointer_bytes + 2 * 4) / cu.reg_word_bytes)


def persistent_sram(frame, grid, nsg, worksteal, probe):
    # Aliased helper frame plus the i32 abort, command, tile and domain arrays.
    return frame + 4 * (1 + 2 * (grid == 1) + (nsg > 1) * (int(worksteal) + 3 * probe))


@dataclass(frozen=True)
class StreamingSoftmaxWorkspace:
    """Scores reused as two BF16 probability planes, row state and one K/V tile."""
    bq: int
    bkv: int
    cache_width: int
    dk_chunk: int = 0
    rescale_slots: int = 4

    @classmethod
    def schedule(cls, bq: int, bkv: int, bv: int, dk: int, staged: bool,
                 extents: tuple[int, ...], budget: int | None, groups: int) -> StreamingSoftmaxWorkspace:
        # One rescale flag per SIMD group. Metal rounds the allocation to 16 bytes.
        base = cls(bq, bkv, 0, rescale_slots=4 * ceil(groups / 4))
        if not staged:
            return base
        limit = max(extents) if budget is None else (budget - base.sram_bytes) // (2 * bkv)
        fitting = (e for e in extents if e <= limit)
        chunk = min(fitting, key=lambda e: (ceil(dk / e), e), default=min(extents))
        return cls(bq, bkv, max(chunk, bv), chunk, base.rescale_slots)

    @property
    def cache_elements(self) -> int:
        return self.bkv * self.cache_width

    @property
    def row_words(self) -> int:
        return self.rescale_slots + 3 * self.bq

    @property
    def sram_bytes(self) -> int:
        return 4 * (self.bq * self.bkv + self.row_words) + 2 * self.cache_elements


def sm120_warp_grid(bm: int, bn: int, n_warps: int, mma_m: int, mma_n: int) -> tuple[int, int] | None:
    """Minimize replicated A and B fragment rows over integral MMA grids."""
    grids = ((wm, n_warps // wm) for wm in range(1, n_warps + 1) if n_warps % wm == 0)
    return min(((wm, wn) for wm, wn in grids if bm % (wm * mma_m) == bn % (wn * mma_n) == 0),
               key=lambda g: (bm * g[1] + bn * g[0], -g[0]), default=None)


@dataclass(frozen=True)
class KChunkStage:
    chunk_k: int
    unpack_a_bytes: int
    unpack_w_bytes: int
    scale_batch: int
    exchange_bytes: int
    sram_bytes: int

    @property
    def stages_unpack(self) -> bool:
        return bool(self.unpack_a_bytes or self.unpack_w_bytes)

    @property
    def minimum_bytes(self) -> int:
        fixed = self.unpack_a_bytes + self.unpack_w_bytes + self.exchange_bytes
        return fixed + (self.sram_bytes - fixed) // self.scale_batch


@dataclass(frozen=True)
class ProductSchedule:
    product_index: int
    a_stratum: int
    w_stratum: int
    k_len: int
    scale_block_k: int
    k_chunk: int
    mma_m: int
    mma_n: int
    mma_k: int
    k_window: int | None
    window_subdivisions: int
    n_scale_blocks: int
    chunks_per_block: int
    native_mma_instructions_per_tile: int
    unpack_bits_a: int
    unpack_bits_w: int
    has_lut: bool
    sparse_count: int
    barriers_per_block: int
    fold_elements_per_tile: int
    exchange_tile: bool
    stage: KChunkStage
    tiles: int
    barriers: int
    unpack: int
    activation_bytes: int
    weight_bytes: int
    operand: HwOperand
    scale_planes: int
    direct_scale: bool
    fold_sram_bytes_per_tile: int
    device_i4: bool
    aliases_owner: bool
    partial_tiles: int
    pack: int

    def physical_mma_macs(self) -> int:
        return self.tiles * self.native_mma_instructions_per_tile * self.mma_m * self.mma_n * self.mma_k


@dataclass(frozen=True)
class ScheduledTileProgram:
    m: int
    n: int
    bm: int
    bn: int
    grid_m: int
    grid_n: int
    split_k: int
    sram_budget_bytes: int
    sram_bytes: int
    products: tuple[ProductSchedule, ...]
    n_active_rows: int

    def accumulator_words(self, threads: int) -> int:
        area = self.bm * self.bn
        return ceil(area / threads) + max((
            p.partial_tiles * ceil(area / (threads * p.pack)) for p in self.products
        ), default=0)

    def physical_mma_macs(self) -> int:
        return sum(p.physical_mma_macs() for p in self.products)

    def physical_mma_ops(self) -> int:
        return 2 * self.physical_mma_macs()

    def barrier_count(self) -> int:
        """Workgroup barriers on one tile's K path, including partial batches."""
        return sum(p.barriers for p in self.products)

    def fold_ops(self) -> int:
        """Cooperative tensor element visits across the grid, excluding publication."""
        return sum(p.tiles * p.fold_elements_per_tile for p in self.products)

    def fold_sram_bytes(self) -> int:
        return sum(p.tiles * p.fold_sram_bytes_per_tile for p in self.products)

    def unpack_sram_bytes(self) -> int:
        return sum(2 * p.k_len * (self.m * self.grid_n * bool(p.stage.unpack_a_bytes)
                                  + self.n_active_rows * self.grid_m * bool(p.stage.unpack_w_bytes))
                   for p in self.products)

    def unpack_ops(self) -> int:
        return sum(p.unpack for p in self.products)

    def dram_bytes(self) -> int:
        """Distinct encoded operand bytes, before cache misses and output stores."""
        return sum(p.activation_bytes + p.weight_bytes for p in self.products)


def scale_planes(st: TransducerStratum, cross: bool) -> int:
    if st.stratum_kind in (StratumKind.BF16, StratumKind.FP16) and not st.scale_fmt:
        return 0
    if st.ozaki_spec and st.ozaki_spec.unsigned_intra_block:
        return 3
    if not cross and st.radix_spec and st.radix_spec.unsigned_intra_block:
        return 2
    return 1


def weight_scale_bytes(st: TransducerStratum, coarse: bool) -> int:
    return 2 if not coarse and st.scale_fmt and INT8_SCALE_LAYOUTS[st.scale_fmt][1] is ExecCodomain.F16 else 4


def stratum_radix_window(rad: RadixSpec) -> int:
    return rad.proven_k_window()


def stratum_accumulator_layout(ts: CodecTransducerSpec) -> tuple[ExecCodomain, tuple[bool, ...]]:
    owners = []
    folds = dict.fromkeys((ExecCodomain.BF16, ExecCodomain.F16, ExecCodomain.I8), 0)
    for product in ts.products:
        ast, wst = ts.strata[product.a_stratum], ts.strata[product.w_stratum]
        rad = product.radix_spec
        owner = {StratumKind.BF16: ExecCodomain.BF16, StratumKind.FP16: ExecCodomain.F16}.get(ast.stratum_kind, ExecCodomain.I8)
        if rad and (rad.row_pack, rad.col_pack) != (1, 1):
            owner = None
        owners.append(owner)
        if owner is not None:
            block = ast.scale_block_k or wst.scale_block_k or ast.k_len
            window = min(block, stratum_radix_window(rad)) if rad else block
            blocks, tail = divmod(ast.k_len, block)
            folds[owner] += blocks * ((block + window - 1) // window) + (tail + window - 1) // window
    # Minimize full-tile redistributions across all contraction windows.
    accumulator = max(folds, key=folds.get)
    return accumulator, tuple(owner != accumulator for owner in owners)


def residual_product_basis(ts: CodecTransducerSpec) -> bool:
    if len(ts.products) != 3:
        return False
    p, q, r = ts.products
    base, residual = p.a_stratum, q.w_stratum
    if (p.w_stratum, q.a_stratum, r.a_stratum, r.w_stratum) != (base, base, residual, base):
        return False
    a, b = ts.strata[base], ts.strata[residual]
    return (b.residual_of == base and a.stratum_kind == b.stratum_kind == StratumKind.DIRECT_I8
            and (a.k_start, a.k_len, a.scale_block_k) == (b.k_start, b.k_len, b.scale_block_k)
            and not (a.gain_stream or b.gain_stream or a.ozaki_spec or b.ozaki_spec)
            and all(not (p.radix_spec or p.a_coarse or p.w_coarse) for p in ts.products))


@lru_cache(maxsize=4096)
def _stage(block, atom, budget, exchange, scales, blocks, rows_a, rows_w):
    def allocation(rows, width):
        return 4 * ceil(rows * width / 4)

    def stage(chunk):
        ua, uw = allocation(rows_a, chunk), allocation(rows_w, chunk)
        fixed = exchange + ua + uw
        batch = min(blocks, max(1, (budget - fixed) // scales)) if scales else 1
        return KChunkStage(chunk, ua, uw, batch, exchange, fixed + batch * scales)

    if not (rows_a or rows_w):
        return stage(block)
    widths = {block, min(atom, block)}
    widths.update(k for k in range(atom, block, atom) if block % k == 0)

    def cost(s):
        chunks = blocks * ceil(block / s.chunk_k)
        batches = ceil(blocks / s.scale_batch) if scales else 0
        releases = batches if not exchange and s.chunk_k < block else 0
        return max(0, s.sram_bytes - budget), 2 * chunks + releases, s.sram_bytes

    return min(map(stage, widths), key=cost)


def staging_budgets(ts, cu, nsg):
    """Within one residency interval the largest budget admits every smaller stage."""
    if any(st.weight_bits < 8 or st.residual_bits < 8 for st in ts.strata):
        limit = min(cu.max_resident_tgs_per_cu, cu.max_warps_per_cu // nsg)
        return tuple(cu.usable_sram_bytes // t for t in range(1, limit + 1))
    return (None,)


@lru_cache(maxsize=4096)
def segment_counts(length, block, window, chunk, atom):
    """Count windows, chunks and instructions along K without expanding the loop."""
    def count(width, unit, inner):
        full, tail = divmod(width, unit)
        return full * inner(unit) + (inner(tail) if tail else 0)

    def chunks(width):
        return ceil(width / chunk)

    def issues(width):
        return count(width, chunk, lambda w: ceil(w / atom))

    return tuple(count(length, block, lambda b: count(b, window, fn))
                 for fn in (lambda w: 1, chunks, issues))


def unpack_operations(bits, rows, k, residual, lut):
    if bits >= 8:
        return 0
    lanes = 8 // bits
    # Split the word index, address source and destination, extract three
    # high bytes, then decode each field and insert it into its output word.
    decode = lanes * (3 + int(lut) + 2 * (bits == 2 and residual)) - 1
    words, tail = divmod(ceil(k / lanes), 4)
    return rows * (words * (2 + 5 + 1 + lanes - 1 + 3 + 4 * decode) + tail * (6 + decode))


def sm120_stage_bytes(bm: int, bn: int, bk: int, operand: ExecCodomain,
                      raw_bytes_per_block: int = 0) -> tuple[int, int, int]:
    """Return bytes for a pipelined stage, shared decode tile and scale words."""
    width = {ExecCodomain.FP4: 4, ExecCodomain.FP8: 8, ExecCodomain.I8: 8}.get(operand, 16)
    row = bk * width // 8
    payload = raw_bytes_per_block * (bk // 64)
    words = (bm + bn) * (bk // (64 if width == 4 else 32)) if operand in (ExecCodomain.FP4, ExecCodomain.FP8) else 0
    scales = ((words + 3) // 4) * 16
    return bm * row + bn * (payload or row) + scales, bn * row if payload else 0, scales


def sm120_sparse_tail_v4(bm: int, bn: int, count: int) -> tuple[int, int, int]:
    entries = bn * count
    return bm * 8, (entries + 15) // 16, (4 * entries + 15) // 16


def sm120_product_passes(spec: CodecTransducerSpec | None, activation_f32: bool) -> int:
    if spec and spec.ozaki_spec:
        return spec.ozaki_spec.total_slices
    if spec and (len(spec.strata) != 1 or spec.strata[0].radix_spec):
        return 1
    return (1 + activation_f32) * (1 + bool(spec and spec.is_direct_f32))


def sm120_ozaki_blocks(layout: OzakiLayout, bk: int) -> tuple[int, int]:
    return layout.width // layout.block, ceil(layout.block / bk)


def sm120_fragment_windows(atom_k: int, window: int) -> tuple[tuple[int, int], ...]:
    return tuple((start, min(atom_k, start + window)) for start in range(0, atom_k, window))


def sm120_radix(spec: CodecTransducerSpec) -> RadixSpec | None:
    return next((st.radix_spec for st in spec.strata if st.radix_spec), None)


class SM120Pipeline(NamedTuple):
    depth: int
    stage_bytes: int
    stages: int
    operand: ExecCodomain

    @property
    def nbytes(self) -> int:
        return self.stage_bytes * self.stages


@dataclass(frozen=True)
class SM120Staging:
    strata: tuple[SM120Pipeline, ...]
    pipeline_bytes: int
    scratch_bytes: int
    tail_bytes: int

    def sram_bytes(self, lut_bytes: int = 0) -> int:
        return max(self.pipeline_bytes + self.scratch_bytes + lut_bytes, self.tail_bytes)


def sm120_staging(spec: CodecTransducerSpec | None, bm: int, bn: int, bk: int,
                  stages: int, ec: ExecCodomain | None) -> SM120Staging:
    from .codec_micro_ir import sm120_raw_payload, sm120_stratum_mma

    if spec is None:
        ec = ec or ExecCodomain.BF16
        stage, _, _ = sm120_stage_bytes(bm, bn, bk, ec)
        pipe = SM120Pipeline(bk, stage, stages, ec)
        return SM120Staging((pipe,), pipe.nbytes, 0, 0)
    strata = []
    multi = len(spec.strata) > 1
    radix = sm120_radix(spec)
    scratch = tail = 0
    for st in spec.strata:
        if st.stratum_kind == StratumKind.ZERO:
            strata.append(SM120Pipeline(0, 0, 0, ExecCodomain.ZERO))
            continue
        depth, count, payload = bk, stages, None
        if spec.ozaki_spec or st.radix_spec:
            operand = ExecCodomain.I8
        elif radix:
            operand = sm120_stratum_mma(st)
            depth, count = (64, 2) if operand == ExecCodomain.FP4 else (32, 1)
        else:
            nv = (sm120_stratum_mma(st) == ExecCodomain.FP4) if multi else (st.is_pure_nvfp4 or st.sparse_nvfp4 is not None)
            mx = not multi and (st.is_pure_fp8 or ec == ExecCodomain.FP8)
            operand = ExecCodomain.FP4 if nv else (ExecCodomain.FP8 if mx else ExecCodomain.BF16)
            if multi:
                depth = bk if nv and bk in (64, 128) else 64
            direct = nv or (st.is_pure_bf16 if multi else (st.is_pure_fp8 or spec.is_direct_bf16 or spec.is_direct_f32))
            packed = isinstance(st.codec, MixedRadixPack) and st.codec.col_pack > 1 and not multi
            payload = None if direct or packed else sm120_raw_payload(st.micro)
            if nv and st.sparse_nvfp4 is not None:
                tail = sum(sm120_sparse_tail_v4(bm, bn, st.sparse_nvfp4[0])) * 16
        stage, decoded, _ = sm120_stage_bytes(bm, bn, depth, operand, payload.block_bytes if payload else 0)
        strata.append(SM120Pipeline(depth, stage, count, operand))
        scratch = max(scratch, decoded)
    return SM120Staging(tuple(strata), max((p.nbytes for p in strata), default=0), scratch, tail)


def schedule_stratum_contraction(
    ts: CodecTransducerSpec, *, m: int, n: int, bm: int, bn: int, sram_bytes: int,
    mma_k: int, is_sm120: bool = False, split_k: int = 1, mma_m: int = 1, mma_n: int = 1,
    node: NodeArch | None = None, bk: int | None = None, codomain: ExecCodomain | None = None,
    stages: int = 1, lut_bytes: int = 0, activation_f32: bool = False,
) -> ScheduledTileProgram:
    """Project staging capacity onto K, then batch scales in the remaining space.

    The scalar unit lattice is sufficient for storage-only callers. With a node
    each product uses its own native instruction shape, including mixed strata.
    """
    from .codec_micro_ir import TransducerProduct

    active = ts.output_row_support.n_active if ts.output_row_support else n
    packed = sm120_radix(ts) if is_sm120 else None
    staging = sm120_staging(ts, bm, bn, bk or mma_k, stages, codomain) if is_sm120 else None
    grid_rows, grid_cols = (packed.row_pack, packed.col_pack) if packed else (1, 1)
    gm, gn = ceil(m / (bm * grid_rows)), ceil(active / (bn * grid_cols))
    exchanges = () if staging else stratum_accumulator_layout(ts)[1]
    fused = not is_sm120 and residual_product_basis(ts)
    products = []
    seen_a, seen_w = set(), set()
    terms = ts.products
    if staging:
        # CUDA decodes each live weight stratum against its activation interval.
        terms = tuple(TransducerProduct(i, i, st.radix_spec) for i, st in enumerate(ts.strata)
                      if st.stratum_kind != StratumKind.ZERO)
    for i, term in enumerate(terms):
        a, w = ts.strata[term.a_stratum], ts.strata[term.w_stratum]
        rad, oz = term.radix_spec, ts.ozaki_spec if staging else a.ozaki_spec
        rp, cp = (rad.row_pack, rad.col_pack) if rad else (1, 1)
        operand = {StratumKind.FP16: HwOperand.F16, StratumKind.BF16: HwOperand.BF16}.get(a.stratum_kind, HwOperand.I8)
        if staging:
            pipe = staging.strata[term.w_stratum]
            operand = HwOperand(pipe.operand.value)
        mm = node.primary_cu.mma_for(operand) if node else None
        am, an, ak = (mm.tile_m, mm.tile_n, mm.tile_k) if mm else (mma_m, mma_n, mma_k)
        k = a.k_len
        block = pipe.depth if staging else a.scale_block_k or w.scale_block_k or k
        blocks = ceil(k / block)
        if staging and oz:
            groups, tiles_per_group = sm120_ozaki_blocks(oz.layout(k), block)
            blocks = groups * tiles_per_group
        window = stratum_radix_window(rad) if rad else None
        step = min(block, window or block)
        exchange = not is_sm120 and exchanges[i]
        direct = not fused and a.single_scale(k) and w.single_scale(k)
        planes = scale_planes(a, term.a_stratum != term.w_stratum)
        scales = 0 if direct or is_sm120 else 4 * planes * (bm + bn) * (2 if fused else 1)
        ab, wb = a.residual_bits, w.weight_bits
        device_i4 = (ts.device_i4 and not is_sm120 and len(ts.products) == 1
                     and w.stratum_kind == StratumKind.DIRECT_I8 and wb == 4 and ab == 8
                     and not isinstance(w.codec, StreamLutCode) and w.residual_of is None
                     and not w.sparse_count and not rad and not oz and k % ak == block % ak == 0
                     and k % 2 == block % 2 == 0)
        ua, uw = ab < 8, wb < 8 and not device_i4
        if fused:
            ua = uw = ts.strata[ts.products[1].w_stratum].residual_bits < 8
        if staging:
            stage = KChunkStage(block, 0, 0, 1, 0, pipe.nbytes)
        else:
            stage = _stage(block, ak, sram_bytes, 4 * bm * bn * exchange, scales, blocks,
                           bm if ua and not is_sm120 else 0, bn if uw and not is_sm120 else 0)
        chunk = stage.chunk_k
        windows, chunks, issues = segment_counts(k, block, step, chunk, ak)
        subdivisions = 1
        tiles = gm * gn
        passes = len(oz.moduli) if oz else 1
        if is_sm120:
            subdivisions = len(sm120_fragment_windows(ak, window)) if window else 1
            issues = blocks * ceil(block / ak) * subdivisions
            if packed and not rad:
                issues *= grid_rows * grid_cols
            atoms = ceil(bm / am) * ceil(bn / an)
            passes = sm120_product_passes(ts, activation_f32)
        else:
            atoms = ceil(bm / (rp * am)) * ceil(bn / (cp * an))
        batches = ceil(blocks / stage.scale_batch) if scales else 0
        unpack = ua or uw
        # Unpack and scales occupy disjoint ranges. Their first publication
        # shares one barrier, before the first consumer of either range.
        barriers = 2 * windows * exchange + 2 * chunks * unpack
        if not stage.stages_unpack:
            barriers += batches
        if batches and not exchange and (not unpack or chunk < block):
            barriers += batches - int(fused or i == len(ts.products) - 1)
        publish_scale = direct and (len(ts.products) == 1 or (i == 0 and operand == HwOperand.F16))
        folds = windows if exchange or w.gain_stream or (planes and not publish_scale) else 0
        if (fused and i) or is_sm120:
            barriers = folds = 0
        if is_sm120 and rad:
            # Each split waits at every K stage and again after draining
            # the pipeline. Splits partition whole carry groups.
            barriers = blocks + split_k
            fragments = ceil(block / ak)
            if window < ak:
                folds = issues
            elif window < block:
                folds = blocks * ceil(fragments / (window // ak))
            else:
                folds = ceil(blocks / (window // block))
            folds *= rp * cp
        elif packed:
            barriers = 2 * blocks * grid_rows * grid_cols
        lut = isinstance(w.codec, StreamLutCode)
        ops = unpack_operations(ab, m * gn, k, True, False)
        if not device_i4:
            ops += unpack_operations(wb, active * gm, k, w.residual_of is not None, lut)
        elem = 2 if operand in (HwOperand.BF16, HwOperand.F16) else 1
        sa = 2 if a.activation_scale_type(ts) == ExecCodomain.F16 else 4
        sw = weight_scale_bytes(w, term.w_coarse)
        ax, wx = (term.a_stratum, term.a_coarse), (term.w_stratum, term.w_coarse)
        scale_count = planes * (1 if is_sm120 and rad else blocks)
        data_a = ceil(m / rp) * ceil(k * ab / 8) * passes * elem + m * scale_count * sa
        data_w = ceil(active / cp) * ceil(k * wb / 8) * passes * elem + active * scale_count * sw
        data_w += (w.codec.lut_entries if lut else 0) + active * blocks * w.sparse_count * 5
        # Each non-direct fold reads both scale planes. A fused residual
        # reuses the base pair and reads one extra pair. Exchange writes
        # and reads one FP32 value for each redistributed element.
        scale_pairs = 0 if direct else planes * (2 if fused else 1)
        fold_bytes = 0 if is_sm120 else folds * bm * bn * 2 * 4 * (scale_pairs + exchange)
        scaled = operand == HwOperand.I8 or a.scale_fmt is not None
        alias = not exchange and not w.gain_stream and (not scaled or publish_scale)
        partials = len(ts.products) if fused else (0 if alias else passes)
        products.append(ProductSchedule(
            i, term.a_stratum, term.w_stratum, k, block, chunk, am, an, ak, window, subdivisions,
            blocks, ceil(block / chunk), atoms * issues * passes, ab, wb, lut, w.sparse_count,
            ceil(barriers / blocks), folds * bm * bn, exchange, stage, tiles, barriers, ops,
            0 if ax in seen_a else data_a, 0 if wx in seen_w else data_w, operand, planes, direct, fold_bytes,
            device_i4, alias, partials, rp * cp))
        seen_a.add(ax)
        seen_w.add(wx)
    return ScheduledTileProgram(m, n, bm, bn, gm, gn, split_k, sram_bytes,
                                staging.sram_bytes(lut_bytes) if staging else max((p.stage.sram_bytes for p in products), default=0),
                                tuple(products), active)


def schedule_plan(codec, node, prog, plan, *, is_sm120=False):
    from .codec_micro_ir import lower_codec_to_transducer
    from .contract_ir import TensorAtom
    ts = lower_codec_to_transducer(codec, prog.k, node)
    return schedule_stratum_contraction(
        ts, m=prog.m, n=prog.n, bm=plan.bm, bn=plan.bn, mma_k=plan.bk,
        sram_bytes=plan.sram_bytes, node=node, bk=plan.bk, codomain=plan.exec_codomain,
        split_k=plan.split_factor, stages=plan.stages, is_sm120=is_sm120,
        activation_f32=is_sm120 and prog.inputs[0].primary_atom == TensorAtom.FP32,
        lut_bytes=plan.lut_sram_bytes if is_sm120 else 0)


def physical_mma_macs(codec, node, prog, plan, *, is_sm120=False):
    return prog.batch * schedule_plan(codec, node, prog, plan, is_sm120=is_sm120).physical_mma_macs()


def sm120_physical_mma_macs(codec, node, prog, plan):
    return physical_mma_macs(codec, node, prog, plan, is_sm120=True)
