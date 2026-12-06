#!/usr/bin/env python3
"""Custom .strata v1.2 (Page16K) Repacker & Mixed-Precision Re-Quantizer for Qwen4-35B-A3B.

Builds a custom, workload-tailored .strata v1.2 artifact (e.g. Chief-FastZH.strata) directly from an
existing high-precision .strata v1.2 file (Balanced / Ultra) + an optional STRP usage profile:
  - Copies Section 1 (dense trunk: Attention / GDN / Shared Expert / LM Head / Embed), Section 2,
    and Section 5 losslessly so long-context & reasoning fidelity stay intact.
  - Decodes each routed expert's W_gu [2I, D] and W_dn [D, I] from its existing S_K superblocks
    (q4_codec.hpp exact layout: fp16 S_xd[I], W_gu, W_dn) and re-quantizes into our custom
    layer- & rank-aware S_K recipe (S4_K / S3_K / S2_K), preserving exact 16 KiB slab alignment,
    Section 3 directory, and SHA-256 checksums.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time

import ctypes
import numpy as np

try:
    import zstandard as _zstd_mod
except ImportError:
    _zstd_mod = None


def zstd_decompress(data: bytes) -> bytes:
    if _zstd_mod is not None:
        return _zstd_mod.ZstdDecompressor().decompress(data)
    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    sz = lib.ZSTD_getFrameContentSize(data, len(data))
    if sz >= (1 << 60):
        sz = max(4 * 1024 * 1024, len(data) * 16)
    buf = ctypes.create_string_buffer(sz)
    n = lib.ZSTD_decompress(buf, sz, data, len(data))
    if lib.ZSTD_isError(n):
        raise RuntimeError(f"ZSTD_decompress failed: code={n}")
    return buf.raw[:n]


def zstd_compress(data: bytes, level: int = 6) -> bytes:
    if _zstd_mod is not None:
        return _zstd_mod.ZstdCompressor(level=level).compress(data)
    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    bound = lib.ZSTD_compressBound(len(data))
    buf = ctypes.create_string_buffer(bound)
    n = lib.ZSTD_compress(buf, bound, data, len(data), level)
    if lib.ZSTD_isError(n):
        raise RuntimeError(f"ZSTD_compress failed: code={n}")
    return buf.raw[:n]

MAGIC = b"STRATA\x00\x01"
PAGE_16K = 16384
TABLE_OFF_16K = 0x20
NUM_SECTIONS = 6
SEC_FMT = "<QQ32sIIQ"
SEC_SIZE = struct.calcsize(SEC_FMT)
EXP_FMT = "<HBBHHQIIII"
EXP_SIZE = struct.calcsize(EXP_FMT)

# Superblock byte lengths & half-integer offsets from engine/src/q4lite/q4_codec.hpp
SB_BYTES = {1: 58, 2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 7: 70, 8: 262}
SK_BITS = {2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 8: 8}
SK_HALF = {2: 1.5, 3: 3.5, 4: 7.5, 5: 15.5, 6: 31.5, 8: 0.0}


def align16k(n: int) -> int:
    return ((n + PAGE_16K - 1) // PAGE_16K) * PAGE_16K


def decode_sk_matrix(raw: bytes, n_sb: int, code: int) -> np.ndarray:
    """Decode [n_sb * 256] S_K superblocks into float32 [n_sb, 4, 64] matching q4_codec.hpp."""
    sbb = SB_BYTES[code]
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb, sbb)
    d_scale = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [n_sb, 1]
    u_sub = arr[:, 2:6].astype(np.float32) / 255.0                   # [n_sb, 4]
    eff = (d_scale * u_sub)[:, :, None]                              # [n_sb, 4, 1]
    pay = arr[:, 6:]                                                 # [n_sb, payload]

    if code == 8:
        q = pay.view(np.int8).astype(np.float32).reshape(n_sb, 4, 64)
        return q * eff
    if code == 4:
        lo = (pay & 0x0F).astype(np.float32)
        hi = ((pay >> 4) & 0x0F).astype(np.float32)
        q = np.empty((n_sb, 256), dtype=np.float32)
        q[:, 0::2] = lo
        q[:, 1::2] = hi
        return (q.reshape(n_sb, 4, 64) - 7.5) * eff
    if code == 2:
        q = np.empty((n_sb, 256), dtype=np.float32)
        q[:, 0::4] = pay & 0x03
        q[:, 1::4] = (pay >> 2) & 0x03
        q[:, 2::4] = (pay >> 4) & 0x03
        q[:, 3::4] = (pay >> 6) & 0x03
        return (q.reshape(n_sb, 4, 64) - 1.5) * eff
    # Generic bit-packed unsigned codes (S3_K, S5_K, S6_K): LSB-first bit stream per superblock
    bits = SK_BITS[code]
    unpacked = np.unpackbits(pay, axis=1, bitorder="little")[:, : 256 * bits]
    unpacked = unpacked.reshape(n_sb, 256, bits)
    weights = (1 << np.arange(bits, dtype=np.uint32))
    q = (unpacked.astype(np.uint32) * weights).sum(axis=2).astype(np.float32)
    return (q.reshape(n_sb, 4, 64) - SK_HALF[code]) * eff


def encode_sk_matrix(w: np.ndarray, code: int) -> bytes:
    """Encode float32 [n_sb, 4, 64] into exact S_K superblocks (code in {2, 3, 4, 5, 6, 8})."""
    n_sb = w.shape[0]
    sbb = SB_BYTES[code]
    out = np.zeros((n_sb, sbb), dtype=np.uint8)

    if code == 8:
        max_q = 127.0
    else:
        max_q = SK_HALF[code]

    # Per-group (64-weight) max abs -> per-superblock fp16 D + 4 x u8 sub-scales u[0..3]
    g_max = np.max(np.abs(w), axis=2)                      # [n_sb, 4]
    g_scale = g_max / max_q                                # [n_sb, 4]
    sb_d = np.max(g_scale, axis=1, keepdims=True)          # [n_sb, 1]
    sb_d_f16 = sb_d.astype(np.float16)
    sb_d_f32 = sb_d_f16.astype(np.float32)                 # [n_sb, 1]
    safe_d = np.where(sb_d_f32 > 0.0, sb_d_f32, 1.0)
    u = np.clip(np.round((g_scale / safe_d) * 255.0), 0, 255).astype(np.uint8)  # [n_sb, 4]
    # Ensure non-zero groups have u >= 1
    u = np.where((g_max > 0.0) & (u == 0), 1, u).astype(np.uint8)

    out[:, :2] = sb_d_f16.view(np.uint8)
    out[:, 2:6] = u

    eff = sb_d_f32 * (u.astype(np.float32) / 255.0)        # [n_sb, 4]
    inv_eff = np.where(eff > 0.0, 1.0 / eff, 0.0)[:, :, None]

    if code == 8:
        qi = np.clip(np.round(w * inv_eff), -127, 127).astype(np.int8).reshape(n_sb, 256)
        out[:, 6:] = qi.view(np.uint8)
        return out.tobytes()

    half = SK_HALF[code]
    max_u = (1 << SK_BITS[code]) - 1
    qu = np.clip(np.round(w * inv_eff + half), 0, max_u).astype(np.uint8).reshape(n_sb, 256)

    if code == 4:
        out[:, 6:] = (qu[:, 0::2] & 0x0F) | ((qu[:, 1::2] & 0x0F) << 4)
        return out.tobytes()
    if code == 2:
        out[:, 6:] = (
            (qu[:, 0::4] & 0x03)
            | ((qu[:, 1::4] & 0x03) << 2)
            | ((qu[:, 2::4] & 0x03) << 4)
            | ((qu[:, 3::4] & 0x03) << 6)
        )
        return out.tobytes()

    bits = SK_BITS[code]
    bit_planes = ((qu[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(n_sb, 256 * bits)
    out[:, 6:] = np.packbits(bit_planes, axis=1, bitorder="little")
    return out.tobytes()


def choose_recipe_codes(recipe: str, layer: int, n_layers: int, rank: int, cur_gu: int, cur_dn: int) -> tuple[int, int]:
    """Return (target_gu_code, target_dn_code) for (layer, expert_rank), never exceeding source precision."""
    if recipe == "fast-zh":
        # Protect early/late layers (0..3, L-4..L-1) and top hot experts; compress warm/cold middle experts
        edge = layer < 4 or layer >= n_layers - 4
        if edge:
            t_gu, t_dn = (4, 4) if rank < 64 else (3, 3)
        else:
            if rank < 32:
                t_gu, t_dn = 4, 4
            elif rank < 128:
                t_gu, t_dn = 3, 3
            else:
                t_gu, t_dn = 2, 3
        return min(cur_gu, t_gu), min(cur_dn, t_dn)
    if recipe == "turbo-200":
        # Aggressive bandwidth-first recipe targeting ~12-13 GiB experts for 175-200+ tok/s single-stream
        edge = layer < 2 or layer >= n_layers - 2
        if edge:
            t_gu, t_dn = (4, 4) if rank < 32 else (3, 3)
        else:
            if rank < 16:
                t_gu, t_dn = 4, 4
            elif rank < 64:
                t_gu, t_dn = 3, 3
            else:
                t_gu, t_dn = 2, 3
        return min(cur_gu, t_gu), min(cur_dn, t_dn)
    raise ValueError(f"Unknown recipe: {recipe}")


def load_strp_ranks(strp_path: Path | None, n_layers: int, n_exp: int) -> np.ndarray | None:
    """Load optional STRP usage profile (or return None to use existing Section 3 expert order)."""
    if not strp_path or not strp_path.is_file():
        return None
    raw = strp_path.read_bytes()
    # Try parsing trailing/aligned uint64 or uint32 [n_layers, n_exp] counts if present
    # Fallback safely to None if header layout differs
    if len(raw) >= n_layers * n_exp * 8:
        counts = np.frombuffer(raw[-n_layers * n_exp * 8 :], dtype=np.uint64).reshape(n_layers, n_exp)
        if counts.sum() > 0:
            order = np.argsort(-counts, axis=1)
            ranks = np.empty_like(order)
            for l in range(n_layers):
                ranks[l, order[l]] = np.arange(n_exp)
            return ranks
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack & re-quantize a .strata v1.2 file with a custom expert recipe.")
    ap.add_argument("--src", type=Path, required=True, help="Source .strata v1.2 file (e.g. Balanced.strata)")
    ap.add_argument("--dst", type=Path, required=True, help="Output custom .strata v1.2 file")
    ap.add_argument("--recipe", choices=("fast-zh", "turbo-200"), default="fast-zh")
    ap.add_argument("--profile", type=Path, default=None, help="Optional STRP usage profile for hot-expert ranking")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="Only inspect source and estimate output size")
    args = ap.parse_args()

    t0 = time.monotonic()
    with args.src.open("rb") as f:
        hdr_frame = bytearray(f.read(PAGE_16K))
        assert hdr_frame[:8] == MAGIC, "Invalid .strata magic"
        secs = [struct.unpack_from(SEC_FMT, hdr_frame, TABLE_OFF_16K + i * SEC_SIZE) for i in range(NUM_SECTIONS)]
        # Section 0: in Page16K layout, s0_off is typically 16384 (0x4000) and s0_bytes IS the zstd manifest directly;
        # in older layout s0_off == 0 and manifest starts at byte 4096 inside Section 0.
        s0_off, s0_len, _, _, _, _ = secs[0]
        f.seek(s0_off)
        s0_bytes = f.read(s0_len)
        man_zstd_in = s0_bytes if s0_bytes[:4] == b"\x28\xb5\x2f\xfd" else s0_bytes[4096:]
        manifest = json.loads(zstd_decompress(man_zstd_in))

        cfg = manifest.get("model_config") or manifest.get("cfg") or manifest
        n_layers = int(manifest.get("num_moe_layers") or cfg.get("num_hidden_layers") or 40)
        n_exp = int(manifest.get("num_experts_per_layer") or cfg.get("num_experts") or 256)
        D = int(cfg.get("hidden_size") or 2048)
        I_moe = int(cfg.get("moe_intermediate_size") or 512)
        sb_gu = (2 * I_moe * D) // 256
        sb_dn = (D * I_moe) // 256

        # Read Section 3 directory
        s3_off, s3_len, _, _, s3_flags, _ = secs[3]
        has_order = bool(s3_flags & 1)
        f.seek(s3_off)
        s3_raw = f.read(s3_len)
        total_exp = n_layers * n_exp
        entries = [struct.unpack_from(EXP_FMT, s3_raw, i * EXP_SIZE) for i in range(total_exp)]
        order_tail = s3_raw[total_exp * EXP_SIZE : total_exp * (EXP_SIZE + 2)] if has_order else b""

        # Determine per-(layer, eid) rank (0 = hottest)
        ranks = load_strp_ranks(args.profile, n_layers, n_exp)
        if ranks is None:
            # Derive rank from source slab size descending (hotter experts have higher precision in Balanced/Ultra)
            ranks = np.zeros((n_layers, n_exp), dtype=np.int32)
            for l in range(n_layers):
                sizes = np.array([entries[l * n_exp + e][6] for e in range(n_exp)], dtype=np.int64)
                ord_l = np.argsort(-sizes, kind="stable")
                ranks[l, ord_l] = np.arange(n_exp)

        plan = []
        src_exp_bytes = 0
        dst_exp_bytes = 0
        code_hist: dict[str, int] = {}
        for idx, ent in enumerate(entries):
            l, eid = divmod(idx, n_exp)
            _, cur_gu, cur_dn, cl, fl, boff, bbytes, dnoff, aux0, aux1 = ent
            t_gu, t_dn = choose_recipe_codes(args.recipe, l, n_layers, int(ranks[l, eid]), cur_gu, cur_dn)
            new_dnoff = 2 * I_moe + sb_gu * SB_BYTES[t_gu]
            new_bbytes = align16k(new_dnoff + sb_dn * SB_BYTES[t_dn])
            plan.append((idx, cur_gu, cur_dn, t_gu, t_dn, boff, bbytes, dnoff, new_dnoff, new_bbytes, cl, fl, aux0, aux1))
            src_exp_bytes += bbytes
            dst_exp_bytes += new_bbytes
            k = f"S{t_gu}/S{t_dn}"
            code_hist[k] = code_hist.get(k, 0) + 1

        trunk_gb = secs[1][1] / (1024**3)
        print(json.dumps({
            "recipe": args.recipe,
            "n_layers": n_layers,
            "n_exp": n_exp,
            "D": D,
            "I_moe": I_moe,
            "trunk_gib": round(trunk_gb, 2),
            "src_experts_gib": round(src_exp_bytes / (1024**3), 2),
            "dst_experts_gib": round(dst_exp_bytes / (1024**3), 2),
            "est_total_gib": round((secs[1][1] + dst_exp_bytes) / (1024**3), 2),
            "code_hist": code_hist,
        }, indent=2))
        if args.dry_run:
            return

        # Read unchanged sections 1, 2, 5
        def read_sec(sid: int) -> bytes:
            off, ln = secs[sid][0], secs[sid][1]
            if ln == 0:
                return b""
            f.seek(off)
            return f.read(ln)

        sec1 = read_sec(1)
        sec2 = read_sec(2)
        sec5 = read_sec(5)
        s4_base = secs[4][0]

        # Prepare new Section 3 + Section 4
        new_s3_entries = bytearray(total_exp * EXP_SIZE)
        new_sec4_offsets = [0] * total_exp
        cur_off = 0
        for item in plan:
            idx, _, _, t_gu, t_dn, _, _, _, new_dnoff, new_bbytes, cl, fl, aux0, aux1 = item
            eid = idx % n_exp
            new_sec4_offsets[idx] = cur_off
            struct.pack_into(EXP_FMT, new_s3_entries, idx * EXP_SIZE, eid, t_gu, t_dn, cl, fl, cur_off, new_bbytes, new_dnoff, aux0, aux1)
            cur_off += new_bbytes

        s3_payload = bytes(new_s3_entries) + order_tail
        s3_padded = s3_payload + b"\x00" * (align16k(len(s3_payload)) - len(s3_payload))

        # Update manifest tier name
        manifest["tier"] = f"custom-{args.recipe}"
        man_zstd = zstd_compress(json.dumps(manifest, separators=(",", ":")).encode("utf-8"), level=6)

        # Page16K layout: header frame at [0, PAGE_16K), Section 0 (manifest) at [PAGE_16K, ...)
        off_s0 = PAGE_16K
        s0_padded_len = align16k(len(man_zstd))
        off_s1 = off_s0 + s0_padded_len
        off_s2 = off_s1 + align16k(len(sec1))
        off_s3 = off_s2 + align16k(len(sec2))
        off_s4 = off_s3 + len(s3_padded)
        off_s5 = off_s4 + cur_off

        args.dst.parent.mkdir(parents=True, exist_ok=True)
        with args.dst.open("wb") as out_f:
            out_f.write(b"\x00" * (PAGE_16K + s0_padded_len))
            if sec1:
                out_f.write(sec1)
                if len(sec1) % PAGE_16K:
                    out_f.write(b"\x00" * (PAGE_16K - len(sec1) % PAGE_16K))
            if sec2:
                out_f.write(sec2)
                if len(sec2) % PAGE_16K:
                    out_f.write(b"\x00" * (PAGE_16K - len(sec2) % PAGE_16K))
            out_f.write(s3_padded)

            # Stream Section 4 layer-by-layer with parallel CPU re-quantization
            h4 = hashlib.sha256()

            def proc_expert(item_and_raw):
                item, slab = item_and_raw
                _, cur_gu, cur_dn, t_gu, t_dn, _, _, dnoff, new_dnoff, new_bbytes, *_ = item
                if cur_gu == t_gu and cur_dn == t_dn:
                    return slab
                sxd = slab[: 2 * I_moe]
                gu_raw = slab[2 * I_moe : dnoff]
                dn_raw = slab[dnoff : dnoff + sb_dn * SB_BYTES[cur_dn]]
                new_gu = gu_raw if cur_gu == t_gu else encode_sk_matrix(decode_sk_matrix(gu_raw, sb_gu, cur_gu), t_gu)
                new_dn = dn_raw if cur_dn == t_dn else encode_sk_matrix(decode_sk_matrix(dn_raw, sb_dn, cur_dn), t_dn)
                body = sxd + new_gu + new_dn
                return body + b"\x00" * (new_bbytes - len(body))

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for l in range(n_layers):
                    layer_items = plan[l * n_exp : (l + 1) * n_exp]
                    batch = []
                    for item in layer_items:
                        f.seek(s4_base + item[5])
                        batch.append((item, f.read(item[6])))
                    for res in pool.map(proc_expert, batch):
                        out_f.write(res)
                        h4.update(res)
                    if (l + 1) % 8 == 0 or l + 1 == n_layers:
                        print(f"[pack] layer {l + 1}/{n_layers} ({time.monotonic() - t0:.1f}s)", flush=True)

            if sec5:
                out_f.write(sec5)
                if len(sec5) % PAGE_16K:
                    out_f.write(b"\x00" * (PAGE_16K - len(sec5) % PAGE_16K))

            # Finalize header frame [0, 4096) and Section 0 [PAGE_16K, PAGE_16K + len(man_zstd))
            new_secs = [
                (off_s0, len(man_zstd), hashlib.sha256(man_zstd).digest(), 0, secs[0][4], secs[0][5]),
                (off_s1 if sec1 else 0, len(sec1), hashlib.sha256(sec1).digest() if sec1 else b"\x00" * 32, 1, secs[1][4], secs[1][5]),
                (off_s2 if sec2 else 0, len(sec2), hashlib.sha256(sec2).digest() if sec2 else b"\x00" * 32, 2, secs[2][4], secs[2][5]),
                (off_s3, len(s3_padded), hashlib.sha256(s3_padded).digest(), 3, secs[3][4], secs[3][5]),
                (off_s4, cur_off, h4.digest(), 4, secs[4][4], secs[4][5]),
                (off_s5 if sec5 else 0, len(sec5), hashlib.sha256(sec5).digest() if sec5 else b"\x00" * 32, 5, secs[5][4], secs[5][5]),
            ]
            out_hdr = bytearray(hdr_frame[:PAGE_16K])
            for i, se in enumerate(new_secs):
                struct.pack_into(SEC_FMT, out_hdr, TABLE_OFF_16K + i * SEC_SIZE, *se)
            out_f.seek(0)
            out_f.write(out_hdr)
            out_f.write(man_zstd)
            if len(man_zstd) % PAGE_16K:
                out_f.write(b"\x00" * (PAGE_16K - len(man_zstd) % PAGE_16K))

    print(f"[done] wrote {args.dst} ({args.dst.stat().st_size / (1024**3):.2f} GiB) in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
