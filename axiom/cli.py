"""Command-line interface for Axiom lossless N-D numerical compression."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from . import codec as axiom
except ImportError:
    import codec as axiom


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="axiom",
        description="Axiom -- High-Speed Lossless N-D Numerical Compressor (.npy <-> .ax)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("compress", help="Compress a .npy array into a .ax archive")
    p_c.add_argument("input", type=Path, help="Input .npy file")
    p_c.add_argument("output", type=Path, help="Output .ax file")
    p_c.add_argument("-m", "--mode", choices=axiom.MODES, default="balanced")
    p_c.add_argument("-t", "--threads", type=int, default=1)
    p_c.add_argument("--verify", action="store_true", help="Verify bit-exact round-trip")

    p_d = sub.add_parser("decompress", help="Decompress a .ax archive back into .npy")
    p_d.add_argument("input", type=Path, help="Input .ax file")
    p_d.add_argument("output", type=Path, help="Output .npy file")
    p_d.add_argument("-t", "--threads", type=int, default=1)

    p_i = sub.add_parser("info", help="Inspect header metadata of a .ax archive")
    p_i.add_argument("input", type=Path, help="Input .ax file")

    args = parser.parse_args(argv)

    if args.cmd == "compress":
        arr = np.ascontiguousarray(np.load(args.input))
        blob, info = axiom.encode_verbose(arr, mode=args.mode, threads=args.threads)
        if args.verify:
            dec = axiom.decode(blob, threads=args.threads)
            if dec.shape != arr.shape or dec.dtype != arr.dtype or dec.tobytes() != arr.tobytes():
                print("ERROR: bit-exact verification failed!", file=sys.stderr)
                return 2
        args.output.write_bytes(blob)
        mb = arr.nbytes / 1e6
        print(
            f"Compressed {args.input.name} {arr.shape} {arr.dtype}: "
            f"{arr.nbytes:,} B -> {len(blob):,} B ({info['ratio']:.2f}x) "
            f"in {info['encode_ms']:.2f} ms ({mb / (info['encode_ms'] / 1e3):.1f} MB/s) "
            f"[pipe={info['pipe']}]"
        )
        return 0

    if args.cmd == "decompress":
        blob = args.input.read_bytes()
        arr, info = axiom.decode_verbose(blob, threads=args.threads)
        np.save(args.output, arr)
        mb = arr.nbytes / 1e6
        print(
            f"Decompressed {args.input.name} -> {args.output.name} {arr.shape} {arr.dtype}: "
            f"{len(blob):,} B -> {arr.nbytes:,} B in {info['decode_ms']:.2f} ms "
            f"({mb / (info['decode_ms'] / 1e3):.1f} MB/s)"
        )
        return 0

    if args.cmd == "info":
        blob = args.input.read_bytes()
        arr, info = axiom.decode_verbose(blob, threads=1)
        print(
            f"File: {args.input}\n"
            f"  Shape:      {tuple(info['shape'])}\n"
            f"  Dtype:      {info['dtype']}\n"
            f"  Pipeline:   {info['pipe']} (id={info['pipe_id']})\n"
            f"  Compressed: {len(blob):,} B\n"
            f"  Raw:        {arr.nbytes:,} B ({arr.nbytes / len(blob):.2f}x)\n"
            f"  Checksum:   XXH64 OK"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
