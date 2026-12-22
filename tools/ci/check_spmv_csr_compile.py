"""Offline compile of the production CSR JIT functions; no Torch/GPU execution.

This checks compiler legality, not numerical correctness or device support.
Example: python tools/ci/check_spmv_csr_compile.py --backend cuda --arch 80 --alpha
"""

import argparse
import ast
import itertools
import json
import os
import sys
import types
from pathlib import Path


def jit_definitions(tree, exclude=()):
    """Select device functions without executing host-only decorators."""
    return [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name not in exclude
        and any(ast.unparse(decorator.func if isinstance(decorator, ast.Call) else decorator)
                == "triton.jit" for decorator in node.decorator_list)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "hip"), default="cuda")
    parser.add_argument("--arch", default="80")
    parser.add_argument("--subgroup-width", type=int, default=None)
    parser.add_argument("--alpha", action="store_true",
                        help="Also check CUDA Alpha fixup and compiler-layout selective reduction. "
                             "Explicit layouts and Raw require the FlagTree GPU tests.")
    parser.add_argument(
        "--output", type=Path, default=Path("build/spmv_csr_compile.json")
    )
    args = parser.parse_args()
    if args.alpha and (args.backend != "cuda" or args.subgroup_width not in (None, 32)):
        parser.error("--alpha requires CUDA warp32")
    root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / "build/triton-csr-cache"))
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    path = root / "src/flagsparse/sparse_operations/_spmv_csr_kernels.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # Load exactly the production JIT definitions; exclude Torch orchestration.
    definitions = jit_definitions(tree)
    module = types.ModuleType("_spmv_csr_offline_kernels")
    module.__dict__.update(triton=triton, tl=tl, __file__=str(path))
    sys.modules[module.__name__] = module
    exec(
        compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"),
        module.__dict__,
    )
    nnz_path = path.with_name("_spmv_csr_nnz.py")
    nnz_tree = ast.parse(nnz_path.read_text(encoding="utf-8"))
    nnz_definitions = jit_definitions(nnz_tree, exclude=("_nnz_kernel", "_segmented_add"))
    exec(compile(ast.Module(body=nnz_definitions, type_ignores=[]), str(nnz_path), "exec"), module.__dict__)
    width = args.subgroup_width or (32 if args.backend == "cuda" else 64)
    target = GPUTarget(
        args.backend, int(args.arch) if args.backend == "cuda" else args.arch, width
    )
    records = []

    def check(name, pointers, scalars, constants, warps=4):
        fn = getattr(module, name)
        signature = dict(
            pointers,
            **{key: "i64" for key in scalars},
            **{key: "constexpr" for key in constants},
        )
        assert set(signature) == set(fn.arg_names), (name, signature, fn.arg_names)
        kernel = triton.compile(
            ASTSource(fn, signature, constexprs=constants),
            target=target,
            options={"num_warps": warps, "enable_fp_fusion": False},
        )
        records.append(
            dict(
                kernel=name,
                signature=signature,
                constants=constants,
                num_warps=warps,
                shared_bytes=kernel.metadata.shared,
                status="COMPILED",
            )
        )
        print(f"compiled {name} {pointers} {constants}", flush=True)

    # CSR vector routes share all seven real input/output combinations. SpMM
    # panels below retain their separate half-input contract.
    for value, output in (("fp16", "fp16"), ("bf16", "bf16"), ("fp16", "fp32"),
                          ("bf16", "fp32"), ("fp32", "fp32"), ("fp32", "fp64"), ("fp64", "fp64")):
        acc = tl.float32 if value in ("fp16", "bf16") else tl.float64
        for chunks in (1, 2):
            check("subgroup_pair_mixed_kernel",
                  dict(A="*" + value, I="*i32", P="*i32", X="*" + value, Y="*" + output),
                  ("M", "XS", "YS"), dict(R=8, V=16, GROUPS=2, CHUNKS=chunks, ACC=acc))
        for fixed in (False, True):
            if not fixed and acc == tl.float32:
                continue  # Both index widths already covered below.
            scratch = "*fp32" if acc == tl.float32 else "*fp64"
            pointers = dict(A="*" + value, I="*i32", P="*i32", B="*" + value,
                            C=scratch, Partial=scratch, Owners="*i64", Out="*" + output)
            constants = dict(TILE=128, PANEL=1, FIXED=fixed)
            if fixed:
                pointers["Bounds"] = "*i64"
            else:
                constants["Bounds"] = None
            check("_mixed_nnz_panel", pointers,
                  ("M", "NNZ", "FIRST_TILE", "ROW_FIRST", "ROW_END", "COL_FIRST", "WIDTH",
                   "BS0", "BS1", "CS0", "CS1", "OS0", "OS1"), constants)
        if acc == tl.float64:
            check("_mixed_nnz_output", dict(C="*fp64", P="*i32", Out="*" + output),
                  ("ROW_FIRST", "ROW_END", "COLUMN", "WIDTH", "OS0", "OS1"), dict(TILE=128, PANEL=1))
    for final in (True, False):
        check("_fixed_boundary_reduce", dict(Input="*fp64", Owners="*i64", Output="*fp64",
              NextOwners="*i64", P="*i32", C="*fp64"), ("COUNT", "M", "ROW_FIRST", "ROW_END"),
              dict(TILE=128, WIDTH=1, BLOCK=256, FINAL=final))
    check("_mixed_boundary_reduce", dict(Input="*fp64", Output="*fp64", Starts="*i64", Ends="*i64"),
          (), dict(WIDTH=1, BLOCK=256))
    check("_mixed_boundary_finish", dict(Input="*fp64", Rows="*i64", C="*fp64"),
          ("ROW_FIRST",), dict(WIDTH=1))

    # Complex pointers expose native real components, never a Triton complex type.
    for value, index, panel, wide in itertools.product(("fp16", "bf16"), ("i32", "i64"), (1, 16), (False, True)):
        output = "fp32" if wide else value
        check("_mixed_nnz_panel",
              dict(A="*" + value, I="*" + index, P="*" + index, B="*" + value,
                   C="*fp32", Partial="*fp32", Owners="*i64", Out="*" + output),
              ("M", "NNZ", "FIRST_TILE", "ROW_FIRST", "ROW_END", "COL_FIRST", "WIDTH",
               "BS0", "BS1", "CS0", "CS1", "OS0", "OS1"),
              dict(TILE=128 if panel == 1 else 32, PANEL=panel, Bounds=None, FIXED=False))
        check("_mixed_nnz_output", dict(C="*fp32", P="*" + index, Out="*" + output),
              ("ROW_FIRST", "ROW_END", "COLUMN", "WIDTH", "OS0", "OS1"),
              dict(TILE=128 if panel == 1 else 32, PANEL=panel))
        check("_mixed_boundary_reduce", dict(Input="*fp32", Output="*fp32", Starts="*i64", Ends="*i64"),
              (), dict(WIDTH=panel, BLOCK=256))
        check("_mixed_boundary_finish", dict(Input="*fp32", Rows="*i64", C="*fp32"),
              ("ROW_FIRST",), dict(WIDTH=panel))
    check("_compact_boundaries", dict(Owners="*i64", Offsets="*i64", Selected="*i64", Rows="*i64"),
          ("COUNT",), dict(BLOCK=256))
    value_modes = (
        ("fp16", False, tl.float32),
        ("bf16", False, tl.float32),
        ("fp32", False, tl.float64),
        ("fp64", False, tl.float64),
        ("fp32", True, tl.float32),
        ("fp64", True, tl.float64),
    )
    if args.alpha:
        for acc, complex_input in itertools.product((tl.float32, tl.float64), (False, True)):
            target_ptr = "*fp64" if acc == tl.float64 else "*fp32"
            check("alpha_boundary_fixup", dict(OWNER="*i64", PART=target_ptr, Y=target_ptr),
                  ("M", "SLOTS", "YS"), dict(COMPLEX=complex_input, ACC=acc, B=256))
        for (value, complex_input, acc), col, ptr in itertools.product(
            value_modes, ("i32", "i64"), ("i32", "i64")
        ):
            check("alpha_selective_tle_kernel",
                  dict(A="*" + value, I="*" + col, P="*" + ptr, X="*" + value,
                       Y="*fp64" if acc == tl.float64 else "*fp32"),
                  ("M", "Z", "XS", "YS"),
                  dict(W=4, V=32, Q=256, STEPS=16, PREDICT=True, ALL=False,
                       COMPLEX=complex_input, ACC=acc, EXPLICIT=False, LAYOUT=None))
    for (value, complex_input, acc), col, ptr, indexed in itertools.product(
        value_modes, ("i32", "i64"), ("i32", "i64"), (False, True)
    ):
        pointers = dict(
            A="*" + value,
            CI="*" + col,
            RP="*" + ptr,
            X="*" + value,
            Y="*" + value,
            ROWS="*i64" if indexed else "*" + ptr,
        )
        check(
            "row_tile_kernel",
            pointers,
            ("N",),
            dict(
                INDEXED=indexed,
                R=2 * width // 8,
                V=8,
                STAGES=1,
                COMPLEX=complex_input,
                ACC=acc,
            ),
            2,
        )
        check(
            "row_vector_kernel",
            pointers,
            ("N",),
            dict(INDEXED=indexed, B=128, STAGES=1, COMPLEX=complex_input, ACC=acc),
            2,
        )
        if indexed and col == "i32" and (complex_input or value in ("fp16", "bf16")):
            for batch in (1, 4):
                check(
                    "bucket_rows_kernel",
                    pointers,
                    ("N",),
                    dict(
                        BATCH=batch, B=128, MAX_SEGS=3, COMPLEX=complex_input, ACC=acc
                    ),
                    2,
                )
    for ptr, adaptive in itertools.product(("i32", "i64"), (False, True)):
        check(
            "classify_kernel",
            dict(RP="*" + ptr, SHORT="*i64", MID="*i64", COUNTS="*i64"),
            ("M",),
            dict(S=32, L=1024, T=1024, ADAPTIVE=adaptive, B=256),
        )
    check(
        "compact_rows_kernel",
        {name: "*i64" for name in ("SHORT", "MID", "SP", "MP", "SR", "MR")},
        ("M",),
        dict(B=256),
    )
    for ptr in ("i32", "i64"):
        check(
            "descriptors_kernel",
            dict(
                PREFIX="*i64", RP="*" + ptr, ROWS="*i64", STARTS="*i64", LENGTHS="*i64"
            ),
            ("TOTAL", "M"),
            dict(T=1024, B=256),
        )
    for (value, complex_input, acc), col in itertools.product(
        value_modes, ("i32", "i64")
    ):
        check(
            "segment_kernel",
            dict(
                A="*" + value,
                CI="*" + col,
                X="*" + value,
                STARTS="*i64",
                LENGTHS="*i64",
                PARTIAL="*fp64" if acc == tl.float64 else "*fp32",
            ),
            (),
            dict(B=128, STAGES=1, COMPLEX=complex_input, ACC=acc),
            2,
        )
    for block, acc, complex_input in itertools.product(
        (2, 256), ("fp32", "fp64"), (False, True)
    ):
        check(
            "reduce_level_kernel",
            dict(
                PARTIAL="*" + acc,
                PREV_PREFIX="*i64",
                NEXT_PREFIX="*i64",
                OUTPUT="*" + acc,
            ),
            ("M",),
            dict(B=block, COMPLEX=complex_input),
        )
    for (value, complex_input, acc), empty, partial in itertools.product(
        value_modes, (False, True), (False, True)
    ):
        check(
            "finish_kernel",
            dict(
                PARTIAL="*fp64" if acc == tl.float64 else "*fp32",
                PREFIX="*i64",
                COUNTS="*i64",
                Y="*" + value,
            ),
            ("M",),
            dict(WRITE_EMPTY=empty, HAS_PARTIAL=partial, B=256, COMPLEX=complex_input),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                triton=triton.__version__,
                target=vars(target),
                numerical_validation=False,
                records=records,
            ),
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"{len(records)} variants compiled; report: {args.output}")


if __name__ == "__main__":
    main()
