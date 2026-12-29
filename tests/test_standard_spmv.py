"""CPU-only regression tests. No accelerator, Triton or dataset download needed."""

import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from benchmark.standard.accuracy import Reference
from benchmark.standard.audit import audit
from benchmark.standard.dataset import Entry
from benchmark.standard.input import DTYPES, SpmvInput, count_underflow, load_input, standard_rhs
from tests.test_spmv_csr import configure_inputs, parser


def single_row(values, dtype, x=None):
    n = len(values)
    return SpmvInput(torch.tensor(values, dtype=dtype), torch.arange(n, dtype=torch.int32),
                     torch.tensor([0, n], dtype=torch.int32), (1, n),
                     torch.ones(n, dtype=dtype) if x is None else torch.tensor(x, dtype=dtype))


class StandardSpmv(unittest.TestCase):
    def test_hcu_mixed_inputs_and_replay(self):
        from benchmark.standard.mixed import prepare_input
        path = self.matrix("real general\n2 3 3\n1 1 0\n1 2 1e-10\n2 3 1.1\n")
        for dtype in (torch.float16, torch.bfloat16):
            info = {}
            src, a, x, ref, _, _ = prepare_input(path, dtype, torch.float32, info)
            self.assertTrue(torch.equal(x, standard_rhs(3, torch.float64).to(dtype)))
            self.assertEqual(ref.inspect_row(1)[0], float(a[-1]) * float(x[-1]))
            self.assertEqual(info["input_underflow_count"], int(dtype == torch.float16))
            self.assertEqual(info["nnz_stored"], 3)
            self.assertEqual(len(info["data_fingerprint"]), 64)
            _, _, old_x, _, _, _ = prepare_input(path, dtype, dtype, info, standard=False)
            self.assertTrue(torch.equal(old_x, torch.randn(3, generator=torch.Generator().manual_seed(2026)).to(dtype)))

    def test_hcu_mixed_store_rounding_and_zero(self):
        for dtype, p in ((torch.float16, 11), (torch.bfloat16, 8)):
            half = 2.**-p
            ref = Reference(single_row([1., half], torch.float32))
            self.assertEqual(ref.check_mixed(torch.tensor([1.], dtype=dtype), dtype)["row_bound_status"], "PASS")
            self.assertEqual(ref.check_mixed(torch.tensor([1.+4*half], dtype=dtype), dtype)["row_bound_status"], "FAIL")
            self.assertEqual(ref.check_mixed(torch.ones(1), torch.float32)["row_bound_status"], "FAIL")
            zero = Reference(single_row([0.], torch.float32))
            self.assertEqual(zero.check_mixed(torch.tensor([1.], dtype=dtype), dtype)["mismatch_count"], 1)
            with self.assertRaises(ValueError):
                zero.check_mixed(torch.ones(1), dtype)
        sub = Reference(single_row([2.**-25], torch.float32))
        self.assertEqual(sub.check_mixed(torch.zeros(1, dtype=torch.float16), torch.float16)["row_bound_status"], "PASS")

    def test_hcu_mixed_cancellation_and_allclose_details(self):
        from benchmark.standard.mixed import check_output
        ref = Reference(single_row([1024., -1024., 1.], torch.float32))
        result = check_output(ref, torch.tensor([1.00001]), torch.ones(1), torch.float32, 1.3e-6, 1.3e-6)
        self.assertEqual((result["allclose_status"], result["row_bound_status"]), ("FAIL", "PASS"))
        self.assertIn('"row":0', result["allclose_failed_rows"])
        result = check_output(ref, torch.tensor([float("nan")]), torch.ones(1), torch.float32, 1e-6, 1e-6)
        self.assertEqual(result["nonfinite_count"], 1)

    def test_hcu_mixed_range_is_not_a_kernel_failure(self):
        from benchmark.standard.mixed import OutOfRange, prepare_input
        for column, value, field in ((1, 70000, "input_overflow_count"), (2, 60000, "output_overflow_count")):
            path = self.matrix(f"real general\n1 3 1\n1 {column} {value}\n")
            info = {}
            with self.assertRaises(OutOfRange):
                prepare_input(path, torch.float16, torch.float16, info)
            self.assertEqual(info[field], 1)

    def test_hcu_standard_vendor_checks_timed_output_and_retains_time(self):
        import json
        import subprocess
        from tests.test_spmv_csr import _csr_native_vendor

        case = single_row([1], torch.float32)
        ref = Reference(case)
        with tempfile.TemporaryDirectory() as tmp:
            args = parser().parse_args(["--standard-input", "example.mtx", "--csv", str(Path(tmp) / "out.csv")])
            args.vendor_timeout = 30

            def worker(command, **kwargs):
                request, response = map(Path, command[-2:])
                self.assertTrue(torch.load(request, weights_only=True)["hcu_standard"])
                response.write_text(json.dumps(dict(vendor_status=initial, vendor_ms=0.25)))
                torch.save(torch.tensor([value], dtype=case.data.dtype), response.with_suffix(".pt"))
                return subprocess.CompletedProcess(command, 0)

            for value, initial, bound in [(1., "PASS", "PASS"), (1.000001, "PASS", "FAIL"),
                                          (1., "FAIL", "PASS")]:
                with patch("subprocess.run", worker):
                    row = _csr_native_vendor(case.data, case.indices, case.indptr, case.x,
                                             case.shape, "non", torch.ones(1), 1e-5, 1e-6, args, 1,
                                             standard_ref=ref)
                self.assertEqual(row["vendor_allclose_status"], initial)
                self.assertEqual(row["vendor_row_bound_status"], bound)
                self.assertEqual(row["vendor_status"], "FAIL" if "FAIL" in (initial, bound) else "PASS")
                self.assertEqual(row["vendor_ms"], 0.25)
                self.assertNotIn("_hcu_output", row)

    def matrix(self, text):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "input.mtx"
        path.write_text("%%MatrixMarket matrix coordinate " + text, encoding="ascii")
        return path

    def test_rhs_pattern_rectangular(self):
        path = self.matrix("pattern general\n1 2 1\n1 2\n")
        for dtype in DTYPES:
            expected = torch.tensor([((17 * j + 13) % 31 - 15) / 7 for j in range(99)], dtype=dtype)
            self.assertTrue(torch.equal(standard_rhs(99, dtype), expected))
            self.assertEqual(len(standard_rhs(0, dtype)), 0)
            case = load_input(path, dtype)
            self.assertEqual(Reference(case).inspect_row(0), (expected[1], expected[1], 1))
            self.assertEqual(case.indices.dtype, torch.int32)
            self.assertEqual(case.indptr.dtype, torch.int32)

    def test_round_before_reference_and_keep_zeros(self):
        path = self.matrix("real general\n1 1 1\n1 1 1e-100\n")
        a, b = [replace(load_input(path, dtype), x=torch.ones(1, dtype=dtype)) for dtype in DTYPES]
        self.assertEqual(count_underflow(a, b), 1)
        self.assertEqual(Reference(a).inspect_row(0), (0, 0, 1))
        self.assertEqual(Reference(b).inspect_row(0), (1e-100, 1e-100, 1))
        self.assertEqual(Reference(a).check(torch.tensor([1e-30]))["mismatch_count"], 1)
        self.assertIsNone(a.metadata()["fp32_underflow_count"])
        self.assertNotEqual(a.metadata()["data_fingerprint"], b.metadata()["data_fingerprint"])
        with self.assertRaises(ValueError):
            count_underflow(a, replace(b, shape=(1, 2)))

    def test_symmetry_duplicates_and_empty_rows(self):
        path = self.matrix("integer symmetric\n4 4 4\n2 1 3\n2 1 -3\n2 2 0\n3 3 2\n")
        a, b = [load_input(path, dtype) for dtype in DTYPES]
        self.assertEqual(a.indptr.tolist(), [0, 1, 3, 4, 4])
        self.assertEqual(a.metadata()["zero_count"], 3)
        self.assertEqual(count_underflow(a, b), 0)
        ref = Reference(a)
        self.assertEqual(ref.inspect_row(3), (0, 0, 0))
        y = torch.tensor([0, 0, a.x[2] * 2, 0])
        self.assertEqual(ref.check(y)["row_bound_status"], "PASS")
        y[3] = 1e-30
        self.assertEqual(ref.check(y)["first_failure_row"], 3)

    def test_extended_products_and_sequential_accumulation(self):
        for dtype, power in zip(DTYPES, (13, 27)):
            d = 2.0 ** -power
            ref = Reference(single_row([1 + d, -1], dtype, [1 - d, 1]))
            self.assertGreater(ref.mantissa_bits, 53)
            self.assertEqual(ref.inspect_row(0)[0], -d * d)
        ref = Reference(single_row([2**53, 1, -(2**53)], torch.float64))
        self.assertEqual(ref.inspect_row(0)[0], 1)
        self.assertEqual(ref.check(torch.tensor([0.], dtype=torch.float64))["noise_rows"], 1)

    def test_noise_and_nonfinite_precedence(self):
        ref = Reference(single_row([1, -1], torch.float32))
        stats = ref.check(torch.tensor([1.]))
        self.assertEqual((stats["noise_rows"], stats["checked_rows"]), (1, 0))
        self.assertIsNone(stats["max_abs_row"])
        for v in (float("nan"), float("inf"), -float("inf")):
            stats = ref.check(torch.tensor([v]))
            self.assertEqual(stats["row_bound_status"], "FAIL")
            self.assertEqual((stats["nonfinite_count"], stats["noise_rows"]), (1, 0))

    def test_threshold_and_next_value(self):
        for dtype in DTYPES:
            ref = Reference(single_row([1], dtype))
            edge = torch.tensor([1 + 2 * torch.finfo(dtype).eps], dtype=dtype)
            self.assertEqual(ref.check(edge)["row_bound_status"], "PASS")
            stats = ref.check(torch.nextafter(edge, edge + 1))
            self.assertEqual(stats["first_failure_row"], 0)
            self.assertEqual(stats["worst_bound_row"], 0)
            self.assertGreater(stats["max_bound_ratio"], 1)

    def test_invalid_csr_and_output(self):
        path = self.matrix("complex general\n1 1 1\n1 1 1 2\n")
        with self.assertRaisesRegex(ValueError, "real, integer or pattern"):
            load_input(path, torch.float32)
        case = single_row([1], torch.float32)
        for invalid in (replace(case, indices=case.indices + 1),
                        replace(case, indptr=case.indptr + 1),
                        replace(case, data=torch.tensor([float("nan")])),
                        replace(case, x=case.x.double())):
            with self.assertRaises(ValueError):
                Reference(invalid)
        with self.assertRaises(ValueError):
            Reference(case).check(torch.zeros(1, dtype=torch.float64))

    def test_audit_preserves_failures_for_both_precisions(self):
        path = self.matrix("real general\n1 2 2\n1 1 0\n1 2 1e-100\n")
        entry = Entry("local", "group/example", path, (1, 2), 2, 2)
        fp64, fp32 = audit(entry)
        self.assertEqual((fp64["zero_count"], fp32["zero_count"]), (1, 2))
        self.assertEqual(fp32["fp32_underflow_count"], 1)
        for bad in (replace(entry, nnz_stored=1), replace(entry, path=path.with_name("missing.mtx"))):
            self.assertEqual([r["status"] for r in audit(bad)], ["ERROR", "ERROR"])

    def test_cli_opt_in(self):
        def parse(*args):
            p = parser()
            p.add_argument("--type-combos")
            parsed = p.parse_args(args)
            configure_inputs(p, parsed)
            return parsed
        native = parse("--synthetic")
        self.assertFalse(native.standard_input)
        self.assertEqual(native.index_dtypes, "int32,int64")
        self.assertEqual(parse("--standard-input", "a.mtx").index_dtypes, "int32")
        combo = "--type-combos=float16:float16:float32"
        for flag in ("--standard-input", "--hcu-mixed-row-check"):
            self.assertEqual(parse("a.mtx", flag, combo).index_dtypes, "int32")
        for flags in (("--hcu-mixed-row-check",), ("--standard-input", "--hcu-mixed-row-check", combo),
                      ("--standard-input", combo, "--cuda-csr-public")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse("a.mtx", *flags)
        for option in ("--synthetic", "--ops=trans", "--index-dtype=int64", "--dtype=complex64",
                       "--cuda-csr-rhs-seed=1", "--type-combos=x"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse("--standard-input", "a.mtx", option)


if __name__ == "__main__":
    unittest.main()
