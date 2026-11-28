#!/usr/bin/env python3
"""Unit tests for `check_simd_target_features.py`.

The check itself needs an x86_64 host and a release build to say anything, so
these cover the half that can be tested anywhere: the assembly parser, and the
decision it makes about a symbol. The fixtures are real symbols, lifted from an
`--emit=asm` build of this crate with and without `#[inline(always)]` on
`av1_simd::filters::deblock_edge_vertical` - the demonstration issue #341 asks
for, in a form that runs on every CI host rather than only the x86_64 one.
"""

from __future__ import annotations

import io
import pathlib
import tempfile
import unittest

import check_simd_target_features as checker

# `filters::deblock_edge_vertical::<vector::x86::Avx2>`, the kernel #336
# measured at 0.13-0.24x of scalar, as emitted when the wrapper did not inline
# it.
OUTLINED_KERNEL = (
    "__RINvNtNtCs7lEMBtiCmc_7zvidlib8av1_simd7filters21deblock_edge_vertical"
    "NtNtNtB4_6vector3x864Avx2EB6_"
)

# `vp9_simd::transforms::inverse_transform_add::<zvidlib_core::simd::vector::x86::Avx2>`,
# a VP9 kernel written over the shared vector types, outlined the same way.
OUTLINED_VP9_KERNEL = (
    "__RINvNtNtCs7lEMBtiCmc_19zvidlib_vp9_decoder8vp9_simd10transforms21inverse_transform_add"
    "NtNtNtNtCs9dUmMyQx2a_12zvidlib_core4simd6vector3x864Avx2EB8_"
)

# `vorbis_simd::kernels::overlap_add::<vector::x86::Avx2>`, the same defect in
# the Vorbis kernels' generic module (issue #572), mangled the way the AV1 one
# above is.
OUTLINED_VORBIS_KERNEL = (
    "__RINvNtNtCs7lEMBtiCmc_7zvidlib11vorbis_simd7kernels11overlap_add"
    "NtNtNtB4_6vector3x864Avx2EB6_"
)

# `zvidlib_vp8::simd::kernels::sixtap::<zvidlib_core::simd::vector::x86::Avx2>`:
# a VP8 kernel is generic over the same shared vector types (issue #569), and
# since the workspace split (#604) its `simd` module sits at its crate's root.
OUTLINED_VP8_KERNEL = (
    "__RINvNtNtCs7lEMBtiCmc_11zvidlib_vp84simd7kernels6sixtap"
    "NtNtNtNtCs9dUmMyQx2a_12zvidlib_core4simd6vector3x864Avx2EB8_"
)

# The `#[target_feature]` wrapper `zvidlib_vp8::simd` generates for that kernel.
VP8_WRAPPER = "__RNvNtCs7lEMBtiCmc_11zvidlib_vp84simd11sixtap_avx2"

# `core::core_arch::x86::avx2::_mm256_and_si256`, an intrinsic emitted as a
# function because the caller was not compiled with AVX2 enabled.
INTRINSIC = "__RNvNtNtNtCsl7QZrza34zr_4core9core_arch3x864avx216__mm256_and_si256"

# The `#[target_feature]` wrapper the dispatch macro generates. Not generic, so
# never a violation on its own, and what tells the check it is reading the right
# assembly.
WRAPPER = "__RNvNtCs7lEMBtiCmc_7zvidlib8av1_simd14deblock_v_avx2"

# `vorbis_encoder::simd::kernels::log_mdct::<vector::x86::Sse>` and the AVX2
# wrapper that should have absorbed it, from a build with the kernel forced to
# `#[inline(never)]` (issue #573). That build emitted no out-of-line intrinsic
# at all - every SSE operation the kernel uses is in the x86_64 baseline - so
# the outlined kernel is the only trace the defect leaves.
VORBIS_ENCODER_OUTLINED_KERNEL = (
    "_RINvNtNtNtCs2TqU2uc7h0A_7zvidlib14vorbis_encoder4simd7kernels8log_mdct"
    "NtNtNtB4_6vector3x863SseEB8_"
)
VORBIS_ENCODER_WRAPPER = "_RNvNtNtCs2TqU2uc7h0A_7zvidlib14vorbis_encoder4simd13log_mdct_avx2"


def asm(*lines: str) -> io.StringIO:
    return io.StringIO("\n".join(lines) + "\n")


class ReadableTest(unittest.TestCase):
    def test_renders_a_generic_kernel_with_its_vector_argument(self):
        # The vector type is the whole point of the rendering: without it a
        # reader cannot tell which instruction set's arm regressed.
        self.assertEqual(
            checker.readable(OUTLINED_KERNEL),
            "zvidlib::av1_simd::filters::deblock_edge_vertical::vector::x86::Avx2",
        )

    def test_renders_an_intrinsic(self):
        self.assertEqual(
            checker.readable(INTRINSIC),
            "core::core_arch::x86::avx2::_mm256_and_si256",
        )

    def test_leaves_an_unparsable_symbol_alone(self):
        self.assertEqual(checker.readable("_main"), "_main")


class ClassificationTest(unittest.TestCase):
    def test_a_wrapper_is_not_a_violation(self):
        self.assertFalse(checker.is_outlined_kernel(WRAPPER))
        self.assertFalse(checker.is_core_arch(WRAPPER))

    def test_a_generic_kernel_instantiation_is_outlined(self):
        self.assertTrue(checker.is_outlined_kernel(OUTLINED_KERNEL))

    def test_a_generic_vp9_kernel_instantiation_is_outlined(self):
        self.assertTrue(checker.is_outlined_kernel(OUTLINED_VP9_KERNEL))

    def test_a_vorbis_kernel_instantiation_is_outlined(self):
        self.assertTrue(checker.is_outlined_kernel(OUTLINED_VORBIS_KERNEL))
        self.assertEqual(
            checker.readable(OUTLINED_VORBIS_KERNEL),
            "zvidlib::vorbis_simd::kernels::overlap_add::vector::x86::Avx2",
        )

    def test_a_vorbis_encoder_kernel_instantiation_is_outlined(self):
        self.assertTrue(checker.is_outlined_kernel(VORBIS_ENCODER_OUTLINED_KERNEL))
        self.assertFalse(checker.is_outlined_kernel(VORBIS_ENCODER_WRAPPER))
        self.assertEqual(
            checker.readable(VORBIS_ENCODER_OUTLINED_KERNEL),
            "zvidlib::vorbis_encoder::simd::kernels::log_mdct::vector::x86::Sse",
        )

    def test_a_vp8_kernel_instantiation_is_outlined(self):
        self.assertTrue(checker.is_outlined_kernel(OUTLINED_VP8_KERNEL))

    def test_a_vp8_wrapper_is_not_a_violation(self):
        self.assertFalse(checker.is_outlined_kernel(VP8_WRAPPER))
        self.assertFalse(checker.is_core_arch(VP8_WRAPPER))

    def test_an_intrinsic_is_recognized(self):
        self.assertTrue(checker.is_core_arch(INTRINSIC))

    def test_the_word_alone_is_not_a_symbol(self):
        # Without the length prefix, a mention of `core_arch` in a string
        # literal or a `.ascii` directive would read as an intrinsic call.
        self.assertFalse(checker.is_core_arch("core_arch"))


class AnalyzeTest(unittest.TestCase):
    def test_a_clean_module_reports_nothing(self):
        violations, seen = checker.analyze(
            asm(
                f"{WRAPPER}:",
                "\tvpaddd\t%ymm0, %ymm1, %ymm0",
                "LBB0_1:",
                "\tjmp\tLBB0_1",
                "\tretq",
            )
        )
        self.assertEqual(violations, [])
        self.assertEqual(seen, 1)

    def test_an_outlined_kernel_is_a_violation(self):
        violations, _ = checker.analyze(asm(f"{OUTLINED_KERNEL}:", "\tretq"))
        self.assertEqual(len(violations), 1)
        self.assertIn("outlined generic kernel", violations[0])
        self.assertIn("deblock_edge_vertical", violations[0])

    def test_a_wrapper_branching_to_an_outlined_vorbis_encoder_kernel_is_a_violation(self):
        violations, _ = checker.analyze(
            asm(
                f"{VORBIS_ENCODER_WRAPPER}:",
                f"\tjmp\t{VORBIS_ENCODER_OUTLINED_KERNEL}",
                f"{VORBIS_ENCODER_OUTLINED_KERNEL}:",
                "\tretq",
            )
        )
        self.assertEqual(len(violations), 2)
        self.assertIn("outlined generic kernel", violations[0])
        self.assertIn("log_mdct_avx2", violations[1])

    def test_an_emitted_intrinsic_is_a_violation(self):
        violations, _ = checker.analyze(asm(f"{INTRINSIC}:", "\tretq"))
        self.assertEqual(len(violations), 1)
        self.assertIn("out-of-line intrinsic", violations[0])

    def test_calls_are_grouped_and_attributed_to_their_caller(self):
        violations, _ = checker.analyze(
            asm(
                f"{OUTLINED_KERNEL}:",
                f"\tcallq\t{INTRINSIC}",
                "LBB1_4:",
                f"\tcallq\t{INTRINSIC}",
                f"\tcallq\t{INTRINSIC}",
                "\tretq",
            )
        )
        # One for the definition, one for the three calls - the local label
        # between them must not be mistaken for a new enclosing function.
        self.assertEqual(len(violations), 2)
        grouped = violations[-1]
        self.assertIn("deblock_edge_vertical", grouped.splitlines()[0])
        self.assertIn("3 times", grouped)

    def test_a_tail_call_into_a_kernel_is_a_violation(self):
        violations, _ = checker.analyze(
            asm(f"{WRAPPER}:", f"\tjmp\t{OUTLINED_KERNEL}")
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("branches to", violations[0])

    def test_a_pic_call_is_still_recognized(self):
        violations, _ = checker.analyze(
            asm(f"{WRAPPER}:", f"\tcallq\t*{INTRINSIC}@GOTPCREL(%rip)")
        )
        self.assertEqual(len(violations), 1)

    def test_assembly_without_the_module_is_not_evidence(self):
        _, seen = checker.analyze(asm("_main:", "\tretq"))
        self.assertEqual(seen, 0)


class CheckTest(unittest.TestCase):
    """`check`'s exit statuses, which are what CI acts on."""

    def _run(self, body: str) -> int:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "crate.s"
            path.write_text(body, encoding="utf-8")
            return checker.main(["check", "--asm", str(path)])

    def test_clean_assembly_passes(self):
        self.assertEqual(self._run(f"{WRAPPER}:\n\tvpaddd\t%ymm0, %ymm1, %ymm0\n"), 0)

    def test_a_violation_fails(self):
        self.assertEqual(self._run(f"{OUTLINED_KERNEL}:\n\tretq\n"), 1)

    def test_assembly_without_the_module_is_an_error_not_a_pass(self):
        self.assertEqual(self._run("_main:\n\tretq\n"), 2)

    def test_a_missing_file_is_an_error(self):
        self.assertEqual(checker.main(["check", "--asm", "/nonexistent/crate.s"]), 2)


class EmittedAssemblyTest(unittest.TestCase):
    def _touch(self, root, relative):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return path

    def test_finds_assembly_in_the_flat_deps_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            emitted = self._touch(root, "release/deps/zvidlib_color-0123.s")
            self.assertEqual(checker.emitted_assembly(root, None), [emitted])

    def test_finds_assembly_in_the_per_unit_build_layout(self):
        # Cargo 1.100 writes each unit's output under build/<package>/<hash>/out.
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            emitted = self._touch(
                root, "release/build/zvidlib-color/0123/out/zvidlib_color-0123.s"
            )
            self.assertEqual(checker.emitted_assembly(root, None), [emitted])

    def test_looks_under_the_target_triple(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            self._touch(root, "release/deps/zvidlib_color-0123.s")
            emitted = self._touch(
                root,
                "x86_64-unknown-linux-gnu/release/build/zvidlib-vp8/4567/out/zvidlib_vp8-4567.s",
            )
            self.assertEqual(
                checker.emitted_assembly(root, "x86_64-unknown-linux-gnu"), [emitted]
            )

    def test_ignores_assembly_from_other_crates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            self._touch(root, "release/build/cfg-if/89ab/out/cfg_if-89ab.s")
            self.assertEqual(checker.emitted_assembly(root, None), [])


if __name__ == "__main__":
    unittest.main()
