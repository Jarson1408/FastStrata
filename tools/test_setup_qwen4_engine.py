"""Tests for setup.py's Qwen4 engine (FASTSTRATA QWEN4-ENGINE): Qwen4 runs on upstream PolyStrata's engine with our
patches, built into its own folder beside engine-poly/; Qwen3.6 and Ornith stay on strata-poly.  The pinned commit and the
patches, the archive's check, the patches' application, --qwen4-engine-src, and the run config Qwen4 gets on fake
machines (upstream's options, and of FastStrata's only --conversation-disk, which the second patch adds).  No GPU, no network, nothing written outside temporary folders: the download,
the build tools and CMake are stand-ins.

    python -m unittest tools.test_setup_qwen4_engine
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import test_setup_multi as multi  # noqa: E402

WORKTREE = ROOT / ".claude" / "worktrees" / "upstream-qwen4-poly12"
OUR_COMMIT = "a1927a4026ad96d6aef88f2866dc6adefaac837f"   # faststrata/qwen4-poly12: the gather, then the disk
FAKE_PATCH = """diff --git a/engine/src/poly/qwen4.cpp b/engine/src/poly/qwen4.cpp
index 1111111..2222222 100644
--- a/engine/src/poly/qwen4.cpp
+++ b/engine/src/poly/qwen4.cpp
@@ -1,4 +1,4 @@
 a
-b
+B
 c
 d
"""
PLAIN = {"engine/CMakeLists.txt": b"project(x)\n", "engine/src/poly/qwen4.cpp": b"a\nb\nc\nd\n",
         "engine/src/poly/other.cpp": b"x\n"}
# what upstream's usage text lists (strata-poly --help of the pinned commit's build), the options Qwen4's config may use
UPSTREAM_FLAGS = {"--model", "--max-context", "--expert-profile", "--conversation-cache-mib",
                  "--conversation-cache-slots", "--vram-reserve-mib", "--kv", "--kv-resident", "--prompt-batch",
                  "--threads", "--no-draft"}
OURS_ONLY = ("--kv-q8", "--kv-q4", "--kv-q4-keys", "--attn-split", "--graph-experts", "--elastic-prefill",
             "--lend-staging", "--stage-next", "--suffix-drafts", "--cpu-multi", "--kv-stream", "--tail-skip",
             "--prompt-cache-message", "--conversation-disk", "--no-draft", "--draft-model")
Q4X = "strata-qwen4-ud-q4_k_xl.json"
RAM12 = {"cards": [("NVIDIA GeForce RTX 4070", 12282, "89")], "ram": 63.7}
CARD8 = {"cards": [("NVIDIA GeForce RTX 4060 Laptop GPU", 8188, "89")], "ram": 47.7}
BIG = {"cards": [("NVIDIA GeForce RTX 4070", 12282, "89")], "ram": 95.7}


def fake_archive(path: Path, files=PLAIN, top="PolyStrata-df2c3ff") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(top + "/", "")
        z.writestr(top + "/README.md", "upstream\n")
        for rel, data in files.items():
            z.writestr(f"{top}/{rel}", data)
    return path


def engine_files(files=PLAIN):
    return [(rel[len("engine/"):], data) for rel, data in files.items()]


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        result = fn(*a, **k)
    return result, buf.getvalue()


def git(*args, cwd=WORKTREE) -> bytes:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True).stdout


class ThePinnedEngineAndItsPatch(unittest.TestCase):
    def test_the_constants_are_there_and_the_patch_is_the_one_that_was_pinned(self):
        self.assertRegex(setup.QWEN4_ENGINE_COMMIT, r"^[0-9a-f]{40}$")
        self.assertEqual(setup.QWEN4_ENGINE_COMMIT, "461eeedf3863208539302fe731624cfc2dbfd16e")
        self.assertRegex(setup.QWEN4_ENGINE_FILES_SHA256, r"^[0-9a-f]{64}$")
        self.assertRegex(setup.QWEN4_ENGINE_PATCH_SHA256, r"^[0-9a-f]{64}$")
        self.assertTrue(setup.QWEN4_ENGINE_REPO.startswith("https://github.com/VecSzn/PolyStrata"))
        patches = [ROOT / p for p in setup.QWEN4_ENGINE_PATCHES]
        self.assertEqual(setup.qwen4_patch_sha256(patches), setup.QWEN4_ENGINE_PATCH_SHA256)
        self.assertEqual(setup.qwen4_patch_paths(), [p.resolve() for p in patches])
        self.assertEqual(setup.QWEN4_ENGINE_DIR, "engine-poly-qwen4")
        self.assertNotEqual(setup.QWEN4_ENGINE_DIR, setup.ENGINE_POLY_DIR)

    def test_the_patches_change_these_files_of_the_engine_and_nothing_else(self):
        gather, disk = (setup.qwen4_patch_files((ROOT / p).read_text(encoding="utf-8")) for p in setup.QWEN4_ENGINE_PATCHES)
        self.assertEqual(sorted(p for p, _h in gather),
                         ["engine/src/poly/qwen4.cpp", "engine/src/poly/qwen4.cu", "engine/src/poly/qwen4.hpp",
                          "engine/src/poly/qwen4_kernels.hpp"])
        self.assertEqual(sorted(p for p, _h in disk),
                         ["engine/cmake/strata_poly.cmake", "engine/metal/CMakeLists.txt",
                          "engine/src/poly/conversation_disk.cpp", "engine/src/poly/conversation_disk.hpp",
                          "engine/src/poly/conversations.hpp", "engine/src/poly/conversations_test.cpp",
                          "engine/src/poly/main.cpp", "engine/src/poly/spill.cpp", "engine/src/poly/spill.hpp"])
        new = sorted(p for p, h in disk if len(h) == 1 and h[0][0] == 0)
        self.assertEqual(new, ["engine/src/poly/conversation_disk.cpp", "engine/src/poly/conversation_disk.hpp"])
        self.assertTrue(all(hunks for _p, hunks in gather + disk))
        self.assertFalse({p for p, _h in gather} & {p for p, _h in disk})     # one diff, one after the other

    def test_the_patches_turn_upstreams_files_into_ours(self):
        """Upstream's files at the pinned commit, patched, are the files of our commit (read from the worktree of
        faststrata/qwen4-poly12; skipped without it), the two new ones made; and the patches taken out again give
        upstream's, without the new ones."""
        try:
            git("cat-file", "-e", OUR_COMMIT)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("no worktree of faststrata/qwen4-poly12 here")
        patch = setup.qwen4_patch_bytes(setup.qwen4_patch_paths()).decode("utf-8")
        files = setup.qwen4_patch_files(patch)
        names = [p for p, _h in files]
        new = {p for p, h in files if len(h) == 1 and h[0][0] == 0}
        with tempfile.TemporaryDirectory() as t:
            tree = Path(t)
            for n in names:
                if n not in new:
                    (tree / n).parent.mkdir(parents=True, exist_ok=True)
                    (tree / n).write_bytes(git("show", f"{setup.QWEN4_ENGINE_COMMIT}:{n}"))
            self.assertEqual(setup.qwen4_tree_state(tree, patch), "plain")
            self.assertTrue(setup.qwen4_apply_patch(tree, patch))
            for n in names:
                self.assertEqual((tree / n).read_bytes(), git("show", f"{OUR_COMMIT}:{n}"), n)
            self.assertEqual(setup.qwen4_tree_state(tree, patch), "patched")
            self.assertTrue(setup.qwen4_apply_patch(tree, patch, reverse=True))
            for n in names:
                if n in new:
                    self.assertFalse((tree / n).exists(), n)
                else:
                    self.assertEqual((tree / n).read_bytes(), git("show", f"{setup.QWEN4_ENGINE_COMMIT}:{n}"), n)


class ThePatchApplier(unittest.TestCase):
    def tree(self, t: Path, data=b"a\nb\nc\nd\n") -> Path:
        f = t / "engine" / "src" / "poly" / "qwen4.cpp"
        f.parent.mkdir(parents=True)
        f.write_bytes(data)
        return t

    def test_forward_reverse_and_the_state(self):
        with tempfile.TemporaryDirectory() as t:
            tree = self.tree(Path(t))
            f = tree / "engine/src/poly/qwen4.cpp"
            self.assertEqual(setup.qwen4_tree_state(tree, FAKE_PATCH), "plain")
            self.assertTrue(setup.qwen4_apply_patch(tree, FAKE_PATCH))
            self.assertEqual(f.read_bytes(), b"a\nB\nc\nd\n")
            self.assertEqual(setup.qwen4_tree_state(tree, FAKE_PATCH), "patched")
            self.assertFalse(setup.qwen4_apply_patch(tree, FAKE_PATCH))            # twice: no
            self.assertEqual(f.read_bytes(), b"a\nB\nc\nd\n")                      # and nothing written
            f.write_bytes(b"x\ny\n")
            self.assertEqual(setup.qwen4_tree_state(tree, FAKE_PATCH), "other")

    def test_a_file_with_crlf_keeps_them_and_a_missing_file_is_not_a_fit(self):
        with tempfile.TemporaryDirectory() as t:
            tree = self.tree(Path(t), b"a\r\nb\r\nc\r\nd\r\n")
            self.assertTrue(setup.qwen4_apply_patch(tree, FAKE_PATCH))
            self.assertEqual((tree / "engine/src/poly/qwen4.cpp").read_bytes(), b"a\r\nB\r\nc\r\nd\r\n")
        with tempfile.TemporaryDirectory() as t:
            self.assertFalse(setup.qwen4_apply_patch(Path(t), FAKE_PATCH))

    def test_a_new_file_is_made_and_taken_out_only_where_it_is_the_patches(self):
        new = ("diff --git a/engine/n.cpp b/engine/n.cpp\nnew file mode 100644\nindex 0000000..1111111\n--- /dev/null\n"
               "+++ b/engine/n.cpp\n@@ -0,0 +1,2 @@\n+one\n+two\n")
        both = FAKE_PATCH + new
        with tempfile.TemporaryDirectory() as t:
            tree = ThePatchApplier.tree(self, Path(t))
            f = tree / "engine" / "n.cpp"
            self.assertEqual(setup.qwen4_tree_state(tree, both), "plain")
            self.assertTrue(setup.qwen4_apply_patch(tree, both))
            self.assertEqual(f.read_bytes(), b"one\ntwo\n")
            self.assertEqual(setup.qwen4_tree_state(tree, both), "patched")
            self.assertTrue(setup.qwen4_apply_patch(tree, both, reverse=True))
            self.assertFalse(f.exists())
            self.assertEqual((tree / "engine/src/poly/qwen4.cpp").read_bytes(), b"a\nb\nc\nd\n")
            f.write_bytes(b"mine\n")                                          # a file of that name already there
            self.assertFalse(setup.qwen4_apply_patch(tree, both))
            self.assertEqual(f.read_bytes(), b"mine\n")
            self.assertEqual((tree / "engine/src/poly/qwen4.cpp").read_bytes(), b"a\nb\nc\nd\n")   # nothing written
            self.assertEqual(setup.qwen4_tree_state(tree, both), "other")

    def test_a_diff_that_deletes_or_renames_is_refused(self):
        for head in ("deleted file mode 100644", "rename from x"):
            with self.assertRaises(ValueError):
                setup.qwen4_patch_files(f"diff --git a/x b/x\n{head}\n--- a/x\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n")


class TheArchiveIsChecked(unittest.TestCase):
    def test_the_pinned_hash_is_what_setup_computes_for_the_pinned_commits_archive(self):
        """`git archive` of the pinned commit, zipped as GitHub's archive is (one top folder), passes
        unpack_qwen4_engine() with the pinned hash.  The hash of 2026-12-05 was taken over names with engine/ in
        front, which setup does not use, so every downloaded archive would have been refused.  Skipped where this
        checkout has not fetched the commit."""
        try:
            git("cat-file", "-e", setup.QWEN4_ENGINE_COMMIT, cwd=ROOT)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("the pinned commit is not in this checkout")
        with tempfile.TemporaryDirectory() as t:
            z = Path(t) / "a.zip"
            git("archive", "--format=zip", f"--prefix=PolyStrata-{setup.QWEN4_ENGINE_COMMIT}/", "-o", str(z),
                setup.QWEN4_ENGINE_COMMIT, "engine/", cwd=ROOT)
            dest = Path(t) / "src"
            setup.unpack_qwen4_engine(z, dest)
            self.assertTrue((dest / "engine" / "src" / "poly" / "qwen4.cpp").is_file())

    def test_the_hash_is_of_the_files_not_their_order_or_line_endings(self):
        files = engine_files()
        self.assertEqual(setup.qwen4_files_sha256(files), setup.qwen4_files_sha256(list(reversed(files))))
        crlf = [(r, d.replace(b"\n", b"\r\n")) for r, d in files]
        self.assertEqual(setup.qwen4_files_sha256(files), setup.qwen4_files_sha256(crlf))
        changed = [(r, d + b" ") if r.endswith("other.cpp") else (r, d) for r, d in files]
        self.assertNotEqual(setup.qwen4_files_sha256(files), setup.qwen4_files_sha256(changed))

    def test_the_engine_folder_alone_is_unpacked(self):
        with tempfile.TemporaryDirectory() as t:
            dest = Path(t) / "src"
            (dest / "engine").mkdir(parents=True)
            (dest / "engine" / "old.txt").write_text("old", encoding="utf-8")
            z = fake_archive(Path(t) / "a.zip")
            setup.unpack_qwen4_engine(z, dest, expect=setup.qwen4_files_sha256(engine_files()))
            self.assertEqual((dest / "engine/src/poly/qwen4.cpp").read_bytes(), b"a\nb\nc\nd\n")
            self.assertFalse((dest / "engine" / "old.txt").exists())
            self.assertFalse((dest / "README.md").exists())

    def test_another_archive_is_refused_before_anything_is_written(self):
        with tempfile.TemporaryDirectory() as t:
            dest = Path(t) / "src"
            z = fake_archive(Path(t) / "a.zip", {**PLAIN, "engine/src/poly/other.cpp": b"changed\n"})
            with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
                setup.unpack_qwen4_engine(z, dest, expect=setup.qwen4_files_sha256(engine_files()))
            self.assertIn("is not the pinned one", out.getvalue())
            self.assertFalse(dest.exists())
            self.assertFalse(z.exists())                                          # so a rerun downloads it again
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / "b.zip"
            bad.write_bytes(b"not a zip")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                setup.unpack_qwen4_engine(bad, Path(t) / "src")


class TheBuild(unittest.TestCase):
    """build_qwen4_engine() with a fake archive, a fake patch and a fake CMake, in a temporary folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        (self.t / "patches").mkdir()
        self.patch = self.t / "patches" / "fake.patch"
        self.patch.write_bytes(FAKE_PATCH.encode())
        self.zip = fake_archive(self.t / "up.zip")
        self.downloads, self.builds = [], []

        def fake_download(url, dst, what=None):
            self.downloads.append(url)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(self.zip.read_bytes())

        def fake_cmake(src, bdir, target, defs, vcvars, bat):
            self.builds.append((Path(src), Path(bdir), target, defs))
            Path(bdir).mkdir(parents=True, exist_ok=True)
            (Path(bdir) / setup.POLY_EXE).write_bytes(b"engine")

        self.patches = [
            mock.patch.object(setup, "ROOT", self.t),
            mock.patch.object(setup, "QWEN4_ENGINE_PATCHES", (str(self.patch),)),
            mock.patch.object(setup, "QWEN4_ENGINE_PATCH", str(self.patch)),
            mock.patch.object(setup, "QWEN4_ENGINE_FILES_SHA256", setup.qwen4_files_sha256(engine_files())),
            mock.patch.object(setup, "QWEN4_ENGINE_PATCH_SHA256", hashlib.sha256(FAKE_PATCH.encode()).hexdigest()),
            mock.patch.object(setup, "download", fake_download),
            mock.patch.object(setup, "install_build_tools", lambda gpu, yes: (str(self.t / "cuda/bin/nvcc.exe"), "vc")),
            mock.patch.object(setup, "cmake_build", fake_cmake),
            mock.patch.object(setup, "cuda_lib_dirs", lambda tk=13: ["/pip/cuda"]),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.gpu = {"arch": "86", "archs": [86]}

    def build(self, **k):
        return quiet(setup.build_qwen4_engine, self.gpu, True, **k)

    def test_downloads_checks_patches_builds_and_stamps_it(self):
        eng, out = self.build()
        self.assertEqual(eng, self.t / "engine-poly-qwen4")
        self.assertEqual(self.downloads, [f"{setup.QWEN4_ENGINE_REPO}/archive/{setup.QWEN4_ENGINE_COMMIT}.zip"])
        src, bdir, target, defs = self.builds[0]
        self.assertEqual((src, bdir, target), (self.t / "qwen4-engine-src" / "engine", self.t / "build-poly-qwen4",
                                               "strata-poly"))
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", defs)
        self.assertEqual((src / "src/poly/qwen4.cpp").read_bytes(), b"a\nB\nc\nd\n")        # patched
        self.assertTrue((eng / setup.POLY_EXE).is_file())
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["upstream"], meta["patch_sha256"], meta["archs"], meta["families"]),
                         (setup.QWEN4_ENGINE_COMMIT, setup.QWEN4_ENGINE_PATCH_SHA256, [86], ["qwen4exp"]))
        self.assertTrue(meta["cuda_dirs"])
        self.assertFalse((self.t / "engine-poly").exists())                   # Qwen3.6's and Ornith's: not touched
        self.assertFalse((self.t / "build-poly").exists())

    def test_a_second_run_downloads_and_builds_nothing(self):
        self.build()
        self.downloads.clear()
        self.builds.clear()
        _eng, out = self.build()
        self.assertEqual((self.downloads, self.builds), ([], []))
        self.assertIn("already built", out)

    def test_another_card_builds_again_from_the_tree_it_has(self):
        self.build()
        self.downloads.clear()
        self.gpu = {"arch": "120", "archs": [120]}
        self.build()
        self.assertEqual(self.downloads, [])                                    # the unpacked tree is kept
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;120", self.builds[-1][3])

    def test_an_archive_that_is_not_the_pinned_one_builds_nothing(self):
        self.zip = fake_archive(self.t / "up.zip", {**PLAIN, "engine/CMakeLists.txt": b"project(evil)\n"})
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            setup.build_qwen4_engine(self.gpu, True)
        self.assertEqual(self.builds, [])
        self.assertFalse((self.t / "engine-poly-qwen4" / setup.POLY_EXE).exists())

    def test_a_patch_that_is_not_the_pinned_one_stops_before_the_download(self):
        self.patch.write_bytes((FAKE_PATCH + " \n").encode())
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            setup.build_qwen4_engine(self.gpu, True)
        self.assertEqual((self.downloads, self.builds), ([], []))
        self.assertIn("is not the patch this setup was written for", out.getvalue())

    def test_a_tree_of_your_own_is_built_as_it_is_with_no_download_and_no_patch_where_it_has_ours(self):
        for name, content, said in (("patched", b"a\nB\nc\nd\n", "with FastStrata's patch"),
                                    ("plain", b"a\nb\nc\nd\n", "without FastStrata's patch")):
            with self.subTest(name):
                tree = self.t / f"mine-{name}"
                (tree / "engine/src/poly").mkdir(parents=True)
                (tree / "engine/CMakeLists.txt").write_bytes(b"project(x)\n")
                (tree / "engine/src/poly/qwen4.cpp").write_bytes(content)
                self.builds.clear()
                eng, out = self.build(src=tree)
                self.assertEqual(self.downloads, [])
                self.assertEqual(self.builds[0][0], tree / "engine")
                self.assertEqual((tree / "engine/src/poly/qwen4.cpp").read_bytes(), content)    # not touched
                self.assertIn(said, out)
                meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
                self.assertEqual((meta["upstream"], meta["tree"]), ("local tree", str(tree)))
                self.assertFalse((self.t / "qwen4-engine-src").exists())

    def test_the_engine_folder_itself_is_taken_for_the_tree_and_a_wrong_one_is_refused(self):
        tree = self.t / "mine"
        (tree / "engine/src/poly").mkdir(parents=True)
        (tree / "engine/CMakeLists.txt").write_bytes(b"project(x)\n")
        (tree / "engine/src/poly/qwen4.cpp").write_bytes(b"a\nB\nc\nd\n")
        self.build(src=tree / "engine")
        self.assertEqual(self.builds[-1][0], tree / "engine")
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            setup.build_qwen4_engine(self.gpu, True, src=self.t / "nothing")
        self.assertIn("no engine/CMakeLists.txt", out.getvalue())

    def test_the_option_is_in_the_command_line(self):
        with mock.patch.object(sys, "argv", ["setup.py", "--help"]), contextlib.redirect_stdout(io.StringIO()) as out, \
                self.assertRaises(SystemExit):
            setup.main()
        self.assertIn("--qwen4-engine-src", out.getvalue())


class TheRunConfig(unittest.TestCase):
    """Qwen4's run config, written by setup.main() on fake machines: its own engine's options, none of ours."""

    def install(self, machine, argv=("--model", "UD-Q4_K_XL", "--yes"), **k):
        m = multi.Machine(machine)            # its build_qwen4_engine is a stand-in that writes a BUILD.json
        self.addCleanup(m.close)
        code, out = m.run(list(argv), **k)
        self.assertEqual(code, 0, out)
        return m, m.config(Q4X), out

    def check(self, cfg, m, ctx):
        args = cfg["args"]
        flags = {x for x in args if x.startswith("--")}
        self.assertEqual(cfg["exe"], str(m.t / setup.QWEN4_ENGINE_DIR / setup.POLY_EXE))
        self.assertEqual(cfg["lib_dirs"], ["/cuda/bin"])
        self.assertEqual(flags - UPSTREAM_FLAGS, set(), flags)               # upstream's options only
        for ours in OURS_ONLY:
            self.assertNotIn(ours, args, ours)
        self.assertEqual(multi.arg(cfg, "--kv"), "q8_0")
        self.assertEqual(multi.arg(cfg, "--prompt-batch"), "512")
        self.assertEqual(multi.arg(cfg, "--max-context"), str(ctx))
        self.assertEqual(multi.arg(cfg, "--kv-resident"), "65536" if ctx > setup.QWEN4_RESIDENT_ABOVE else None)
        self.assertIn("--expert-profile", args)
        self.assertNotIn("vision", cfg)

    def test_the_6_gb_laptop_with_64_gb(self):
        m, cfg, out = self.install(multi.LAPTOP)
        self.check(cfg, m, 147456)                                            # the context that was measured
        self.assertEqual(multi.arg(cfg, "--threads"), "8")                    # one a core of 8 cores, 16 threads
        self.assertEqual(multi.arg(cfg, "--conversation-cache-mib"), "8192")      # 60 GB: 12 GiB would push the experts out
        self.assertNotIn("--conversation-cache-slots", cfg["args"])
        self.assertEqual([int(x) for x in m.qwen4[0]], [86])
        self.assertIsNone(m.qwen4[1])
        self.assertIn("measured on a 6 GB card", out)
        self.assertNotIn("Compiling the strata-poly engine", out)
        self.assertEqual(m.built, [])                                         # strata-poly of this tree: not built for it

    def test_the_6_gb_laptop_with_32_gb_when_the_user_insists(self):
        """32 GB is too little by setup's estimate (it offers 16K, the first of its list); with the context asked for,
        the config is the same one."""
        m, cfg, out = self.install(dict(multi.LAPTOP, ram=31.7), ("--model", "UD-Q4_K_XL", "--yes"))
        self.check(cfg, m, 16384)
        m, cfg, out = self.install(dict(multi.LAPTOP, ram=31.7),
                                   ("--model", "UD-Q4_K_XL", "--context", "147456", "--yes"))
        self.check(cfg, m, 147456)
        self.assertNotIn("--conversation-cache-slots", cfg["args"])           # 8 slots want the RAM beside the model

    def test_an_8_gb_card(self):
        m, cfg, out = self.install(CARD8, ("--model", "UD-Q4_K_XL", "--yes"))
        self.check(cfg, m, 131072)                                            # estimated: 147456 less 10%, to 8K
        self.assertIn("estimated", out)

    def test_a_12_gb_card_and_with_much_ram_the_slots(self):
        m, cfg, _out = self.install(RAM12, ("--model", "UD-Q4_K_XL", "--yes"))
        self.check(cfg, m, 131072)
        m, cfg, _out = self.install(BIG, ("--model", "UD-Q4_K_XL", "--yes"))
        self.check(cfg, m, 131072)
        self.assertEqual(multi.arg(cfg, "--conversation-cache-mib"), "12288")
        self.assertEqual(multi.arg(cfg, "--conversation-cache-slots"), "8")

    def test_a_short_context_keeps_the_whole_cache_on_the_card(self):
        m, cfg, _out = self.install(multi.LAPTOP, ("--model", "UD-Q4_K_XL", "--context", "32768", "--yes"))
        self.check(cfg, m, 32768)
        self.assertNotIn("--kv-resident", cfg["args"])

    def test_the_context_is_never_more_than_was_measured_by_default(self):
        for machine in (multi.LAPTOP, CARD8, RAM12, BIG):
            self.assertLessEqual(setup.faststrata_fit("qwen4", "UD-Q4_K_XL", 63.7, machine["cards"][0][1] / 1024)[0],
                                 setup.QWEN4_CONTEXT_MAX)
        self.assertEqual(setup.QWEN4_CONTEXT_MAX, 147456)

    def test_speedups_off_leaves_the_threads_and_the_slots_out_and_the_cache_in(self):
        m, cfg, _out = self.install(multi.LAPTOP, ("--model", "UD-Q4_K_XL", "--speedups", "off", "--yes"))
        self.check(cfg, m, 147456)
        self.assertNotIn("--threads", cfg["args"])
        self.assertNotIn("--conversation-cache-slots", cfg["args"])

    def test_the_disk_where_the_engine_has_it_speedups_are_on_and_the_disk_has_room(self):
        has = mock.patch.object(setup, "poly_engine_flags",
                                lambda exe: {"--conversation-disk"} if setup.QWEN4_ENGINE_DIR in str(exe) else set())
        details = ("--model", "UD-Q4_K_XL", "--details", "--yes")              # the options' lines are details
        with has:
            m, cfg, out = self.install(multi.LAPTOP, details)
        folder = multi.arg(cfg, "--conversation-disk")
        self.assertIsNotNone(folder, out)
        self.assertEqual(Path(folder).name, "conversations")
        self.assertEqual(multi.arg(cfg, "--conversation-disk-mib"), str(setup.POLY_CONV_DISK_MIB))
        self.assertIn("step 22", out)
        with has, mock.patch.object(setup, "POLY_CONV_DISK_MIN_FREE_GB", 600):   # the fake disk has 500 GB free
            m, cfg, out = self.install(multi.LAPTOP, details)
        self.assertNotIn("--conversation-disk", cfg["args"])
        self.assertIn("--conversation-disk left out: the data folder's disk has 500 GB free, and it wants 600", out)
        with has:
            m, cfg, out = self.install(multi.LAPTOP, ("--model", "UD-Q4_K_XL", "--speedups", "off", "--yes"))
        self.assertNotIn("--conversation-disk", cfg["args"])
        m, cfg, out = self.install(multi.LAPTOP, details)                      # an engine without it
        self.assertNotIn("--conversation-disk", cfg["args"])
        self.assertIn("--conversation-disk left out: the engine built has not got it", out)

    def test_qwen36_and_ornith_stay_on_strata_poly(self):
        m = multi.Machine(multi.LAPTOP)
        self.addCleanup(m.close)
        with mock.patch.object(setup, "build_qwen4_engine", side_effect=AssertionError("Qwen4's engine")):
            code, out = m.run(["--family", "qwen36", "--yes"])
        self.assertEqual(code, 0, out)
        cfg = m.config(multi.Q4)
        self.assertEqual(Path(cfg["exe"]).parent, m.t / setup.ENGINE_POLY_DIR)
        self.assertIn("--kv-q8", cfg["args"])
        self.assertFalse((m.t / setup.QWEN4_ENGINE_DIR).exists())

    def test_the_flags_are_upstreams_own_where_its_binary_is_here(self):
        """Every option the config uses is in the usage text of upstream's build (the worktree's build-fs), and
        of ours only --conversation-disk, which the second patch adds."""
        exe = WORKTREE / "engine" / "build-fs" / setup.POLY_EXE
        if not exe.is_file():
            self.skipTest("no build of upstream's engine here")
        data = exe.read_bytes()
        for flag in sorted(UPSTREAM_FLAGS - {"--model"}):
            self.assertIsNotNone(re.search(re.escape(flag.encode()) + rb"(?![A-Za-z0-9_-])", data), flag)
        for flag in ("--kv-q8", "--kv-q4", "--attn-split", "--graph-experts", "--elastic-prefill", "--suffix-drafts",
                     "--cpu-multi", "--kv-stream"):
            self.assertIsNone(re.search(re.escape(flag.encode()) + rb"(?![A-Za-z0-9_-])", data), flag)
        self.assertIn("--conversation-disk", setup.poly_engine_flags(exe))


class ThePresetAndItsOptions(unittest.TestCase):
    KEY = ("qwen4", "UD-Q4_K_XL")

    def test_setup_gives_it_none_of_ours(self):
        fam = setup.FAMILIES["qwen4"]
        d = fam["models"]["UD-Q4_K_XL"]
        self.assertEqual(fam["own_engine"], "qwen4")
        items, notes = setup.poly_speedups("qwen4", "on", d, {"arch": "86", "archs": [86], "vram_gb": 6.0}, False, [],
                                           63.7, 42, True, (8, 16), None, ("q8", 512), 12288, None)
        self.assertEqual(items, [])
        self.assertTrue(notes)
        self.assertEqual(setup.poly_kv_plan(fam, d, 147456, 6.0), ("q8", 512, True))
        self.assertEqual(setup.poly_kv_plan(setup.FAMILIES["qwen36"], setup.FAMILIES["qwen36"]["models"]["UD-Q4_K_M"],
                                            147456, 6.0)[0], "q8")            # the others' plan is the old one

    def test_the_numbers_are_the_measured_ones(self):
        pr = setup.FASTSTRATA_PRESETS[self.KEY]
        self.assertEqual((pr["tok_s_37k"], pr["on_6gb"], pr["pick"]), (36.4, 147456, False))
        self.assertTrue(setup.FAMILIES["qwen4"]["models"]["UD-Q4_K_XL"]["measured"])
        self.assertEqual(setup.faststrata_fit_info("qwen4", "UD-Q4_K_XL", 59.86, 6.0), (147456, "q8", "a 6 GB card"))
        self.assertEqual(setup.faststrata_fit_info("qwen4", "UD-Q4_K_XL", 63.7, 12.0), (131072, "q8", ""))
        self.assertEqual(setup.faststrata_fit_info("qwen4", "UD-Q4_K_XL", 31.7, 6.0), (0, "", ""))
        self.assertEqual(setup.faststrata_fit_info("qwen4", "UD-Q4_K_XL", 63.7, 4.0), (0, "", ""))
        self.assertNotEqual(setup.faststrata_pick(63.7, 12.0), self.KEY)      # never the one setup picks
        self.assertIn("measured on its own engine", setup.preset_note(setup.FAMILIES["qwen4"]["models"]["UD-Q4_K_XL"]))

    def test_the_threshold_is_where_the_measurements_put_it(self):
        self.assertEqual(setup.QWEN4_RESIDENT, 65536)              # wp18_ring.sh: faster than 32768 up to 65K
        self.assertGreaterEqual(setup.QWEN4_RESIDENT_ABOVE, 32768)
        self.assertLess(setup.QWEN4_RESIDENT_ABOVE, setup.QWEN4_CONTEXT_MAX)

    def test_the_gateway_entry_is_as_it_was(self):
        self.assertEqual(setup.GATEWAY_MODELS[self.KEY], ("qwen4-35b-a3b", "Qwen4 35B-A3B", 16384))
        self.assertEqual(setup.GATEWAY_FAMILY[self.KEY], ("qwen4", {}))


if __name__ == "__main__":
    unittest.main()
