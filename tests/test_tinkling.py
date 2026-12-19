"""Unit tests for tinkling.py. No GPU, network or model file needed: nvidia-smi is mocked and downloads come from a
small local HTTP server. Run: python -m unittest discover -s tests -v"""
import contextlib
import hashlib
import http.server
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tinkling as T  # noqa: E402

SMI = """0, GPU-aaaa-0000, NVIDIA GeForce RTX 5060 Ti, 16311, 1700, 12.0, 580.82
1, GPU-bbbb-1111, NVIDIA GeForce RTX 4070, 12282, 11900, 8.9, 580.82
2, GPU-cccc-2222, NVIDIA GeForce RTX 5060 Ti, 16311, 16000, 12.0, 580.82
"""


def gpu(i, free_gib, cc=8.9, total_gib=None, name="Test GPU"):
    return T.GPU(i, f"GPU-{i:04d}", name, (total_gib or free_gib) * 1024, free_gib * 1024, cc)


def hw(gpus, ram_gib=64, cores=16, system="Linux", machine="x86_64"):
    return T.Hardware(system, machine, gpus, ram_gib * T.GIB, ram_gib * T.GIB, "Test CPU", cores)


class Files:
    """Serve a dict of path -> bytes over HTTP with Range support."""

    def __init__(self, files, honour_range=True):
        self.files, self.honour_range, self.requests = files, honour_range, []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests.append((self.path, self.headers.get("Range"), self.headers.get("Authorization")))
                data = outer.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                if callable(data):
                    data = data(self)
                    if data is None:
                        return
                rng = self.headers.get("Range")
                if rng and outer.honour_range:
                    start = int(rng.split("=")[1].split("-")[0])
                    if start >= len(data):
                        self.send_response(416)
                        self.end_headers()
                        return
                    body = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    body = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


def wr(path, data):
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def rd(path, mode="r"):
    with open(path, mode) as f:
        return f.read()


def rdj(path):
    return json.loads(rd(path))


def sha(b):
    return hashlib.sha256(b).hexdigest()


class TmpHome(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = self.tmp.name
        p = mock.patch.dict(os.environ, {"TINKLING_HOME": os.path.join(self.home, "data")})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)


# ------------------------------------------------------------------------------------------------ hardware

class TestHardware(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        g = T.parse_nvidia_smi(SMI)
        self.assertEqual([x.index for x in g], [0, 1, 2])
        self.assertEqual(g[1].name, "NVIDIA GeForce RTX 4070")
        self.assertAlmostEqual(g[2].free_gib, 15.625)
        self.assertEqual(g[0].cc, 12.0)

    def test_parse_ignores_junk(self):
        self.assertEqual(T.parse_nvidia_smi("No devices were found\n"), [])

    def test_detect_nvidia_mocked(self):
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, SMI, ""))
        with mock.patch.object(T.shutil, "which", return_value="/usr/bin/nvidia-smi"):
            g = T.detect_nvidia(run)
        self.assertEqual(len(g), 3)
        self.assertIn("--format=csv,noheader,nounits", run.call_args[0][0])

    def test_detect_nvidia_missing_or_failing(self):
        with mock.patch.object(T.shutil, "which", return_value=None), mock.patch.object(T.sys, "platform", "linux"):
            self.assertEqual(T.detect_nvidia(mock.Mock()), [])
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 9, "", "NVIDIA-SMI has failed"))
        with mock.patch.object(T.shutil, "which", return_value="/x/nvidia-smi"):
            self.assertEqual(T.detect_nvidia(run), [])

    def test_cuda_visible_devices_index_uuid_and_empty(self):
        g = T.parse_nvidia_smi(SMI)
        self.assertEqual([x.index for x in T.select_gpus(g, "2")], [2])
        self.assertEqual([x.index for x in T.select_gpus(g, "GPU-bbbb-1111,2")], [1, 2])
        self.assertEqual([x.index for x in T.select_gpus(g, "GPU-cccc")], [2])  # UUID prefix
        self.assertEqual(T.select_gpus(g, ""), [])
        self.assertEqual(T.select_gpus(g, "-1"), [])
        self.assertEqual(len(T.select_gpus(g, None)), 3)

    def test_gpu_flag_within_visible(self):
        g = T.parse_nvidia_smi(SMI)
        self.assertEqual([x.index for x in T.select_gpus(g, None, "1")], [1])
        self.assertEqual(T.select_gpus(g, None, "none"), [])
        with self.assertRaises(T.LauncherError):
            T.select_gpus(g, "2", "0")  # GPU 0 hidden by CUDA_VISIBLE_DEVICES
        with self.assertRaises(T.LauncherError):
            T.select_gpus(g, None, "7")

    def test_detect_hardware_honours_env(self):
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, SMI, ""))
        with mock.patch.object(T.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(T.platform, "system", return_value="Linux"), \
                mock.patch.object(T.platform, "machine", return_value="x86_64"), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}):
            h = T.detect_hardware(None, run)
        self.assertEqual([x.index for x in h.gpus], [2])
        self.assertEqual(h.backend(), "cuda")

    def test_ram_and_cpu_do_not_crash(self):
        total, avail = T.detect_ram()
        self.assertGreaterEqual(total, avail)
        name, cores = T.detect_cpu()
        self.assertGreaterEqual(cores, 1)

    def test_default_threads(self):
        self.assertEqual(T.default_threads(32), 16)
        self.assertEqual(T.default_threads(28), 14)
        self.assertEqual(T.default_threads(1), 1)


# ------------------------------------------------------------------------------------------------ memory model

class TestPlacement(unittest.TestCase):
    def test_vram_model_matches_measurements(self):
        # peak MiB with the context 94% full, RTX 5060 Ti, the launcher's settings, text only (18 Dec 2026)
        for (c, ub), mib in {(8192, 512): 8259, (32768, 512): 9603, (65536, 512): 11333, (98304, 512): 13057,
                             (131072, 512): 15261, (131072, 256): 12973}.items():
            self.assertAlmostEqual(T.vram_full_gib(c, False, ub) * 1024, mib, delta=1)
        self.assertAlmostEqual(T.vram_full_gib(32768, False, 256), T.vram_full_gib(32768, False, 512))  # no gain
        self.assertLess(T.vram_full_gib(98304, False, 256), T.vram_full_gib(98304, False, 512))
        self.assertLess(T.vram_full_gib(4096, False), T.vram_full_gib(8192, False))  # extrapolates
        self.assertAlmostEqual(T.vram_full_gib(32768, True) - T.vram_full_gib(32768, False), T.VISION_GIB)
        self.assertAlmostEqual((T.vram_full_gib(131072, True) - T.vram_full_gib(131072, False)) * 1024, 434, delta=5)

    def test_smaller_batch_before_split(self):
        # 128K text peaks at ~14.9 GiB at -ub 512 and ~12.7 GiB at -ub 256
        p = T.plan_placement(hw([gpu(1, 13.5, cc=8.9), gpu(0, 13.5, cc=8.9)]), 131072, False)
        self.assertEqual((p.kind, p.ub), ("gpu", 256))
        a = T.server_args(p, 131072, False, "local", 8080, "m.gguf", None)
        self.assertEqual(a[a.index("-ub") + 1], "256")
        self.assertNotIn("-ub", T.server_args(T.Plan("gpu", [gpu(0, 15)]), 8192, False, "local", 8080, "m", None))

    def test_ram_layer_speeds_match_measured(self):
        # measured on an RTX 4070 + Ryzen 9 9950X: 5 layers 38, 12 layers 20, 24 layers 8 tok/s
        self.assertAlmostEqual(T.ram_layers_toks(0), 89, delta=1)
        self.assertAlmostEqual(T.ram_layers_toks(5), 38, delta=3)
        self.assertAlmostEqual(T.ram_layers_toks(12), 20, delta=2)
        self.assertAlmostEqual(T.ram_layers_toks(24), 8, delta=1)

    def test_one_gpu_when_it_fits_newest_first(self):
        h = hw([gpu(0, 15, cc=8.9), gpu(1, 15, cc=12.0)])
        p = T.plan_placement(h, 32768, True)
        self.assertEqual(p.kind, "gpu")
        self.assertEqual(p.gpus[0].index, 1)
        self.assertAlmostEqual(p.toks, T.GPU_TOKS)

    def test_skips_card_that_is_full(self):
        h = hw([gpu(0, 2, cc=12.0), gpu(1, 11.5, cc=8.9)])
        p = T.plan_placement(h, 32768, False)
        self.assertEqual((p.kind, p.gpus[0].index), ("gpu", 1))

    def test_split_before_ram(self):
        h = hw([gpu(0, 6), gpu(1, 6)])
        p = T.plan_placement(h, 32768, False)
        self.assertEqual(p.kind, "split")
        self.assertEqual(len(p.gpus), 2)
        self.assertEqual(p.tensor_split, [50, 50])
        self.assertFalse(p.measured)

    def test_ram_experts_non_loop_first(self):
        h = hw([gpu(0, 8.0)])  # 8 GiB free
        p = T.plan_placement(h, 32768, False)
        self.assertEqual((p.kind, p.kv, p.ub), ("ram", "q8", 256))
        self.assertTrue(9 <= p.ram_layers <= 12, p.ram_layers)
        self.assertLessEqual(p.vram_gib, 8.0 - T.SAFETY_GIB)
        a = T.server_args(p, 32768, False, "local", 8080, "m.gguf", None, cores=16)
        ot = a[a.index("-ot") + 1]
        self.assertTrue(ot.startswith(r"blk\.(0|"), ot)
        self.assertNotIn("--no-op-offload", a)  # op offload on: prompts are read on the GPU
        self.assertEqual(a[a.index("-ub") + 1], "256")
        self.assertEqual(a[a.index("-ctk") + 1], "q8_0")
        self.assertEqual(a[a.index("-t") + 1], "8")
        self.assertEqual(T.server_env(p, None, {})["GGML_CUDA_DISABLE_GRAPHS"], "1")

    def test_ram_vram_model_matches_measurements(self):
        # peak MiB after a 55-61K-token prompt at 64K, op offload on, RTX 4070 (18 Dec 2026)
        for vision, n, kv, ub, mib in ((False, 18, "q8", 256, 7384), (False, 18, "q4", 256, 6752),
                                       (False, 15, "q4", 256, 7376), (True, 16, "q4", 256, 7502),
                                       (True, 19, "q4", 256, 7158)):
            self.assertAlmostEqual(T.vram_ram_gib(65536, vision, n, kv, ub) * 1024, mib, delta=45)
        # after loading + 280 MiB: 32K q8_0 text 15 layers, 64K q4_0 text -ub 128 17 layers
        self.assertAlmostEqual(T.vram_ram_gib(32768, False, 15) * 1024, 6556 + 280, delta=20)
        self.assertAlmostEqual(T.vram_ram_gib(65536, False, 17, "q4", 128) * 1024, 6040 + 280, delta=20)
        # more than 17 layers saves nothing with op offload
        self.assertEqual(T.vram_ram_gib(65536, False, 24), T.vram_ram_gib(65536, False, 17))
        self.assertAlmostEqual(T.kv_saving_gib(32768, "q4"), T.kv_saving_gib(65536, "q4") / 2)
        self.assertEqual(T.kv_saving_gib(65536, "q8"), 0)
        self.assertEqual(T.ram_weights_mib(24), sum(T.EXPERT_LAYER_MIB.values()))

    def plan8(self, ctx, vision, free_gib=7.4, kv="auto"):
        return T.plan_placement(hw([gpu(0, free_gib, total_gib=8188 / 1024)]), ctx, vision, kv=kv)

    def test_8gb_card(self):
        for free in (7.3, 7.4, 7.6):
            for vision in (True, False):
                for ctx in (32768, 65536):
                    p = self.plan8(ctx, vision, free)
                    self.assertEqual((p.kind, p.op_offload), ("ram", True), (free, vision, ctx))
                    self.assertLessEqual(p.vram_gib, free - T.SAFETY_GIB)
                    self.assertLessEqual(p.ram_layers, T.RAM_OP_MAX_LAYERS)
                    self.assertIn(p.ub, (256, 128))
                    self.assertFalse(p.note)
                    if ctx == 32768:
                        self.assertEqual((p.kv, p.ub), ("q8", 256))
        got = [(p.ram_layers, p.kv, p.ub) for p in (self.plan8(32768, True), self.plan8(32768, False),
                                                    self.plan8(65536, True), self.plan8(65536, False))]
        self.assertEqual(got, [(16, "q8", 256), (15, "q8", 256), (16, "q4", 128), (17, "q4", 256)])
        a = T.server_args(self.plan8(65536, True), 65536, True, "local", 8080, "m.gguf", "mm.gguf", cores=16)
        self.assertEqual((a[a.index("-ctk") + 1], a[a.index("-ctv") + 1], a[a.index("-ub") + 1]),
                         ("q4_0", "q4_0", "128"))
        self.assertNotIn("--no-op-offload", a)
        self.assertIn("q4_0 KV", self.plan8(65536, True).describe())
        # agents get 64K on an 8 GB card
        self.assertEqual(T.recommend_context(hw([gpu(0, 7.4, total_gib=8)]), True), 65536)
        self.assertEqual(T.recommend_context(hw([gpu(0, 7.4, total_gib=8)]), False), 65536)

    def test_kv_flag(self):
        p = self.plan8(65536, False, kv="q8")
        self.assertEqual((p.kind, p.kv, p.ub), ("ram", "q8", 128))
        p = self.plan8(65536, True, kv="q8")  # q8_0 with images does not fit fast: slow --no-op-offload plan
        self.assertEqual((p.kind, p.kv, p.op_offload), ("ram", "q8", False))
        self.assertIn("slowly", p.note)
        self.assertIn("--no-op-offload", T.server_args(p, 65536, True, "local", 8080, "m", "mm", cores=16))
        p = self.plan8(32768, False, kv="q4")
        self.assertEqual((p.kind, p.kv), ("ram", "q4"))
        self.assertLess(p.ram_layers, self.plan8(32768, False).ram_layers)
        # forcing q4 also applies to a whole-GPU plan, and lowers its estimate
        p = T.plan_placement(hw([gpu(0, 15.5)]), 65536, True, kv="q4")
        self.assertEqual((p.kind, p.kv), ("gpu", "q4"))
        self.assertLess(p.vram_gib, T.vram_full_gib(65536, True))

    def test_6gb_card(self):
        h = hw([gpu(0, 5.5, total_gib=6)])
        for vision in (True, False):
            p = T.plan_placement(h, 32768, vision)  # fast plans need more than 5 GiB: --no-op-offload as before
            self.assertEqual((p.kind, p.op_offload), ("ram", False))
            self.assertLessEqual(p.vram_gib, 5.5 - T.SAFETY_GIB)
            self.assertIn("slowly", p.note)
            self.assertEqual(T.plan_placement(h, 65536, vision).kind, "cpu")
            self.assertEqual(T.recommend_context(h, vision), 32768)

    def test_12_and_16gb_unchanged(self):
        for free, vision, ub in ((11.6, True, 256), (11.6, False, 512), (15.5, True, 512), (15.5, False, 512)):
            p = T.plan_placement(hw([gpu(0, free)]), 65536, vision)
            self.assertEqual((p.kind, p.ub, p.kv), ("gpu", ub, "q8"), (free, vision))
            a = T.server_args(p, 65536, vision, "local", 8080, "m.gguf", "mm.gguf")
            self.assertEqual(a[a.index("-ctk") + 1], "q8_0")
            self.assertNotIn("-ot", a)
        self.assertEqual(T.recommend_context(hw([gpu(0, 11.6)]), True), 32768)
        self.assertEqual(T.recommend_context(hw([gpu(0, 11.6)]), False), 65536)
        self.assertEqual(T.recommend_context(hw([gpu(0, 15.5)]), True), 65536)

    def test_ram_layers_match_run_script(self):
        p = T.Plan("ram", [gpu(0, 8)], ram_layers=12)
        a = T.server_args(p, 32768, False, "local", 8080, "m.gguf", None, threads=6)
        self.assertEqual(a[a.index("-ot") + 1], r"blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps\.weight=CPU")
        self.assertEqual(a[a.index("-t") + 1], "6")
        p.ram_layers = 13
        a = T.server_args(p, 32768, False, "local", 8080, "m.gguf", None, threads=6)
        self.assertIn("|23|6)", a[a.index("-ot") + 1])  # first loop layer only after all non-loop ones

    def test_cpu_when_no_gpu_or_too_small(self):
        self.assertEqual(T.plan_placement(hw([]), 32768, False).kind, "cpu")
        self.assertEqual(T.plan_placement(hw([gpu(0, 2)]), 32768, False).kind, "cpu")
        p = T.plan_placement(hw([], ram_gib=4), 32768, False)
        self.assertIn("RAM", p.note)

    def test_metal(self):
        h = hw([], ram_gib=32, system="Darwin", machine="arm64")
        p = T.plan_placement(h, 32768, True)
        self.assertEqual(p.kind, "metal")
        self.assertEqual(p.speed(), "speed not measured")
        a = T.server_args(p, 32768, True, "local", 8080, "m.gguf", "mm.gguf")
        self.assertIn("99", a)
        self.assertIn("--mmproj", a)
        note = T.plan_placement(hw([], ram_gib=8, system="Darwin", machine="arm64"), 131072, True).note
        self.assertIn("macOS lets the GPU use", note)

    def test_recommend_context(self):
        self.assertEqual(T.recommend_context(hw([gpu(0, 15.5)]), True), 65536)
        self.assertEqual(T.recommend_context(hw([gpu(0, 10.4)]), True), 32768)
        self.assertEqual(T.recommend_context(hw([]), True), 32768)

    def test_server_args_network_key_and_spec(self):
        p = T.Plan("gpu", [gpu(2, 15)])
        a = T.server_args(p, 65536, True, "network", 9000, "m.gguf", "mm.gguf", api_key="k1", spec=True)
        self.assertEqual(a[a.index("--host") + 1], "0.0.0.0")
        self.assertEqual(a[a.index("--api-key") + 1], "k1")
        self.assertEqual(a[a.index("-c") + 1], "65536")
        self.assertIn("ngram-mod", a)
        self.assertIn("--jinja", a)
        a = T.server_args(p, 8192, False, "local", 9000, "m.gguf", "mm.gguf", spec=False)
        self.assertNotIn("--mmproj", a)
        self.assertNotIn("--spec-type", a)
        self.assertEqual(a[a.index("--host") + 1], "127.0.0.1")

    def test_server_env(self):
        p = T.Plan("gpu", [T.GPU(2, "GPU-cccc", "x", 1, 1)])
        e = T.server_env(p, None, {})
        self.assertEqual(e, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "GPU-cccc"})
        self.assertEqual(T.server_env(T.Plan("cpu"), None, {})["CUDA_VISIBLE_DEVICES"], "")
        with mock.patch.object(T.sys, "platform", "linux"):
            e = T.server_env(T.Plan("cpu"), "/r", {"LD_LIBRARY_PATH": "/a"})
        self.assertEqual(e["LD_LIBRARY_PATH"], "/r" + os.pathsep + "/a")
        with mock.patch.object(T.sys, "platform", "win32"):
            e = T.server_env(T.Plan("cpu"), "C:\\r", {"PATH": "C:\\w"})
        self.assertTrue(e["PATH"].startswith("C:\\r"))

    def test_server_env_tight_fit_disables_cuda_graphs(self):
        g = T.GPU(0, "GPU-aaaa", "x", 1, 1)
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", T.server_env(T.Plan("gpu", [g]), None, {}))
        e = T.server_env(T.Plan("gpu", [g], ub=256), None, {})
        self.assertEqual(e["GGML_CUDA_DISABLE_GRAPHS"], "1")
        e = T.server_env(T.Plan("gpu", [g], ub=256), None, {"GGML_CUDA_DISABLE_GRAPHS": "0"})
        self.assertEqual(e["GGML_CUDA_DISABLE_GRAPHS"], "0")


# ------------------------------------------------------------------------------------------------ downloads

class TestDownload(TmpHome):
    def test_download_and_checksum(self):
        data = os.urandom(300_000)
        with Files({"/f.bin": data}) as s:
            dest = os.path.join(self.home, "f.bin")
            T.download(s.url + "/f.bin", dest, sha(data), len(data), progress=False)
        self.assertEqual(rd(dest, "rb"), data)
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_checksum_mismatch_deletes(self):
        data = b"x" * 1000
        with Files({"/f.bin": data}) as s:
            dest = os.path.join(self.home, "f.bin")
            with self.assertRaises(T.LauncherError) as cm:
                T.download(s.url + "/f.bin", dest, "0" * 64, len(data), progress=False)
        self.assertIn("SHA-256", str(cm.exception))
        self.assertFalse(os.path.exists(dest))
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_resume(self):
        data = os.urandom(200_000)
        dest = os.path.join(self.home, "f.bin")
        with open(dest + ".part", "wb") as f:
            f.write(data[:123_456])
        with Files({"/f.bin": data}) as s:
            T.download(s.url + "/f.bin", dest, sha(data), len(data), progress=False)
            self.assertEqual(s.requests[0][1], "bytes=123456-")
        self.assertEqual(rd(dest, "rb"), data)

    def test_resume_when_server_ignores_range(self):
        data = os.urandom(50_000)
        dest = os.path.join(self.home, "f.bin")
        with open(dest + ".part", "wb") as f:
            f.write(data[:1000])
        with Files({"/f.bin": data}, honour_range=False) as s:
            T.download(s.url + "/f.bin", dest, sha(data), len(data), progress=False)
        self.assertEqual(rd(dest, "rb"), data)

    def test_truncated_download_keeps_part(self):
        data = b"y" * 5000

        def short(handler):
            handler.send_response(200)
            handler.send_header("Content-Length", "100")
            handler.end_headers()
            handler.wfile.write(data[:100])
            return None
        with Files({"/f.bin": short}) as s:
            dest = os.path.join(self.home, "f.bin")
            with self.assertRaises(T.LauncherError) as cm:
                T.download(s.url + "/f.bin", dest, sha(data), len(data), progress=False)
        self.assertIn("resume", str(cm.exception))
        self.assertEqual(os.path.getsize(dest + ".part"), 100)

    def test_http_error(self):
        with Files({}) as s:
            with self.assertRaises(T.LauncherError):
                T.download(s.url + "/missing", os.path.join(self.home, "m"), None, None, progress=False)

    def test_parse_sha256sums(self):
        h = "a" * 64
        self.assertEqual(T.parse_sha256sums(f"{h}  x.tar.gz\n{h.upper()} *dir/y.zip\nbad line\n"),
                         {"x.tar.gz": h, "y.zip": h})

    def test_ensure_models_downloads_and_remembers(self):
        model, mm = os.urandom(4000), os.urandom(1000)
        files = {T.MODEL_FILE: (len(model), sha(model)), T.MMPROJ_FILE: (len(mm), sha(mm))}
        with Files({"/" + T.MODEL_FILE: model, "/" + T.MMPROJ_FILE: mm}) as s, \
                mock.patch.object(T, "HF_BASE", s.url), mock.patch.object(T, "FILES", files):
            cfg = {}
            d = os.path.join(self.home, "models")
            m, p = T.ensure_models(cfg, d, True, progress=False)
            self.assertEqual(rd(m, "rb"), model)
            self.assertEqual(rd(p, "rb"), mm)
            self.assertEqual(len(cfg["verified"]), 2)
            n = len(s.requests)
            T.ensure_models(cfg, d, True, progress=False)  # second run: no download, no re-hash
            self.assertEqual(len(s.requests), n)
            m2, p2 = T.ensure_models(cfg, d, False, progress=False)
            self.assertIsNone(p2)

    def test_existing_file_checked(self):
        data = os.urandom(3000)
        path = os.path.join(self.home, "local.gguf")
        wr(path, data)
        with mock.patch.object(T, "FILES", {T.MODEL_FILE: (len(data), sha(data)), T.MMPROJ_FILE: (1, "0" * 64)}):
            cfg = {}
            m, _ = T.ensure_models(cfg, self.home, False, model=path, progress=False)
            self.assertEqual(m, path)
        with mock.patch.object(T, "FILES", {T.MODEL_FILE: (len(data), "f" * 64)}):
            with self.assertRaises(T.LauncherError):
                T.ensure_models({}, self.home, False, model=path, progress=False)
        with mock.patch.object(T, "FILES", {T.MODEL_FILE: (len(data) + 1, sha(data))}):
            with self.assertRaises(T.LauncherError):
                T.ensure_models({}, self.home, False, model=path, progress=False)

    def test_disk_space_check(self):
        with self.assertRaises(T.LauncherError):
            T.check_disk(self.home, 1 << 62)


class TestRunner(TmpHome):
    def _tar(self, members):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for name, data in members.items():
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                ti.mode = 0o644
                t.addfile(ti, io.BytesIO(data))
        return buf.getvalue()

    def test_variants(self):
        self.assertEqual(T.runner_variant("Linux", "x86_64", "cuda"), "linux-x64-cuda")
        self.assertEqual(T.runner_variant("Linux", "x86_64", "cpu"), "linux-x64-cpu")
        self.assertEqual(T.runner_variant("Windows", "amd64", "cuda"), "windows-x64-cuda")
        self.assertEqual(T.runner_variant("Darwin", "arm64", "metal"), "macos-arm64-metal")
        for args in (("Darwin", "x86_64", "cpu"), ("Linux", "aarch64", "cpu"), ("FreeBSD", "amd64", "cpu")):
            with self.assertRaises(T.LauncherError):
                T.runner_variant(*args)
        self.assertTrue(T.runner_asset("windows-x64-cuda").endswith(".zip"))
        self.assertEqual(T.runner_asset("linux-x64-cuda"), f"tinkling-runner-{T.FORK_REF}-linux-x64-cuda.tar.gz")

    def test_download_runner_tar(self):
        asset = T.runner_asset("linux-x64-cpu")
        blob = self._tar({"tinkling-runner/llama-server": b"#!/bin/sh\necho hi\n",
                          "tinkling-runner/libggml.so": b"lib"})
        sums = f"{sha(blob)}  {asset}\n{'0' * 64}  other.zip\n".encode()
        exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        with Files({"/SHA256SUMS": sums, "/" + asset: blob}) as s, mock.patch.object(T, "RUNNER_BASE", s.url), \
                mock.patch.object(T.sys, "platform", "linux" if sys.platform != "win32" else "win32"):
            if sys.platform == "win32":
                self.skipTest("tar runner is for Linux")
            path = T.ensure_runner("linux-x64-cpu", progress=False)
            self.assertTrue(path.endswith(exe))
            self.assertTrue(os.access(path, os.X_OK))
            n = len(s.requests)
            self.assertEqual(T.ensure_runner("linux-x64-cpu", progress=False), path)  # cached
            self.assertEqual(len(s.requests), n)

    def test_download_runner_zip(self):
        asset = T.runner_asset("windows-x64-cuda")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("llama-server.exe", b"MZ")
            z.writestr("cudart64_12.dll", b"dll")
        blob = buf.getvalue()
        with Files({"/SHA256SUMS": f"{sha(blob)} *{asset}\n".encode(), "/" + asset: blob}) as s, \
                mock.patch.object(T, "RUNNER_BASE", s.url), mock.patch.object(T.sys, "platform", "win32"):
            path = T.ensure_runner("windows-x64-cuda", progress=False)
        self.assertTrue(path.endswith("llama-server.exe"))
        self.assertTrue(os.path.exists(os.path.join(os.path.dirname(path), "cudart64_12.dll")))

    def test_runner_bad_checksum_and_missing_asset(self):
        asset = T.runner_asset("linux-x64-cpu")
        blob = self._tar({"llama-server": b"x"})
        with Files({"/SHA256SUMS": f"{'1' * 64}  {asset}\n".encode(), "/" + asset: blob}) as s, \
                mock.patch.object(T, "RUNNER_BASE", s.url):
            with self.assertRaises(T.LauncherError) as cm:
                T.ensure_runner("linux-x64-cpu", progress=False)
            self.assertIn("SHA-256", str(cm.exception))
            with self.assertRaises(T.LauncherError) as cm:
                T.ensure_runner("linux-x64-cuda", progress=False)
            self.assertIn("no runner", str(cm.exception))
        with Files({}) as s, mock.patch.object(T, "RUNNER_BASE", s.url):
            with self.assertRaises(T.LauncherError) as cm:
                T.ensure_runner("linux-x64-cpu", progress=False)
            self.assertIn("--server", str(cm.exception))

    def test_unsafe_archive_rejected(self):
        asset = T.runner_asset("linux-x64-cpu")
        blob = self._tar({"../evil": b"x", "llama-server": b"x"})
        with Files({"/SHA256SUMS": f"{sha(blob)}  {asset}\n".encode(), "/" + asset: blob}) as s, \
                mock.patch.object(T, "RUNNER_BASE", s.url):
            with self.assertRaises(T.LauncherError) as cm:
                T.ensure_runner("linux-x64-cpu", progress=False)
            self.assertIn("unsafe", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.home, "data", "runner", "evil")))


# ------------------------------------------------------------------------------------------------ connect

class TestJson5(unittest.TestCase):
    def test_json5(self):
        text = """// OpenClaw config
        {
          agents: { defaults: { model: { primary: 'anthropic/x', } } },  /* block
          comment */
          models: { providers: { other: { baseUrl: "http://x", n: 0x10, f: .5, g: +1, h: -2e3, s: 'it\\'s' } } },
          list: [1, 2, 3,],
        }"""
        d = T.loads_json5(text)
        self.assertEqual(d["agents"]["defaults"]["model"]["primary"], "anthropic/x")
        o = d["models"]["providers"]["other"]
        self.assertEqual((o["n"], o["f"], o["g"], o["h"], o["s"]), (16, 0.5, 1, -2000.0, "it's"))
        self.assertEqual(d["list"], [1, 2, 3])
        self.assertEqual(T.loads_json5('{"a": [true, false, null], "u": "\\u00e9"}'),
                         {"a": [True, False, None], "u": "\u00e9"})

    def test_json5_errors(self):
        for bad in ("{a: }", "{a 1}", "[1 2]", "{'a': 1} x", "{a: 'x}"):
            with self.assertRaises(ValueError):
                T.loads_json5(bad)


class TestConnect(TmpHome):
    def info(self, ctx=65536, vision=True, key=None):
        return T.ServerInfo("http://127.0.0.1:8080/v1", "t-inkling-2-mini-prime", ctx, vision, key, True)

    def test_opencode_write_merges_and_backs_up(self):
        path = os.path.join(self.home, "opencode.json")
        existing = {"$schema": "https://opencode.ai/config.json", "theme": "x",
                    "provider": {"other": {"npm": "y"}, "tinkling": {"old": True}}}
        wr(path, json.dumps(existing))
        p, b = T.write_tool_config("opencode", self.info(key="k"), path)
        d = rdj(p)
        self.assertEqual(d["theme"], "x")
        self.assertEqual(d["provider"]["other"], {"npm": "y"})
        t = d["provider"]["tinkling"]
        self.assertEqual(t["options"], {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "k"})
        m = t["models"]["t-inkling-2-mini-prime"]
        self.assertEqual(m["limit"]["context"], 65536)
        self.assertEqual(m["modalities"]["input"], ["text", "image"])
        self.assertTrue(m["tool_call"])
        self.assertEqual(rdj(b), existing)

    def test_opencode_jsonc_and_new_file(self):
        path = os.path.join(self.home, "sub", "opencode.json")
        p, b = T.write_tool_config("opencode", self.info(vision=False), path)
        self.assertIsNone(b)
        if sys.platform != "win32":
            self.assertEqual(os.stat(p).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(os.path.dirname(p)).st_mode & 0o077, 0)
        m = rdj(p)["provider"]["tinkling"]["models"]["t-inkling-2-mini-prime"]
        self.assertEqual(m["modalities"]["input"], ["text"])
        wr(path, '{\n  // comment\n  "theme": "y",\n}\n')
        T.write_tool_config("opencode", self.info(), path)
        self.assertEqual(rdj(path)["theme"], "y")

    def test_openclaw_json5(self):
        path = os.path.join(self.home, "openclaw.json")
        wr(path, "{\n // keep\n gateway: { port: 18789 },\n models: { providers: { a: { api: 'x' } } },\n}")
        T.write_tool_config("openclaw", self.info(ctx=131072), path)
        d = rdj(path)
        self.assertEqual(d["gateway"]["port"], 18789)
        self.assertEqual(d["models"]["providers"]["a"], {"api": "x"})
        self.assertEqual(d["models"]["mode"], "merge")
        prov = d["models"]["providers"]["tinkling"]
        self.assertEqual(prov["api"], "openai-completions")
        self.assertEqual(prov["models"][0]["contextWindow"], 131072)
        self.assertEqual(d["agents"]["defaults"]["model"]["primary"], "tinkling/t-inkling-2-mini-prime")

    def test_hermes_yaml_replace_and_append(self):
        path = os.path.join(self.home, "config.yaml")
        wr(path, "# my config\nmodel:\n  provider: openrouter\n  default: x/y\n\n  # note\n"
                              "terminal:\n  backend: local\n")
        T.write_tool_config("hermes", self.info(ctx=32768, vision=False), path)
        text = rd(path)
        self.assertIn("# my config\nmodel:\n  provider: custom\n", text)
        self.assertIn("  context_length: 32768\n  supports_vision: false\n", text)
        self.assertIn("terminal:\n  backend: local\n", text)
        self.assertNotIn("openrouter", text)
        self.assertEqual(T.replace_yaml_top_block("a: 1", "model", "model:\n  x: 1\n"), "a: 1\nmodel:\n  x: 1\n")
        self.assertEqual(T.replace_yaml_top_block("model: foo\nb: 2\n", "model", "model:\n  x: 1\n"),
                         "model:\n  x: 1\nb: 2\n")

    def test_probe_and_connect_cli(self):
        props = {"default_generation_settings": {"n_ctx": 32768}, "modalities": {"vision": True}}
        models = {"data": [{"id": "t-inkling-2-mini-prime"}]}
        with Files({"/v1/models": json.dumps(models).encode(), "/props": json.dumps(props).encode()}) as s:
            info = T.probe_server(s.url + "/v1", "key1")
            self.assertTrue(info.reachable)
            self.assertEqual((info.ctx, info.vision, info.model), (32768, True, "t-inkling-2-mini-prime"))
            self.assertEqual(s.requests[0][2], "Bearer key1")
            path = os.path.join(self.home, "oc.json")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = T.main(["connect", "opencode", "--url", s.url, "--write", "--config", path])
            self.assertEqual(rc, 0)
            self.assertIn("context is 32768", err.getvalue())  # below 64K: warn
            self.assertIn("Wrote", out.getvalue())
            self.assertEqual(rdj(path)["provider"]["tinkling"]["options"]["baseURL"], s.url + "/v1")

    def test_connect_prints_without_server(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = T.main(["connect", "hermes", "--url", "http://127.0.0.1:9/v1"])
        self.assertEqual(rc, 0)
        self.assertIn("no server answered", err.getvalue())
        self.assertIn("provider: custom", out.getvalue())

    def test_connect_start_missing_tool(self):
        with mock.patch.object(T.shutil, "which", return_value=None), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            rc = T.main(["connect", "openclaw", "--url", "http://127.0.0.1:9", "--start"])
        self.assertEqual(rc, 2)


# ------------------------------------------------------------------------------------------------ launch CLI

class TestLaunchCli(TmpHome):
    def run_cli(self, argv, answers=(), gpus=None):
        gpus = [gpu(2, 15.5, cc=12.0, name="RTX 5060 Ti")] if gpus is None else gpus
        it = iter(answers)
        out = io.StringIO()
        with mock.patch.object(T, "detect_hardware", return_value=hw(gpus)), \
                mock.patch.object(T.sys.stdin, "isatty", return_value=True), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = T.main(argv, input_fn=lambda prompt: next(it))
        return rc, out.getvalue()

    def test_questions_one_at_a_time_then_saved(self):
        rc, out = self.run_cli(["launch", "--dry-run"], answers=["2", "", "1"])  # 32K, vision default, local
        self.assertEqual(rc, 0)
        self.assertIn("Context length?", out)
        self.assertIn("--context 8k|32k|64k|128k", out)
        self.assertIn("<- recommended", out)
        self.assertIn("-c 32768", out)
        cfg = T.load_config()
        self.assertEqual((cfg["context"], cfg["vision"], cfg["listen"]), (32768, True, "local"))
        rc, out = self.run_cli(["launch", "--dry-run"], answers=[])  # no questions now
        self.assertIn("saved choices", out)
        self.assertNotIn("Context length?", out)
        rc, out = self.run_cli(["launch", "--dry-run", "--reconfigure"], answers=["3", "2", "2"])
        self.assertIn("Context length?", out)
        self.assertIn("-c 65536", out)
        self.assertNotIn("--mmproj", out)
        self.assertIn("--host 0.0.0.0", out)
        self.assertIn("--api-key tk-", out)
        self.assertTrue(T.load_config()["api_key"].startswith("tk-"))

    def test_flags_skip_questions(self):
        rc, out = self.run_cli(["launch", "--dry-run", "--context", "128k", "--vision", "off", "--listen", "local",
                                "--port", "5199", "--gpu", "2", "--spec", "off"], answers=[])
        self.assertEqual(rc, 0)
        self.assertIn("-c 131072", out)
        self.assertIn("--port 5199", out)
        self.assertNotIn("--spec-type", out)
        self.assertIn("CUDA_VISIBLE_DEVICES=GPU-0002", out)

    def test_yes_uses_recommendation(self):
        rc, out = self.run_cli(["launch", "--dry-run", "--yes"], answers=[])
        self.assertIn("-c 65536", out)  # 15.5 GiB free: 64K fits on the GPU
        rc, out = self.run_cli(["launch", "--dry-run", "--yes", "--reconfigure"], answers=[], gpus=[gpu(0, 9)])
        self.assertIn("expert layers in RAM", out)
        self.assertNotIn("--no-op-offload", out)
        self.assertIn("-c 65536", out)  # 9 GiB free: 64K with experts in RAM, for agents
        self.assertIn("GGML_CUDA_DISABLE_GRAPHS=1", out)

    def test_dry_run_prints_extra_args_and_kv(self):
        rc, out = self.run_cli(["launch", "--dry-run", "--yes", "--context", "64k", "--kv", "q8", "--",
                                "--no-op-offload", "-b", "1024"], answers=[], gpus=[gpu(0, 7.4)])
        self.assertEqual(rc, 0)
        self.assertTrue(out.rstrip().endswith("--no-op-offload -b 1024"), out)
        self.assertIn("-ctk q8_0", out)
        self.assertEqual(T.load_config()["kv"], "q8")

    def test_free_vram_override_for_testing(self):
        run = mock.Mock(return_value=subprocess.CompletedProcess([], 0, SMI, ""))
        with mock.patch.object(T.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.dict(os.environ, {"TINKLING_FREE_VRAM_MIB": "7578"}):
            h = T.detect_hardware("1,2", run)
        self.assertEqual([g.free_mib for g in h.gpus], [7578, 7578])

    def test_spec_auto_off_on_cpu(self):
        rc, out = self.run_cli(["launch", "--dry-run", "--yes", "--context", "8k"], answers=[], gpus=[])
        self.assertIn("-ngl 0", out)
        self.assertNotIn("--spec-type", out)
        rc, out = self.run_cli(["launch", "--dry-run", "--yes", "--spec", "ngram"], answers=[], gpus=[])
        self.assertIn("--spec-type ngram-mod", out)
        rc, out = self.run_cli(["launch", "--dry-run", "--yes", "--spec", "auto"], answers=[])
        self.assertIn("--spec-type ngram-mod", out)

    def test_port_free(self):
        import socket
        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            self.assertFalse(T.port_free(port))
        self.assertTrue(T.port_free(port))

    def test_context_parse(self):
        self.assertEqual(T.parse_context("64k"), 65536)
        self.assertEqual(T.parse_context("98304"), 98304)
        with self.assertRaises(Exception):
            T.parse_context("big")

    def test_launch_starts_fake_server(self):
        """Full launch path with a fake llama-server (a Python script answering /health)."""
        fake = os.path.join(self.home, "fake_server.py")
        wr(fake, 
            "import sys, http.server\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'{}')\n"
            "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n")
        server = os.path.join(self.home, "llama-server.exe" if sys.platform == "win32" else "llama-server")
        wr(server, "")
        os.chmod(server, 0o755)
        popen = subprocess.Popen

        def start(cmd, *a, **kw):
            # Run the fake directly: stopping a .cmd wrapper on Windows leaves Python running with server.log open.
            if isinstance(cmd, list) and cmd[0] == server:
                cmd = [sys.executable, fake] + cmd[1:]
            return popen(cmd, *a, **kw)

        model = os.path.join(self.home, T.MODEL_FILE)
        wr(model, b"gguf")
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with mock.patch.object(T, "FILES", {T.MODEL_FILE: (4, sha(b"gguf")), T.MMPROJ_FILE: (1, "0" * 64)}), \
                mock.patch.object(T.subprocess, "Popen", start):
            rc, out = self.run_cli(["launch", "--yes", "--vision", "off", "--model", model, "--server", server,
                                    "--port", str(port), "--no-browser", "--exit-when-ready"])
        self.assertEqual(rc, 0, out)
        self.assertIn("Ready. Chat page", out)
        state = rdj(os.path.join(self.home, "data", "server.json"))
        self.assertEqual(state["port"], port)


if __name__ == "__main__":
    unittest.main()
