from __future__ import annotations

import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup


def fake_sysfs(root: Path, nodes: list) -> None:
    for i, (ver, simd, minor, name, vram) in enumerate(nodes):
        n = root / "class/kfd/kfd/topology/nodes" / str(i)
        n.mkdir(parents=True)
        (n / "properties").write_text(f"cpu_cores_count {0 if simd else 12}\nsimd_count {simd}\n"
                                      f"gfx_target_version {ver}\ndrm_render_minor {minor}\n")
        if simd:
            d = root / f"class/drm/renderD{minor}/device"
            d.mkdir(parents=True)
            (d / "mem_info_vram_total").write_text(str(vram))
            if name is not None:
                (d / "product_name").write_text(name + "\n")


class KfdDetection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.win = setup.WIN
        setup.WIN = False

    def tearDown(self):
        setup.WIN = self.win
        self.tmp.cleanup()

    def test_every_family(self):
        fake_sysfs(self.root, [
            (0, 0, 0, None, 0),
            (110001, 120, 128, "", 16 << 30),
            (120000, 64, 129, None, 16 << 30),
            (120001, 128, 130, "AMD Radeon AI PRO R9700", 32 << 30),
            (110002, 64, 131, None, 8 << 30),
            (100306, 4, 132, None, 512 << 20),
            (110000, 192, 133, "Radeon RX 7900 XTX", 24 << 30),
        ])
        g = setup.amd_gpus(str(self.root))
        self.assertEqual([x["arch"] for x in g], ["gfx1101", "gfx1200", "gfx1201", "gfx1102", "gfx1036", "gfx1100"])
        self.assertEqual([x["index"] for x in g], [0, 1, 2, 3, 4, 5])
        self.assertEqual(g[0]["name"], setup.AMD_NAMES["gfx1101"])
        self.assertEqual(g[1]["name"], setup.AMD_NAMES["gfx1200"])
        self.assertEqual(g[2]["name"], "AMD Radeon AI PRO R9700")
        self.assertEqual(g[3]["name"], setup.AMD_NAMES["gfx1102"])
        self.assertAlmostEqual(g[2]["vram_gb"], 32.0)
        ok = [x["arch"] for x in g if setup.amd_problem(x) is None]
        self.assertEqual(ok, ["gfx1101", "gfx1200", "gfx1201", "gfx1102", "gfx1100"])
        self.assertIn("gfx1036", setup.amd_problem(g[4]))

    def test_no_kfd(self):
        self.assertEqual(setup.amd_gpus(str(self.root)), [])

    def test_rocm_index_per_family(self):
        for arch in setup.AMD_ARCHS:
            self.assertIn(arch, setup.ROCM_INDEXES)
        self.assertTrue(setup.ROCM_INDEXES["gfx1101"].endswith("/gfx110X-dgpu/"))
        self.assertTrue(setup.ROCM_INDEXES["gfx1200"].endswith("/gfx120X-all/"))
        self.assertEqual(setup.ROCM_INDEXES["gfx1101"], setup.ROCM_INDEXES["gfx1100"])
        self.assertEqual(setup.ROCM_INDEXES["gfx1200"], setup.ROCM_INDEXES["gfx1201"])
        self.assertEqual(setup.ROCM_INDEXES["gfx1031"], setup.ROCM_INDEXES["gfx1030"])
        self.assertIsNone(setup.amd_problem({"arch": "gfx1031"}))


class Rx6000Detection(KfdDetection):

    def test_rx6000_cards_by_gfx_target_version(self):
        fake_sysfs(self.root, [
            (100300, 80, 128, "AMD Radeon RX 6900 XT", 16 << 30),
            (100301, 40, 129, None, 12 << 30),
            (100302, 28, 130, None, 8 << 30),
        ])
        g = setup.amd_gpus(str(self.root))
        self.assertEqual([x["arch"] for x in g], ["gfx1030", "gfx1031", "gfx1032"])
        self.assertEqual(g[1]["name"], setup.AMD_NAMES["gfx1031"])
        self.assertEqual([setup.is_rdna2(x) for x in g], [True, True, False])
        self.assertIsNone(setup.amd_problem(g[0]))
        self.assertIsNone(setup.amd_problem(g[1]))

    def test_the_note_is_for_gfx103x_only(self):
        for arch in ("gfx1030", "gfx1031", "gfx1030:sramecc-:xnack-"):
            lines = setup.rdna2_notes({"arch": arch})
            self.assertEqual(len(lines), 1, arch)
            self.assertIn("built, not tested on a real RX 6000 card", lines[0])
            self.assertIn(arch.split(":")[0], lines[0])
        for arch in ("gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1151", "gfx1032", "gfx103", "gfx10300", "", None):
            self.assertEqual(setup.rdna2_notes({"arch": arch}), [], arch)
        self.assertEqual(setup.rdna2_notes(None), [])
        self.assertFalse(setup.is_rdna2({"arch": "gfx1030x"}))

    def test_windows_ids_and_names(self):
        for device, arch in ((0x73BF, "gfx1030"), (0x73AF, "gfx1030"), (0x73A5, "gfx1030"), (0x73DF, "gfx1031")):
            self.assertEqual(setup.win_amd_arch(device, ""), arch)
        self.assertEqual(setup.win_amd_arch(None, "AMD Radeon RX 6900 XT"), "gfx1030")
        self.assertEqual(setup.win_amd_arch(0x744C, "AMD Radeon RX 7900 XTX"), "gfx1100")


class GpuLists(unittest.TestCase):
    AMD = [{"index": 0, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201"},
           {"index": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201"},
           {"index": 2, "name": "AMD Radeon (gfx1036)", "vram_gb": 0.5, "arch": "gfx1036"},
           {"index": 3, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"}]

    def setUp(self):
        self.say = setup.say
        setup.say = lambda *a, **k: None

    def tearDown(self):
        setup.say = self.say

    def test_list_in_order(self):
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("1,0", self.AMD)], [1, 0])
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus(" 0, 3 ", self.AMD)], [0, 3])

    def test_all_is_every_supported_card_most_vram_first(self):
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("all", self.AMD)], [1, 3, 0])

    def test_all_leaves_out_the_apu_beside_two_cards(self):
        apu = {"index": 0, "name": "AMD Radeon 8060S", "vram_gb": 64.0, "arch": "gfx1151", "uma": True}
        r9700 = {"index": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201"}
        r9070 = {"index": 2, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201"}
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("all", [apu, r9700, r9070])], [1, 2])
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("all", [apu, r9700])], [1, 0])
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("0,1", [apu, r9700, r9070])], [0, 1])

    def test_an_unused_apu_with_a_big_carve_out_is_said(self):
        apu = {"index": 0, "name": "AMD Radeon 8060S", "vram_gb": 96.0, "arch": "gfx1151", "uma": True, "dedicated_gb": 64.0}
        r9700 = {"index": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201"}
        out = setup.unused_apu_notes([r9700], [apu, r9700], 62.0)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("!") and "64 GB" in out[0] and "62 GB" in out[0])
        self.assertEqual(setup.unused_apu_notes([apu, r9700], [apu, r9700], 62.0), [])
        self.assertEqual(setup.unused_apu_notes([r9700], [dict(apu, dedicated_gb=2.0), r9700], 120.0), [])
        self.assertEqual(setup.unused_apu_notes([r9700], [r9700], 120.0), [])

    def test_refusals(self):
        for text in ("1,2", "1,7", "1", "1,1", "x,y"):
            with self.assertRaises(SystemExit, msg=text):
                setup.amd_parse_gpus(text, self.AMD)

    def test_wheels_hold_one_family(self):
        with tempfile.TemporaryDirectory() as d:
            old = setup.os.environ.get("ROCM_PATH")
            setup.os.environ["ROCM_PATH"] = d
            try:
                with self.assertRaises(SystemExit):
                    setup.rocm_root(["gfx1100", "gfx1201"])
            finally:
                if old is None:
                    del setup.os.environ["ROCM_PATH"]
                else:
                    setup.os.environ["ROCM_PATH"] = old

    def test_runtime_only_system_rocm_falls_back_to_the_wheels(self):
        said = []
        setup.say = lambda msg="": said.append(msg)
        with tempfile.TemporaryDirectory() as d:
            sysroot = Path(d)
            for rel, text in (("bin/hipcc", ""), ("lib/libhipblas.so.3", ""),
                              ("include/rocm-core/rocm_version.h",
                               "#define ROCM_VERSION_MAJOR 7\n#define ROCM_VERSION_MINOR 14\n")):
                (sysroot / rel).parent.mkdir(parents=True, exist_ok=True)
                (sysroot / rel).write_text(text)
            with mock.patch.dict(setup.os.environ, {"ROCM_PATH": d}):
                with self.assertRaises(SystemExit):
                    setup.rocm_root(["gfx1100", "gfx1201"])
                self.assertIn(f"the ROCm in {sysroot} has no HIP development files (lib/cmake/hip-lang/hip-lang-"
                              "config.cmake, include/hip/hip_runtime.h): using AMD's wheels", "\n".join(said))
                self.assertIn("two GPU families", "\n".join(said))
                for lib in ("lib64", "lib"):
                    with self.subTest(lib=lib):
                        cfg = sysroot / lib / "cmake/hip-lang/hip-lang-config.cmake"
                        cfg.parent.mkdir(parents=True, exist_ok=True)
                        cfg.write_text("")
                        said.clear()
                        with self.assertRaises(SystemExit):
                            setup.rocm_root(["gfx1100", "gfx1201"])
                        self.assertIn("(include/hip/hip_runtime.h)", "\n".join(said))
                        (sysroot / "include/hip").mkdir(parents=True, exist_ok=True)
                        (sysroot / "include/hip/hip_runtime.h").write_text("")
                        self.assertEqual(setup.rocm_root(["gfx1100", "gfx1201"]), (sysroot, [str(sysroot / "lib")]))
                        cfg.unlink()
                        (sysroot / "include/hip/hip_runtime.h").unlink()

    def test_build_for_every_arch(self):
        calls = {}
        saved = {k: getattr(setup, k) for k in ("ROOT", "rocm_root", "cmake_build", "source_hash", "source_version",
                                                "ok", "shutil")}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def fake_build(src, bdir, target, defs, vcvars, bat):
                calls["defs"] = defs
                (bdir).mkdir(parents=True, exist_ok=True)
                (bdir / setup.EXE).write_text("engine")

            class Sh:
                which = staticmethod(lambda name: "/usr/bin/" + name)
                copy2 = staticmethod(lambda a, b: Path(b).write_text(Path(a).read_text()))
            setup.ROOT, setup.cmake_build, setup.ok, setup.shutil = root, fake_build, lambda *a: None, Sh
            setup.source_hash, setup.source_version = (lambda *a: "h"), (lambda: "0.1.31")
            setup.rocm_root = lambda archs: (calls.setdefault("archs", archs) and root, [str(root / "lib")])
            try:
                setup.build_engine_hip({"arch": "gfx1201", "archs": ["gfx1201", "gfx1100", "gfx1201"]}, root)
                self.assertEqual(calls["archs"], ["gfx1100", "gfx1201"])
                self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1201", calls["defs"])
                import json
                self.assertEqual(json.loads((root / "engine" / "BUILD.json").read_text())["archs"],
                                 ["gfx1100", "gfx1201"])
                calls.clear()
                setup.build_engine_hip({"arch": "gfx1100"}, root)
                self.assertNotIn("defs", calls)
                setup.build_engine_hip({"arch": "gfx1101"}, root)
                self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1101", calls["defs"])
            finally:
                for k, v in saved.items():
                    setattr(setup, k, v)


class WindowsDetection(unittest.TestCase):
    ADAPTERS = [
        {"name": "NVIDIA GeForce RTX 5070", "pnp": r"PCI\VEN_10DE&DEV_2F04&SUBSYS_1234&REV_A1\4&1", "ram": 4293918720},
        {"name": "AMD Radeon RX 9070 XT", "pnp": r"PCI\VEN_1002&DEV_7550&SUBSYS_0E3B1002&REV_C0\6&2", "ram": 4293918720},
        {"name": "AMD Radeon(TM) Graphics", "pnp": r"PCI\VEN_1002&DEV_164E&SUBSYS_88771043&REV_C1\4&3", "ram": 536870912},
        {"name": "AMD Radeon RX 7800 XT", "pnp": r"PCI\VEN_1002&DEV_7499&SUBSYS_0000&REV_C8\6&4", "ram": 4293918720},
    ]
    REGISTRY = [
        {"DriverDesc": "NVIDIA GeForce RTX 5070", "MatchingDeviceId": r"PCI\VEN_10DE&DEV_2F04",
         "HardwareInformation.qwMemorySize": 12 << 30},
        {"DriverDesc": "AMD Radeon RX 6600", "MatchingDeviceId": r"PCI\VEN_1002&DEV_73FF",
         "HardwareInformation.qwMemorySize": 8 << 30},
        {"DriverDesc": "AMD Radeon RX 9070 XT", "MatchingDeviceId": r"PCI\VEN_1002&DEV_7550&REV_C0",
         "HardwareInformation.qwMemorySize": (16 << 30).to_bytes(8, "little"), "DriverVersion": "32.0.21013.1000"},
        {"DriverDesc": "AMD Radeon(TM) Graphics", "MatchingDeviceId": r"PCI\VEN_1002&DEV_164E&REV_C1",
         "HardwareInformation.qwMemorySize": 512 << 20},
        {"DriverDesc": "AMD Radeon RX 7800 XT", "MatchingDeviceId": r"PCI\VEN_1002&DEV_7499",
         "HardwareInformation.qwMemorySize": 16 << 30},
    ]
    LIST = ("device 0: AMD Radeon(TM) Graphics\n  arch gfx1036, 28.1 GiB, wave32\n"
            "  cannot run: GPU 0 (AMD Radeon(TM) Graphics, gfx1036) is not an architecture this HERO engine was "
            "compiled for (gfx1100,gfx1101,gfx1102,gfx1200,gfx1201,gfx1030); ...\n"
            "device 1: AMD Radeon RX 9070 XT\n  arch gfx1201, 15.9 GiB, wave32\n"
            "device 2: AMD Radeon RX 7800 XT\n  arch gfx1101, 16.0 GiB, wave32\n")

    def test_adapters(self):
        g = setup.amd_gpus_windows(self.ADAPTERS, self.REGISTRY)
        self.assertEqual([x["name"] for x in g], ["AMD Radeon RX 9070 XT", "AMD Radeon(TM) Graphics",
                                                  "AMD Radeon RX 7800 XT"])
        self.assertEqual([x["index"] for x in g], [0, 1, 2])
        self.assertEqual(g[0]["arch"], "gfx1201")
        self.assertEqual(g[2]["arch"], "gfx1101")
        self.assertTrue(g[1]["arch"].startswith("unknown"))
        self.assertAlmostEqual(g[0]["vram_gb"], 16.0)
        self.assertEqual(g[0]["driver"], "32.0.21013.1000")
        self.assertEqual([setup.amd_problem(x) is None for x in g], [True, False, True])

    def test_rx_6800m_is_gfx1031(self):
        self.assertEqual(setup.win_amd_arch(0x73DF, "AMD Radeon RX 6800M"), "gfx1031")
        self.assertIsNone(setup.amd_problem({"arch": "gfx1031"}))

    def test_cpu_vision_build_uses_the_visual_studio_environment(self):
        calls = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "WIN", True),                 mock.patch.object(setup, "find_vcvars", return_value=Path("C:/vs/vcvars64.bat")),                 mock.patch.object(setup, "cmake_build", lambda *a: calls.append(a)),                 mock.patch.object(setup, "ROOT", Path(d)), mock.patch.object(setup.shutil, "copy2"):
            eng = Path(d) / "engine"
            eng.mkdir()
            setup.build_vision_cpu(eng, eng / "BUILD.json", {}, Path("llama"), "src1")
        self.assertEqual(calls[0][4], Path("C:/vs/vcvars64.bat"))
        self.assertTrue(calls[0][5].endswith(".bat"))

    def test_registry_alone(self):
        g = setup.amd_gpus_windows([], self.REGISTRY)
        self.assertEqual([x["arch"] for x in g if not x["arch"].startswith("unknown")], ["gfx1201", "gfx1101"])

    def test_arch_names(self):
        for name, arch in (("AMD Radeon RX 9070 GRE", "gfx1201"), ("AMD Radeon AI PRO R9700", "gfx1201"),
                           ("AMD Radeon RX 9060 XT", "gfx1200"), ("AMD Radeon RX 7900 GRE", "gfx1100"),
                           ("AMD Radeon PRO W7800", "gfx1100"), ("AMD Radeon RX 7700 XT", "gfx1101"),
                           ("AMD Radeon RX 7600", "gfx1102"), ("AMD Radeon RX 6950 XT", "gfx1030"),
                           ("AMD Radeon RX 6800M", ""), ("AMD Radeon 780M Graphics", "gfx1103"), ("AMD Radeon RX 7700S", "")):
            self.assertEqual(setup.win_amd_arch(None, name), arch, name)
        self.assertEqual(setup.win_amd_arch(0x744C, "whatever"), "gfx1100")

    def test_list_devices(self):
        h = setup.hip_devices(text=self.LIST)
        self.assertEqual([(x["index"], x["arch"]) for x in h], [(0, "gfx1036"), (1, "gfx1201"), (2, "gfx1101")])
        self.assertAlmostEqual(h[1]["vram_gb"], 15.9)
        self.assertIn("not an architecture", h[0]["cannot_run"])
        self.assertIsNotNone(setup.amd_problem(h[0]))
        self.assertIsNone(setup.amd_problem(h[1]))
        cannot = setup.hip_devices(text="device 0: AMD Radeon RX 9070 XT\n  arch gfx1201, 15.9 GiB, wave32\n"
                                        "  cannot run: GPU 0 runs wave64\n")
        self.assertEqual(setup.amd_problem(cannot[0]), "GPU 0 runs wave64")
        self.assertEqual(setup.hip_devices(text="(no GPU device)\n"), [])

    def test_the_card_by_its_hip_ordinal(self):
        listed = setup.amd_gpus_windows(self.ADAPTERS, self.REGISTRY)
        hip = setup.hip_devices(text=self.LIST)
        self.assertEqual(setup.hip_match(listed[0], listed, hip)["index"], 1)
        self.assertEqual(setup.hip_match(listed[2], listed, hip)["index"], 2)
        two = [{"index": 0, "arch": "gfx1201"}, {"index": 1, "arch": "gfx1201"}]
        self.assertEqual(setup.hip_match(two[1], two, [{"index": 0, "arch": "gfx1036"}, {"index": 1, "arch": "gfx1201"},
                                                       {"index": 2, "arch": "gfx1201"}])["index"], 2)
        self.assertIsNone(setup.hip_match({"index": 0, "arch": "gfx1100"}, [{"index": 0, "arch": "gfx1100"}], hip))

    def test_hip_card(self):
        listed = setup.amd_gpus_windows(self.ADAPTERS, self.REGISTRY)
        with mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: setup_hip(self.LIST)), \
                mock.patch.object(setup, "ok", lambda *a: None):
            g = setup.hip_card(Path("engine"), listed[0], listed)
        self.assertEqual((g["index"], g["count"], g["arch"], g["vram_gb"]), (1, 3, "gfx1201", 15.9))
        with mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: []), \
                mock.patch.object(setup, "say", lambda *a, **k: None), self.assertRaises(SystemExit):
            setup.hip_card(Path("engine"), listed[0], listed)
        with mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: setup_hip(self.LIST)[:1]), \
                mock.patch.object(setup, "say", lambda *a, **k: None), self.assertRaises(SystemExit):
            setup.hip_card(Path("engine"), listed[0], listed)

    def test_windows_dispatch(self):
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: None), \
                mock.patch.object(setup, "amd_gpus_windows", lambda adapters=None, registry=None: ["display"]):
            self.assertEqual(setup.amd_gpus(), ["display"])
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: ["hip"]), \
                mock.patch.object(setup, "amd_gpus_windows", lambda adapters=None, registry=None: ["display"]):
            self.assertEqual(setup.amd_gpus(), ["hip"])

    def test_probe_in_the_component_folder(self):
        from hero_control import engine_component as EC
        name = "hero-device.exe" if setup.WIN else "hero-device"
        with tempfile.TemporaryDirectory() as d:
            root, comp = Path(d) / "control", Path(d) / "components" / "0.2-hip"
            root.mkdir()
            comp.mkdir(parents=True)
            (comp / name).write_text("x")
            (comp / "engine-component.json").write_text('{"backend": "hip"}')
            found = mock.Mock(root=comp)
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(EC, "resolve", return_value=found) as res:
                self.assertEqual(setup.hip_probe_path(), comp / name)
                self.assertEqual(res.call_args.kwargs["backend"], "hip")
                ran = mock.Mock(returncode=0, stdout=self.LIST)
                with mock.patch.object(setup.subprocess, "run", return_value=ran) as run, \
                        mock.patch.object(setup, "hip_runtime_beside_exe", lambda *a: None):
                    cards = setup.hip_devices()
                self.assertEqual(run.call_args.args[0][0], str(comp / name))
                self.assertEqual([c["index"] for c in cards], [0, 1, 2])
            (root / "engine").mkdir()
            (root / "engine" / name).write_text("x")
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(EC, "resolve", side_effect=AssertionError):
                self.assertEqual(setup.hip_probe_path(), root / "engine" / name)
            with mock.patch.object(setup, "ROOT", Path(d) / "none"), \
                    mock.patch.object(EC, "resolve", side_effect=EC.EngineMissing("none")):
                self.assertFalse(setup.hip_probe_path().exists())

    def test_no_hip_engine_no_probe(self):
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d)
            (eng / "hero-device.exe").write_text("x")
            (eng / "BUILD.json").write_text('{"backend": "cuda"}')
            self.assertIsNone(setup.hip_devices(eng / "hero-device.exe"))

    def test_prebuilt_hip_zip(self):
        import json
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pub = root / "pub"
            pub.mkdir()

            def publish(meta):
                with zipfile.ZipFile(pub / setup.WIN_HIP_ASSET, "w") as z:
                    z.writestr(setup.EXE, "engine")
                    z.writestr("hero-device.exe", "probe")
                    z.writestr("rocm/bin/amdhip64_7.dll", "dll")
                    z.writestr("BUILD.json", json.dumps(meta))
            ver = ".".join(map(str, setup.WIN_HIP_MIN_ENGINE))
            good = {"source": "prebuilt", "backend": "hip", "version": ver, "archs": ["gfx1100", "gfx1201"],
                    "lib_dirs": ["rocm/bin"]}
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "say", lambda *a, **k: None), \
                    mock.patch.object(setup, "ok", lambda *a: None), mock.patch.object(setup, "warn", lambda *a: None):
                publish({**good, "archs": ["gfx1100"]})
                self.assertIsNone(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"}))
                publish({**good, "version": "0.1.30"})
                self.assertIsNone(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"}))
                publish(good)
                eng = setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"})
                self.assertEqual(eng, root / "engine")
                self.assertTrue((eng / "rocm" / "bin" / "amdhip64_7.dll").exists())
                self.assertEqual(setup.hip_lib_dirs(eng), [eng / "rocm" / "bin"])
                (pub / setup.WIN_HIP_ASSET).unlink()
                self.assertEqual(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"}), eng)

    def test_prebuilt_hip_zip_archs_as_list_or_string(self):
        import json
        import zipfile
        for archs in (["gfx1100", "gfx1151"], "gfx1100;gfx1151"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                pub = root / "pub"
                pub.mkdir()
                ver = ".".join(map(str, setup.WIN_HIP_MIN_ENGINE))
                meta = {"source": "prebuilt", "backend": "hip", "version": ver, "archs": archs, "lib_dirs": ["rocm/bin"]}
                with zipfile.ZipFile(pub / setup.WIN_HIP_ASSET, "w") as z:
                    z.writestr(setup.EXE, "engine")
                    z.writestr("hero-device.exe", "probe")
                    z.writestr("rocm/bin/amdhip64_7.dll", "dll")
                    z.writestr("BUILD.json", json.dumps(meta))
                with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "say", lambda *a, **k: None),                         mock.patch.object(setup, "ok", lambda *a: None), mock.patch.object(setup, "warn", lambda *a: None):
                    eng = setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1151"})
                    self.assertEqual(eng, root / "engine", archs)
                    (pub / setup.WIN_HIP_ASSET).unlink()
                    self.assertEqual(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1151"}), eng, archs)
                    self.assertEqual(setup.engine_archs_hip(), ["gfx1100", "gfx1151"], archs)


_HIP_DEVICES = setup.hip_devices


def setup_hip(text):
    return _HIP_DEVICES(text=text)


class CalibrationKey(unittest.TestCase):
    AMD = [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 23.98, "arch": "gfx1100"},
           {"index": 1, "name": "AMD Radeon RX 7900 XT", "vram_gb": 19.98, "arch": "gfx1100"},
           {"index": 2, "name": "AMD Radeon (gfx1201)", "vram_gb": 15.92, "arch": "gfx1201"},
           {"index": 3, "name": "AMD Radeon (gfx1036)", "vram_gb": 0.5, "arch": "gfx1036"}]

    def setUp(self):
        self.patches = [mock.patch.object(setup, "amd_gpus", lambda *a, **k: [dict(g) for g in self.AMD]),
                        mock.patch.object(setup, "cpu_info", lambda: ("AMD Ryzen 9 7950X", 16)),
                        mock.patch.object(setup, "ram_gb", lambda: 63.6)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    @staticmethod
    def cfg(gpu, backend="hip", ctx="32768"):
        c = {"model_name": "qwen3.8-flash-next-iq3_xxs", "args": ["--max-context", ctx, "--kv", "int8"], "gpu": gpu}
        if backend:
            c["backend"] = backend
        return c

    def test_hip_key_names_the_amd_card_and_its_arch(self):
        def no_nvidia(*a, **k):
            raise AssertionError("gpu_info called for a HIP config")
        with mock.patch.object(setup, "gpu_info", no_nvidia):
            self.assertEqual(setup.hardware_key(self.cfg(0)),
                             "AMD Radeon RX 7900 XTX (gfx1100)|24GB|AMD Ryzen 9 7950X|64GB|qwen3.8-flash-next-iq3_xxs|"
                             "32768|text")
            self.assertTrue(setup.hardware_key(self.cfg(2)).startswith("AMD Radeon (gfx1201)|16GB|"))

    def test_two_cards_of_one_arch_are_two_keys(self):
        keys = {setup.hardware_key(self.cfg(i)) for i in (0, 1, 2)}
        self.assertEqual(len(keys), 3)

    def test_a_split_names_every_card(self):
        self.assertTrue(setup.hardware_key(self.cfg([1, 0])).startswith(
            "AMD Radeon RX 7900 XT (gfx1100) + AMD Radeon RX 7900 XTX (gfx1100)|44GB|"))

    def test_no_gpu_in_the_config_is_the_supported_card_with_the_most_vram(self):
        self.assertTrue(setup.hardware_key(self.cfg(None)).startswith("AMD Radeon RX 7900 XTX (gfx1100)|24GB|"))

    def test_a_card_that_is_gone_is_unknown(self):
        self.assertTrue(setup.hardware_key(self.cfg(7)).startswith("?|0GB|"))

    def test_nvidia_key_unchanged(self):
        def amd(*a, **k):
            raise AssertionError("amd_gpus called for an NVIDIA config")
        with mock.patch.object(setup, "amd_gpus", amd), \
                mock.patch.object(setup, "gpu_info", lambda i=None: {"name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94}):
            self.assertEqual(setup.hardware_key(self.cfg(0, backend=None)),
                             "NVIDIA GeForce RTX 5070|12GB|AMD Ryzen 9 7950X|64GB|qwen3.8-flash-next-iq3_xxs|32768|text")
            self.assertEqual(setup.hardware_key(self.cfg([0, 1], backend="cuda")),
                             "NVIDIA GeForce RTX 5070 + NVIDIA GeForce RTX 5070|24GB|AMD Ryzen 9 7950X|64GB|"
                             "qwen3.8-flash-next-iq3_xxs|32768|text")

    def test_nvidia_string_dual_keys_like_the_list(self):
        def amd(*a, **k):
            raise AssertionError("amd_gpus called for an NVIDIA config")
        with mock.patch.object(setup, "amd_gpus", amd), \
                mock.patch.object(setup, "gpu_info", lambda i=None: {"name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94}):
            self.assertEqual(setup.hardware_key(self.cfg("0,1", backend="cuda")),
                             setup.hardware_key(self.cfg([0, 1], backend="cuda")))
            self.assertEqual(setup.gpu_sel("0,1"), [0, 1])
            self.assertEqual(setup.gpu_sel("0"), [0])
        asked = []
        with mock.patch.object(setup, "amd_gpus", amd), \
                mock.patch.object(setup, "gpu_info", lambda i=None: asked.append(i) or {"name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94}):
            setup.hardware_key(self.cfg(1, backend="cuda"))
            self.assertEqual(asked, [1])

    def test_setup_reuses_a_saved_calibration_on_linux_hip(self):
        cfg = self.cfg(1)
        saved = {"settings": {"pcie_frac": 0.0}, "tok_s": 40.1, "date": "2026-10-03"}
        other = {"settings": {"pcie_frac": 0.5}, "tok_s": 50.0, "date": "2026-10-02"}
        store = {"calibration": {setup.hardware_key(cfg): saved, setup.hardware_key(self.cfg(0)): other}}
        with mock.patch.object(setup, "load_settings", lambda: store):
            with mock.patch.object(setup, "WIN", False):
                self.assertEqual(setup.setup_calibration(cfg, hip=True), saved)
                self.assertIsNone(setup.setup_calibration(self.cfg(2), hip=True))
            with mock.patch.object(setup, "WIN", True):
                self.assertIsNone(setup.setup_calibration(cfg, hip=True))


class HipVisionWish(unittest.TestCase):

    def test_wish(self):
        for win in (True, False):
            with mock.patch.object(setup, "WIN", win):
                self.assertEqual(setup.hip_vision(None), "gpu")
                self.assertEqual(setup.hip_vision("yes"), "gpu")
                self.assertEqual(setup.hip_vision("gpu"), "gpu")
                self.assertEqual(setup.hip_vision("cpu"), "cpu")
                self.assertEqual(setup.hip_vision("no"), "none")
                self.assertEqual(setup.hip_vision("none"), "none")
                self.assertEqual(setup.hip_vision(None, 16.0), "cpu")
                self.assertEqual(setup.hip_vision("yes", 16.0), "cpu")
                self.assertEqual(setup.hip_vision("yes", 23.9), "gpu")
                self.assertEqual(setup.hip_vision(None, 32.0), "gpu")
                self.assertEqual(setup.hip_vision("gpu", 16.0), "gpu")
                self.assertEqual(setup.hip_vision("cpu", 32.0), "cpu")

    def test_reader_settled_against_the_engine_folder(self):
        for win, suffix in ((False, ""), (True, ".exe")):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "WIN", win),                     mock.patch.object(setup, "warn", lambda *a: None):
                eng = Path(d)
                (eng / ("hero-vision" + suffix)).write_bytes(b"x")
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1201"})[0], "cpu")
                (eng / ("hero-vision-hip" + suffix)).write_bytes(b"x")
                mode, r = setup.hip_reader(eng, "gpu", {"arch": "gfx1201"})
                self.assertEqual((mode, r.exe.name, r.cpu_exe.name),
                                 ("gpu", "hero-vision-hip" + suffix, "hero-vision" + suffix))
                (eng / "BUILD.json").write_text('{"vision_archs": ["gfx1100"]}')
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1201"})[0], "cpu")
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1100"})[0], "gpu")
                self.assertEqual(setup.hip_reader(eng, "cpu", {"arch": "gfx1100"})[0], "cpu")
                (eng / ("hero-vision" + suffix)).unlink()
                (eng / ("hero-vision-hip" + suffix)).unlink()
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1100"})[0], "none")


class HipRuntimeBesideExe(unittest.TestCase):

    def test_copies_only_the_runtime(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d)
            rb = eng / "rocm" / "bin"
            rb.mkdir(parents=True)
            (eng / "BUILD.json").write_text(json.dumps({"backend": "hip", "lib_dirs": ["rocm/bin"]}))
            for n, data in (("amdhip64_7.dll", b"hip-3686"), ("amd_comgr.dll", b"comgr"), ("rocblas.dll", b"blas")):
                (rb / n).write_bytes(data)
            setup.hip_runtime_beside_exe(eng)
            self.assertEqual((eng / "amdhip64_7.dll").read_bytes(), b"hip-3686")
            self.assertEqual((eng / "amd_comgr.dll").read_bytes(), b"comgr")
            self.assertFalse((eng / "rocblas.dll").exists())
            (rb / "amdhip64_7.dll").write_bytes(b"hip-3690-newer")
            setup.hip_runtime_beside_exe(eng)
            self.assertEqual((eng / "amdhip64_7.dll").read_bytes(), b"hip-3690-newer")

    def test_no_rocm_bin_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as d:
            setup.hip_runtime_beside_exe(Path(d))
            self.assertEqual(list(Path(d).iterdir()), [])


class DeviceAccess(unittest.TestCase):

    def dev(self, d, kfd=True, nodes=("renderD128",)):
        root = Path(d)
        (root / "dri").mkdir()
        if kfd:
            (root / "kfd").write_text("")
        for n in nodes:
            (root / "dri" / n).write_text("")
        return str(root)

    def test_accessible_is_silent(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(setup.amd_device_access_problem(self.dev(d), access=lambda p, m: True))

    def test_no_kfd_is_not_this_problem(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(setup.amd_device_access_problem(self.dev(d, kfd=False), access=lambda p, m: False))

    def test_kfd_denied_names_the_fix(self):
        with tempfile.TemporaryDirectory() as d:
            msg = setup.amd_device_access_problem(self.dev(d), access=lambda p, m: not p.endswith("kfd"))
            self.assertIn("kfd", msg)
            self.assertNotIn("renderD128", msg)
            self.assertIn("sudo usermod -aG render,video $USER", msg)
            self.assertIn("log out and in", msg)

    def test_render_node_denied(self):
        with tempfile.TemporaryDirectory() as d:
            msg = setup.amd_device_access_problem(self.dev(d), access=lambda p, m: "renderD" not in p)
            self.assertIn("renderD128", msg)
            self.assertNotIn("/kfd", msg)

    def test_engine_names_the_permission_not_another_program(self):
        src = (Path(setup.__file__).resolve().parent / "src/program/generate.cpp").read_text(encoding="utf-8")
        i = src.index("cannot open /dev/kfd")
        guard = src[src.rindex("#if", 0, i):i]
        self.assertIn("cudaGetDeviceCount", guard)
        self.assertIn('access("/dev/kfd", R_OK | W_OK)', guard)
        self.assertIn("HERO_USE_HIP", guard)
        self.assertIn("another program (or an engine that is still exiting)", src)


class EngineLaunchEnv(unittest.TestCase):

    def engine(self, tmp: Path) -> Path:
        eng = tmp / "engine"
        (eng / "rocm" / "bin").mkdir(parents=True)
        (eng / "BUILD.json").write_text('{"backend": "hip", "lib_dirs": ["rocm/bin"]}', encoding="utf-8")
        return eng

    def test_engine_env_puts_rocm_bin_first_on_windows(self):
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            with mock.patch.dict("os.environ", {"PATH": "C:\\Windows"}), \
                 mock.patch.object(setup.os, "name", "nt"):
                env = setup.engine_env(eng)
            self.assertEqual(env["PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))
            self.assertTrue(env["PATH"].endswith("C:\\Windows"))

    def test_engine_env_puts_rocm_bin_first_on_ld_library_path(self):
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            with mock.patch.dict("os.environ", {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib"}), \
                 mock.patch.object(setup.os, "name", "posix"):
                env = setup.engine_env(eng)
            self.assertEqual(env["LD_LIBRARY_PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))
            self.assertTrue(env["LD_LIBRARY_PATH"].endswith("/usr/lib"))
            self.assertEqual(env["PATH"], "/usr/bin")

    def test_engine_without_lib_dirs_keeps_the_environment(self):
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.dict("os.environ", {"PATH": "/usr/bin"}):
                self.assertEqual(setup.engine_env(Path(t))["PATH"], "/usr/bin")

    def test_families_probe_runs_with_that_env(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"], seen["env"] = cmd, kw.get("env")
            return mock.Mock(stdout="qwen4exp\n")
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            with mock.patch.object(setup.subprocess, "run", fake_run), \
                 mock.patch.object(setup.os, "name", "nt"):
                names = setup.engine_families(eng)
            self.assertEqual(names, {"qwen4exp"})
            self.assertEqual(seen["cmd"][1], "--families")
            self.assertEqual(seen["env"]["PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))

    def test_device_probe_runs_with_that_env(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen["env"] = kw.get("env")
            return mock.Mock(returncode=0, stdout="device 0: AMD Radeon RX 7900 XT\n  arch gfx1100, 20.0 GiB, wave32\n")
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            probe = eng / ("hero-device.exe" if setup.WIN else "hero-device")
            probe.write_text("x")
            with mock.patch.object(setup.subprocess, "run", fake_run),                     mock.patch.object(setup, "hip_runtime_beside_exe", lambda d: None), mock.patch.object(setup.os, "name", "nt"):
                found = setup.hip_devices(probe)
            self.assertEqual(found[0]["arch"], "gfx1100")
            self.assertEqual(seen["env"]["PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))


class TdrPointer(unittest.TestCase):
    def test_setup_points_windows_gfx12_to_the_entry(self):
        src = Path(setup.__file__).read_text(encoding="utf-8")
        self.assertIn('WIN and str(gpu.get("arch") or "").startswith("gfx12")', src)
        doc = (Path(setup.__file__).resolve().parent / "docs/TROUBLESHOOTING.md").read_text(encoding="utf-8")
        self.assertIn("Windows AMD: the driver resets", doc)
        for env in ("HERO_PF_STEP_SYNC", "HERO_KV_HOST_DMA"):
            self.assertIn(env, doc)
            self.assertIn(env, (Path(setup.__file__).resolve().parent / "src/prefill/prefill.cpp").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
