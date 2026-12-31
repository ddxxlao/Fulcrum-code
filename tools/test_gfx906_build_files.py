import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8").replace("\r\n", "\n")


class Gfx906CMake(unittest.TestCase):
    def test_qwen35_is_not_built_for_gfx906(self):
        if not (ROOT / "include" / "hero" / "qwen35" / "engine.hpp").exists():
            self.assertNotRegex(TEXT, r"hero_qwen35|hero-q36|HERO_HAVE_QWEN35|q36_engine\.cu")
            return
        block = re.search(r"if\(NOT HERO_HIP_GFX906\)\n  add_library\(hero_qwen35.*?target_compile_definitions\(hero PRIVATE HERO_HAVE_QWEN35=1\)\n  endif\(\)", TEXT, re.S)
        self.assertIsNotNone(block)
        self.assertIn("add_executable(hero-q36 ", block.group(0))
        self.assertIn("target_link_libraries(hero PRIVATE hero_qwen35)", block.group(0))

    def test_every_use_of_qwen35_in_the_engine_is_guarded(self):
        text = (ROOT / "src" / "program" / "generate.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
        for match in re.finditer(r"qwen35::|hero/qwen35/engine\.hpp", text):
            before = text[:match.start()]
            self.assertGreater(before.rfind("#if defined(HERO_HAVE_QWEN35)"), before.rfind("#endif"), match.group(0))

    def test_the_w4a4_target_gets_the_hip_definition(self):
        self.assertRegex(TEXT, r"if\(TARGET hero_mmq_w4a4\)\n\s+target_compile_definitions\(hero_mmq_w4a4 PRIVATE GGML_USE_HIP\)")

    def test_overlay_sources_and_the_f16_stub_are_in_the_gfx906_build(self):
        tail = TEXT[TEXT.index("if(HERO_HIP_GFX906)\n  file(GLOB_RECURSE _hero_cu CONFIGURE_DEPENDS"):]
        self.assertIn("${_hero_tq_overlay_dir}/quantize.cu", tail)
        self.assertIn("mmq-instance-${_t}.cu", tail)
        self.assertIn("target_sources(hero_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_f16_kq.cu)", tail)
        self.assertLess(tail.index("moe_f16_kq.cu"), tail.index("set_source_files_properties(${_hero_cu} PROPERTIES LANGUAGE HIP)"))


if __name__ == "__main__":
    unittest.main()
