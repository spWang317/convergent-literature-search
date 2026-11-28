import html
import unittest
import xml.etree.ElementTree as ET

from litharness.textnorm import doi_key, normalize, quote_in, term_key, title_key, word_count
from tests.helpers import FIXTURES, has_fixture


class TestNormalize(unittest.TestCase):
    def test_char_refs_single_and_double(self):
        self.assertEqual(normalize("&#51060;&#48120;&#51648;"), "이미지")
        self.assertEqual(normalize("&amp;#51060;&amp;#48120;"), "이미")
        self.assertEqual(normalize("A &amp;amp; B"), "A & B")
        self.assertTrue(quote_in("이미지", ["&amp;#51060;&amp;#48120;&amp;#51648;"]))   # 두 겹 참조

    def test_quotes_unified(self):
        self.assertEqual(normalize("“시”와 ‘산문’"), "\"시\"와 '산문'")
        self.assertTrue(quote_in("don't", ["donʼt"]))      # U+02BC
        self.assertTrue(quote_in("'a'", ["‵a‵"]))     # U+2035

    def test_middle_dot_variants_before_nfkc(self):
        variants = ["문학·예술", "문학・예술", "문학･예술", "문학ㆍ예술", "문학‧예술",
                    "문학ᆞ예술", "문학⸱예술", "문학·예술", "문학⋅예술"]
        self.assertEqual({normalize(v) for v in variants}, {"문학·예술"})

    def test_bullet_is_not_middle_dot(self):
        self.assertFalse(quote_in("문학•예술", ["문학·예술"]))

    def test_nfkc_fullwidth_and_compat_hanja(self):
        self.assertEqual(normalize("ＡＢＣ　１２３"), "ABC 123")
        self.assertEqual(normalize("禮裝"), "禮裝")

    def test_zero_width_and_soft_hyphen_and_whitespace(self):
        self.assertEqual(normalize("산​문﻿시\n\t는　 시다 "), "산문시 는 시다")
        self.assertTrue(quote_in("산문시", ["산­문시"]))

    def test_angle_brackets_kept_case_kept(self):
        self.assertEqual(normalize("&lt;광장&gt;의 개작"), "<광장>의 개작")
        self.assertFalse(quote_in("prose poetry", ["Prose poetry"]))

    def test_empty_quote_never_matches(self):
        self.assertFalse(quote_in("", ["아무 초록"]))
        self.assertFalse(quote_in("   ", ["아무 초록"]))

    def test_kci_style_char_refs_left_after_xml_parse(self):
        xml = "<a><![CDATA[&#51060;&#48120;&#51648; &#44160;&#49353;은 어렵다.]]></a>"
        text = ET.fromstring(xml).text
        self.assertIn("&#", text)                         # CDATA 안의 참조는 파싱 뒤에도 남는다
        self.assertTrue(quote_in("이미지 검색은", [text]))

    @unittest.skipUnless(has_fixture("kci_real_search_ART002894929.xml"), "실제 KCI 응답 없음")
    def test_real_kci_abstract_with_char_refs(self):
        root = ET.parse(FIXTURES / "kci_real_search_ART002894929.xml").getroot()
        original = next(a.text for a in root.iter("abstract") if a.get("lang") == "original")
        self.assertIn("&#", original)
        self.assertTrue(quote_in(html.unescape(original)[:30], [original]))

    def test_keys(self):
        self.assertEqual(title_key("Prose Poetry: A Study"), title_key("prose poetry — a study"))
        self.assertEqual(doi_key("http://dx.doi.org/10.5762/KAIS.2022.23.4.26"), "10.5762/kais.2022.23.4.26")
        self.assertEqual(doi_key("https://doi.org/10.1/ABC"), doi_key("doi: 10.1/abc"))
        self.assertEqual(term_key("Topic  Modeling"), term_key("topic modeling"))
        self.assertEqual(word_count("dynamic  time warping"), 3)


if __name__ == "__main__":
    unittest.main()
