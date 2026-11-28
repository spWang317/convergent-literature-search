import json
import tempfile
import unittest
from pathlib import Path

from litharness.records import EMPTY, FAILED, OK
from litharness.sources.kci import KciClient
from litharness.sources.openalex import PAGE_SIZE, OpenAlexClient, restore_abstract
from litharness.sources.redact import redact, redact_message
from tests.helpers import (FAKE_KEY, FakeKci, FakeOpenAlex, fixture_bytes, has_fixture, kci_detail_record, kci_record,
                           kci_reference_response, kci_response, nosleep, oa_work, query_of, static)


def kci(transport, **kw):
    return KciClient(FAKE_KEY, transport=transport, sleep=nosleep, pause=0, **kw)


def oa(transport, **kw):
    return OpenAlexClient(transport=transport, sleep=nosleep, pause=0, **kw)


class TestKci(unittest.TestCase):
    def test_parse_search_record(self):
        body = kci_response([kci_record("ART000000001", "산문시 연구", "초록이다.", eng_title="Prose poem")], 74)
        r = kci(static(body)).search_page("title", "산문시", 1)
        self.assertEqual((r.status, r.total, len(r.papers)), (OK, 74, 1))
        p = r.papers[0]
        self.assertEqual((p.paper_id, p.titles["english"], p.keywords, p.detail_loaded),
                         ("kci:ART000000001", "Prose poem", [], False))
        self.assertTrue(p.raw.startswith("<record>"))
        self.assertNotIn(FAKE_KEY, p.raw)

    def test_parse_detail_record(self):
        rec = kci_detail_record("ART000000002", "상세", "초록.", keywords=["산문시", "Topic Modeling"],
                                issn="1975-4701", category="공학 > 공학일반", journal_id="001653",
                                refs=[("가", ""), ("나", "ART001849058"), ("다", "")])
        r = kci(static(kci_response([rec], 1, api="articleDetail"))).detail("ART000000002")
        p = r.items[0]
        self.assertEqual((p.journal.issns, p.journal.registration, p.journal.categories, p.journal.source_journal_id),
                         (["1975-4701"], "등재", ["공학 > 공학일반"], "001653"))
        self.assertEqual(p.keywords, ["산문시", "Topic Modeling"])
        self.assertEqual([x.kci_id for x in p.references], ["", "ART001849058", ""])
        self.assertEqual(p.references[0].doi, "10.0/ref0")

    def test_reference_search_paged(self):
        pages = [kci_reference_response("ART1", [f"참고문헌 {i}" for i in range(100)], 130),
                 kci_reference_response("ART1", [f"참고문헌 {i}" for i in range(100, 130)], 130)]
        t = lambda url: (200, pages.pop(0))
        r = kci(t).references("ART1")
        self.assertEqual((r.status, r.total, len(r.items), r.items[-1].text), (OK, 130, 130, "참고문헌 129"))

    def test_broken_record_skipped_not_page_failure(self):
        good = kci_record("ART000000003", "정상", "초록.")
        broken = "<record><journalInfo><journal-name>x</journal-name></journalInfo></record>"
        r = kci(static(kci_response([broken, good], 2))).search_page("title", "x", 1)
        self.assertEqual((r.status, len(r.papers), r.broken_records), (OK, 1, 1))

    @unittest.skipUnless(has_fixture("kci_real_search_title_sanmunsi_p1.xml"), "실제 KCI 응답 없음")
    def test_parse_real_search_fixture(self):
        r = kci(static(fixture_bytes("kci_real_search_title_sanmunsi_p1.xml"))).search_page("title", "산문시", 1)
        self.assertEqual((r.status, r.total, len(r.papers)), (OK, 74, 5))
        p = r.papers[0]
        self.assertTrue(p.paper_id.startswith("kci:ART"))
        self.assertEqual((p.keywords, p.journal.issns, p.detail_loaded), ([], [], False))
        self.assertTrue(p.raw.startswith("<record>"))
        self.assertNotIn("<key>", p.raw)

    @unittest.skipUnless(has_fixture("kci_real_detail_ART002834024.xml") and
                         has_fixture("kci_real_detail_ART002980013.xml"), "실제 KCI 응답 없음")
    def test_parse_real_detail_fixtures(self):
        r = kci(static(fixture_bytes("kci_real_detail_ART002834024.xml"))).detail("ART002834024")
        p = r.items[0]
        self.assertEqual(p.journal.issns, ["1975-4701"])
        self.assertEqual(p.journal.registration, "등재")
        self.assertEqual(p.journal.categories, ["공학 > 공학일반"])
        self.assertIn("Topic Modeling", p.keywords)
        self.assertEqual(len(p.references), 17)
        self.assertEqual(sum(1 for x in p.references if x.kci_id), 4)
        r = kci(static(fixture_bytes("kci_real_detail_ART002980013.xml"))).detail("ART002980013")
        self.assertEqual(len(r.items[0].references), 45)
        self.assertEqual(sum(1 for x in r.items[0].references if x.kci_id), 9)

    @unittest.skipUnless(has_fixture("kci_real_references_ART002935374_p1.xml"), "실제 KCI 응답 없음")
    def test_reference_search_fixture(self):
        r = kci(static(fixture_bytes("kci_real_references_ART002935374_p1.xml"))).references("ART002935374", 10)
        self.assertEqual((r.total, len(r.items)), (28, 10))
        self.assertIn("Belin", r.items[0].text)

    def test_no_data_is_zero_not_failure(self):
        t = static(fixture_bytes("kci_search_nodata.xml"))
        r = kci(t).search("title", "없는검색어", 100)
        self.assertEqual((r.status, r.total, len(r.papers), len(t.urls)), (EMPTY, 0, 0, 1))

    def test_source_reported_error_fails_without_retry(self):
        t = static(fixture_bytes("kci_search_error.xml"))
        r = kci(t).search_page("title", "x", 1)
        self.assertEqual(r.status, FAILED)
        self.assertIn("검색 조건이 없습니다", r.error)
        self.assertEqual(len(t.urls), 1)

    def test_transient_failure_retried_twice(self):
        t = static(b"oops", status=503)
        r = kci(t).search_page("title", "x", 1)
        self.assertEqual((r.status, r.calls, len(t.urls)), (FAILED, 3, 3))

    def test_unreadable_response_retried(self):
        t = static(b"<not xml")
        self.assertEqual(kci(t).search_page("title", "x", 1).calls, 3)

    def test_retry_then_success(self):
        seq = [(503, b""), (200, fixture_bytes("kci_search_nodata.xml"))]
        r = kci(lambda u: seq.pop(0)).search_page("title", "x", 1)
        self.assertEqual((r.status, r.calls), (EMPTY, 2))

    def test_paging_and_page_failure_keeps_received(self):
        recs = [kci_record(f"ART{i:09d}", f"제목 {i}", "초록.") for i in range(250)]
        fake = FakeKci({("title", "산문시"): recs})
        r = kci(fake).search("title", "산문시", 1000)
        self.assertEqual((r.total, len(r.papers)), (250, 250))
        self.assertEqual([query_of(u)["page"] for u in fake.urls], ["1", "2", "3"])
        self.assertTrue(all(query_of(u)["displayCount"] == "100" for u in fake.urls))
        seq = [(200, fake(f"x?apiCode=articleSearch&title=산문시&displayCount=100&page=1&key={FAKE_KEY}")[1]),
               (503, b""), (503, b""), (503, b"")]
        r = kci(lambda u: seq.pop(0)).search("title", "산문시", 1000)
        self.assertEqual((r.status, len(r.papers)), (FAILED, 100))

    def test_key_never_written_or_shown(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeKci({("title", "산문시"): [kci_record("ART000000001", "산문시", "초록.")]})
            c = kci(fake, raw_dir=Path(d) / "raw")
            c.search("title", "산문시", 10)
            self.assertIn(FAKE_KEY, fake.urls[0])
            for f in (Path(d) / "raw").glob("*"):
                self.assertNotIn(FAKE_KEY.encode(), f.read_bytes())
            self.assertNotIn(FAKE_KEY, json.dumps(c.caller.log, ensure_ascii=False))
            self.assertNotIn(FAKE_KEY, repr(c))

    def test_network_error_message_masked(self):
        def boom(url):
            raise OSError(f"cannot open {url}")
        r = kci(boom).search_page("title", "x", 1)
        self.assertEqual(r.status, FAILED)
        self.assertNotIn(FAKE_KEY, r.error)

    def test_call_budget(self):
        c = kci(static(b"", 503), max_calls=2)
        r = c.search_page("title", "x", 1)
        self.assertEqual((r.status, c.caller.calls), (FAILED, 2))
        r = c.search_page("title", "y", 1)
        self.assertIn("호출 상한", r.error)

    def test_enrich_keeps_search_abstract_adds_detail(self):
        rec = kci_record("ART000000009", "제목", "검색 초록.")
        detail = rec.replace("<pub-year>", "<issn>1111-2222</issn><kci-registration>등재후보</kci-registration><pub-year>") \
            .replace("</abstract-group>", "</abstract-group><keyword-group><keyword>산문시</keyword></keyword-group>")
        c = kci(FakeKci({("title", "제목"): [rec]}, details={"ART000000009": detail}))
        p = c.search("title", "제목", 1).papers[0]
        merged, res = c.enrich(p)
        self.assertEqual((merged.keywords, merged.journal.issns, merged.journal.registration),
                         (["산문시"], ["1111-2222"], "등재후보"))
        self.assertEqual(merged.abstracts, p.abstracts)
        self.assertTrue(merged.detail_loaded)

    def test_detail_missing_id_is_empty(self):
        r = kci(FakeKci()).detail("ART999")
        self.assertEqual(r.status, EMPTY)

    def test_kci_match_abstracts_original_and_english_only(self):
        rec = kci_record("ART1", "t", "", foreign_abstract="Résumé seulement.")
        p = kci(static(f"<MetaData><outputData><result><total>1</total></result>{rec}</outputData></MetaData>".encode())
                ).search_page("title", "t").papers[0]
        self.assertFalse(p.has_abstract())


class TestRedact(unittest.TestCase):
    def test_body_redaction_keeps_other_site_key_param(self):
        body = json.dumps({"url": "http://x.asp?key=3664981", "n": 1})
        out = redact(body, [FAKE_KEY])
        self.assertEqual(json.loads(out)["url"], "http://x.asp?key=3664981")

    def test_message_redaction(self):
        self.assertIn("key=[KEY]", redact_message("https://x/?apiCode=a&key=abc123&page=1"))
        self.assertEqual(redact(f"<key>{FAKE_KEY}</key> {FAKE_KEY}", [FAKE_KEY]), "<key>[KEY]</key> [KEY]")


class TestOpenAlex(unittest.TestCase):
    def test_restore_abstract(self):
        self.assertEqual(restore_abstract({"b": [1], "a": [0, 2]}), "a b a")
        self.assertEqual(restore_abstract(None), "")

    def test_parse_real_fixture(self):
        r = oa(static(fixture_bytes("openalex_search_prose_poetry.json"))).search_page("search", "prose poetry", 1)
        self.assertEqual(r.status, OK)
        self.assertGreater(r.total, 1000)
        p = r.papers[0]
        self.assertTrue(p.paper_id.startswith("openalex:W"))
        self.assertTrue(p.keywords and p.has_abstract() and p.journal.categories)

    def test_zero_results(self):
        r = oa(static(fixture_bytes("openalex_search_zero.json"))).search("search", "zz", 50)
        self.assertEqual((r.status, r.total), (EMPTY, 0))

    def test_http_error_retries_and_fails(self):
        t = static(b'{"error":"x"}', 500)
        r = oa(t).search_page("search", "x", 1)
        self.assertEqual((r.status, len(t.urls)), (FAILED, 3))

    def test_select_and_no_personal_info(self):
        t = static(fixture_bytes("openalex_search_zero.json"))
        oa(t).search_page("search", "x", 1)
        q = query_of(t.urls[0])
        self.assertIn("abstract_inverted_index", q["select"])
        self.assertNotIn("mailto", q)
        self.assertNotIn("@", t.urls[0])

    def test_api_key_masked_in_log(self):
        t = static(fixture_bytes("openalex_search_zero.json"))
        c = oa(t, api_key="OAKEY-SECRET-1")
        c.search_page("search", "x", 1)
        self.assertIn("OAKEY-SECRET-1", t.urls[0])
        self.assertNotIn("OAKEY-SECRET-1", json.dumps(c.caller.log))

    def test_citing_fixture(self):
        t = static(fixture_bytes("openalex_cited_by.json"))
        r = oa(t).citing("W4243454657", limit=3)
        self.assertEqual((r.status, len(r.items)), (OK, 3))
        self.assertEqual(query_of(t.urls[0])["filter"], "cites:W4243454657")

    def test_referenced_uses_given_ids(self):
        works = [oa_work("W1", "a", "x"), oa_work("W2", "b", "y")]
        t = static(json.dumps({"meta": {"count": 2}, "results": works}).encode())
        r = oa(t).referenced("W9", referenced_ids=["W1", "W2"])
        self.assertEqual((r.status, len(r.items), len(t.urls)), (OK, 2, 1))
        self.assertTrue(query_of(t.urls[0])["filter"].startswith("openalex_id:W1|W2"))

    def test_journal_fixture(self):
        r = oa(static(fixture_bytes("openalex_source.json"))).journal("S1")
        self.assertEqual(r.status, OK)
        self.assertTrue(r.items[0]["name"])
        self.assertIn("topics", r.items[0])

    def test_paging(self):
        works = [oa_work(f"W{i}", f"t{i}", "a b") for i in range(230)]
        fake = FakeOpenAlex({"q": works})
        r = oa(fake).search("search", "q", 230)
        self.assertEqual((len(r.papers), len(fake.urls)), (230, -(-230 // PAGE_SIZE)))
        self.assertEqual(PAGE_SIZE, 50)
        self.assertTrue(all(f"per-page={PAGE_SIZE}" in u for u in fake.urls))


if __name__ == "__main__":
    unittest.main()
