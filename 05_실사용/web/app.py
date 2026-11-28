"""융합 분야 선행 연구 조사 하네스: 실사용 평가용 웹 앱.

하네스(04_구현/run.py)를 바꾸지 않고 하위 프로세스로 한 번에 하나씩 돌린다. 표준 라이브러리만 쓴다.

  python3 app.py serve [--port 8000]          # 127.0.0.1에서 띄움(서버에서는 앞에 HTTPS 프록시)
  python3 app.py add-code --label 지인A --runs 3 [--admin]
  python3 app.py codes                        # 코드 목록
  python3 app.py export                       # 피드백과 설문을 data/export/에 CSV로

환경 변수:
  APP_DATA        데이터 폴더(기본 web/data): app.db, 입력 카드, 실행 로그
  HARNESS_DIR     하네스 폴더(기본 ../../04_구현)
  APP_FAKE=1      하네스 대신 예시 결과를 흉내 내는 fake_run.py를 돌림(화면 시험용, 비용 없음)
  APP_TOTAL_USD   모든 실행을 합친 LLM 비용 상한(기본 30). 넘으면 대기열이 멈춤
  COOKIE_SECURE=1 HTTPS 뒤에서 쿠키에 Secure를 붙임
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
HARNESS = Path(os.environ.get("HARNESS_DIR", HERE.parents[1] / "04_구현")).resolve()
DATA = Path(os.environ.get("APP_DATA", HERE / "data")).resolve()
FAKE = os.environ.get("APP_FAKE") == "1"
RUNS = DATA / "fake_runs" if FAKE else HARNESS / "runs"
TOTAL_USD = float(os.environ.get("APP_TOTAL_USD", "30"))
COOKIE_SECURE = os.environ.get("COOKIE_SECURE") == "1"
RUN_TIMEOUT_SEC = 4200
TITLE = "융합 분야 선행 연구 조사 하네스"

sys.path.insert(0, str(HARNESS))
from litharness.items import ITEMS, VENUE_ITEM  # noqa: E402
from litharness.pool import BRANCH_KO, STAGE_KO  # noqa: E402

FIELDS = (  # (칸, 이름, 필수, 예시)
    ("target", "대상", True, "한국 대법원 판례"),
    ("target_field", "대상 분야", True, "법학"),
    ("data_and_representation", "자료와 표현", True, "대법원 판결문, 판례"),
    ("intended_method", "염두에 둔 방법", False, "네트워크 분석, 커뮤니티 탐지"),
    ("question", "물음", True, "판례 인용 네트워크로 법리가 바뀌는 시점을 찾아낼 수 있는가"),
    ("conditions", "조건", False, "2000년 이후 판례만"),
)
FIELD_HELP = {
    "target": "연구하려는 것",
    "target_field": "그 대상을 원래 연구해 온 분야 하나",
    "data_and_representation": "어떤 자료를 어떤 형태로 바꿔 볼지",
    "intended_method": "선택",
    "question": "연구를 시작할 때의 물음. 기대하는 결과는 넣지 않습니다",
    "conditions": "선택",
}
SOURCE_NOTE = "한국 관련 물음이면 한국 학술지(KCI)도 찾고, 아니면 해외 문헌(OpenAlex)만 찾습니다. 대상, 대상 분야, 자료와 표현 칸에 ‘한국’(또는 대한민국, 국내, 국어, 국문, Korea)이 있으면 늘 KCI도 찾고, 없으면 입력을 보고 판정합니다. 판정 결과는 결과 화면의 ‘비어 있는 곳’에 적힙니다."
FORM_GROUPS = (  # 입력 화면의 묶음: 대상 쪽과 방법 쪽을 나란히, 그 아래 물음과 조건
    ("대상 쪽: 무엇을 보나", ("target", "target_field")),
    ("방법 쪽: 어떻게 보나", ("data_and_representation", "intended_method")),
)
MAX_LEN = 300
LABELS = ("쓸모 있음", "틀림", "몰랐던 것")
VERDICT = {  # 판정 → (클래스, 설명)
    "받쳐짐": ("b-ok", "근거 문헌에 그 말이 있습니다."),
    "따라 나옴": ("b-follow", "근거 문헌들을 합치면 나오는 말입니다."),
    "일부만": ("b-part", "문장의 일부만 근거에 있습니다. 나머지는 직접 확인하세요."),
    "근거 없음": ("b-bad", "쓰는 규칙을 어겨 대조하지 않은 문장입니다. 믿지 마세요."),
}
STAGE_ORDER = ("S1", "method", "target_theory", "bridge", "premise", "criteria", "S3", "S5", "S6", "assemble")
STAGE_USER = {"S1": "물음 나누기", "S3": "근거 확인", "S5": "답 쓰기", "S6": "답 대조", "assemble": "결과 정리",
              **{b: f"{k} 갈래 검색" for b, k in BRANCH_KO.items()}}
SURVEY = (("missing", "당연히 나와야 하는데 빠진 문헌이나 주제"),
          ("reuse", "연구를 시작할 때 이 결과를 다시 쓰겠는가, 그 이유"),
          ("regret", "가장 아쉬운 점 하나"))

# ---------------------------------------------------------------- 저장소

_lock = threading.Lock()


def db() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA / "app.db", timeout=30)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS codes(code TEXT PRIMARY KEY, label TEXT, max_runs INT, admin INT, created REAL);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, code TEXT, card TEXT, status TEXT, run_id TEXT,
            created REAL, started REAL, finished REAL, cost REAL, note TEXT);
        CREATE TABLE IF NOT EXISTS feedback(job_id TEXT, target TEXT, label TEXT, on_ INT, ts REAL,
            PRIMARY KEY(job_id, target, label));
        CREATE TABLE IF NOT EXISTS survey(job_id TEXT PRIMARY KEY, missing TEXT, reuse TEXT, regret TEXT, ts REAL);
        """)


def code_row(code: str | None):
    if not code:
        return None
    with db() as con:
        return con.execute("SELECT * FROM codes WHERE code=?", (code,)).fetchone()


def used_runs(code: str) -> int:
    with db() as con:  # 시스템 탓으로 끝난 실행(failed, invalid)은 세지 않는다
        return con.execute("SELECT COUNT(*) FROM jobs WHERE code=? AND status IN ('queued','running','done')",
                           (code,)).fetchone()[0]


def spent_usd() -> float:
    with db() as con:
        return con.execute("SELECT COALESCE(SUM(cost),0) FROM jobs").fetchone()[0]


# ---------------------------------------------------------------- 실행 대기열


def _new_run_dir(before: set[str]) -> Path | None:
    if not RUNS.exists():
        return None
    new = [p for p in RUNS.iterdir() if p.is_dir() and p.name not in before]
    return max(new, key=lambda p: p.stat().st_mtime) if new else None


def _set(job_id: str, **kw) -> None:
    with _lock, db() as con:
        con.execute(f"UPDATE jobs SET {', '.join(f'{k}=?' for k in kw)} WHERE id=?", (*kw.values(), job_id))


def run_job(job) -> None:
    job_id = job["id"]
    cards = DATA / "cards"
    logs = DATA / "logs"
    cards.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    card_path = cards / f"{job_id}.json"
    card_path.write_text(job["card"], encoding="utf-8")
    script = HERE / "fake_run.py" if FAKE else HARNESS / "run.py"
    cmd = [sys.executable, str(script), str(card_path)]
    if FAKE:
        cmd += ["--runs", str(RUNS), "--example", str(HERE / "example")]
    RUNS.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in RUNS.iterdir()}
    _set(job_id, status="running", started=time.time())
    with open(logs / f"{job_id}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=HARNESS, stdout=log, stderr=subprocess.STDOUT)
        run_dir = None
        t0 = time.time()
        while proc.poll() is None:
            if run_dir is None:
                run_dir = _new_run_dir(before)
                if run_dir:
                    _set(job_id, run_id=run_dir.name)
            if time.time() - t0 > RUN_TIMEOUT_SEC:
                proc.kill()
                break
            time.sleep(2)
    run_dir = run_dir or _new_run_dir(before)
    cost = None
    status, note = "failed", ""
    if run_dir:
        _set(job_id, run_id=run_dir.name)
        try:
            cost = json.loads((run_dir / "llm_cost_summary.json").read_text())["total"]["cost_usd"]
        except Exception:
            pass
        outcome = {}
        try:
            outcome = json.loads((run_dir / "outcome.json").read_text())
        except Exception:
            pass
        if (run_dir / "result.json").exists() and outcome.get("valid", True):
            status = "done"
        elif not outcome.get("valid", True):
            status, note = "invalid", "실행 중 서버가 멈춰 결과를 쓰지 않음"
        else:
            note = "결과 파일이 없음"
    else:
        note = f"실행이 시작되지 않음(종료 코드 {proc.returncode})"
    _set(job_id, status=status, finished=time.time(), cost=cost, note=note)


def worker() -> None:
    while True:
        try:
            with db() as con:
                running = con.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone()
                nxt = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
            if not running and nxt and spent_usd() < TOTAL_USD:
                run_job(nxt)
        except Exception as e:  # 대기열이 죽지 않게
            print(f"worker: {type(e).__name__}", file=sys.stderr)
        time.sleep(2)


def recover() -> None:
    with db() as con:
        con.execute("UPDATE jobs SET status='failed', note='서버가 다시 시작되어 중단됨' WHERE status='running'")


# ---------------------------------------------------------------- 화면

e = html.escape


def nav_html(code) -> str:
    nav = '<a href="/">융합 분야 문헌 찾기</a><a href="/guide">안내 및 설명</a><a href="/mine">내 조사</a><a href="/example">예시</a>'
    if code:
        nav += '<form method="post" action="/logout" style="margin:0"><button class="ghost" style="padding:2px 10px">나가기</button></form>'
    return f'<header class="top"><div><strong><a href="/" style="color:inherit">{TITLE}</a></strong>{nav}</div></header>'


def page(title: str, body: str, code=None, refresh: int | None = None) -> str:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">{meta}
<title>{e(title)}</title>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="/static/app.css"></head><body>
{nav_html(code)}
<main>{body}</main></body></html>"""


def login_page(err: str = "") -> str:
    body = f"""<h1>{TITLE}</h1>
<p class="muted">연구를 시작하기 전에, 물음에 답하려면 무엇을 읽어야 하는지 조사합니다. 처음이면 <a href="/guide">안내 및 설명</a>을 먼저 봐 주세요.</p>
{f'<div class="err">{e(err)}</div>' if err else ''}
<div class="card"><form method="post" action="/login">
<label for="code">접근 코드</label><input type="text" id="code" name="code" autocomplete="off" required>
<p style="margin-top:12px"><button>들어가기</button></p></form></div>"""
    return page(TITLE, body)


def card_form(values: dict | None = None) -> str:
    values = values or {}
    spec = {k: (name, req, ex) for k, name, req, ex in FIELDS}

    def field(k: str) -> str:
        name, req, ex = spec[k]
        v = e(values.get(k, ""))
        attrs = f'id="{k}" name="{k}" maxlength="{MAX_LEN}" placeholder="예: {e(ex)}"' + (" required" if req else "")
        box = f"<textarea {attrs}>{v}</textarea>" if k == "question" else f'<input type="text" {attrs} value="{v}">'
        return f'<label for="{k}">{name} <small>{e(FIELD_HELP[k])}</small></label>{box}'

    grouped = {k for _, ks in FORM_GROUPS for k in ks}
    boxes = "".join(f'<fieldset class="grp"><legend>{e(title)}</legend>{"".join(field(k) for k in ks)}</fieldset>'
                    for title, ks in FORM_GROUPS)
    rest = "".join(field(k) for k, *_ in FIELDS if k not in grouped)
    return f'<div class="grps">{boxes}</div><p class="muted note-src">{e(SOURCE_NOTE)}</p>{rest}'


STATUS_KO = {"queued": "대기", "running": "도는 중", "done": "끝남", "failed": "실패", "invalid": "무효"}


def job_rows(jobs, admin: bool) -> str:
    if not jobs:
        return '<p class="muted">아직 없습니다.</p>'
    fb, sv = {}, set()
    if admin:
        with db() as con:
            fb = dict(con.execute("SELECT job_id, COUNT(*) FROM feedback WHERE on_=1 GROUP BY job_id").fetchall())
            sv = {r[0] for r in con.execute("SELECT job_id FROM survey").fetchall()}
    head = "<tr><th>물음</th>" + ("<th>코드</th>" if admin else "") + "<th>상태</th><th>넣은 때</th>"
    head += "<th>달러</th><th>피드백</th><th>설문</th><th>실행</th></tr>" if admin else "</tr>"
    rows = []
    for j in jobs:
        r = (f'<tr><td><a href="/job/{j["id"]}">{e(json.loads(j["card"]).get("question", ""))}</a></td>'
             + (f'<td>{e(j["label"] or "")}</td>' if admin else "")
             + f'<td>{STATUS_KO.get(j["status"], j["status"])}</td>'
             + f'<td>{time.strftime("%m-%d %H:%M", time.localtime(j["created"]))}</td>')
        if admin:
            r += (f'<td>{"" if j["cost"] is None else format(j["cost"], ".2f")}</td><td>{fb.get(j["id"], 0)}</td>'
                  f'<td>{"예" if j["id"] in sv else ""}</td><td class="muted">{e(j["run_id"] or "")}</td>')
        rows.append(r + "</tr>")
    return f'<div style="overflow-x:auto"><table>{head}{"".join(rows)}</table></div>'


def home_page(code, err: str = "", values: dict | None = None) -> str:
    left = code["max_runs"] - used_runs(code["code"])
    form = (f"""<div class="card"><form method="post" action="/run">{card_form(values)}
<p style="margin-top:16px"><button>조사 시작</button> <span class="muted">약 10분 걸립니다. 창을 닫아도 계속되고, 결과는 <a href="/mine">내 조사</a>에 남습니다.</span></p></form></div>"""
            if left > 0 else '<div class="info">쓸 수 있는 횟수를 다 썼습니다. 더 필요하면 운영자에게 말해 주세요.</div>')
    body = f"""<h1>융합 분야 문헌 찾기</h1>
<p>한 분야가 연구해 온 대상을 다른 분야의 방법으로 보려는 물음을 넣습니다. 예를 들어 법학이 다뤄 온 판례를 공학의 네트워크 분석으로 보려는 물음입니다. 그 물음에 답하려면 무엇을 읽어야 하는지(쓸 방법, 대상 분야의 논의, 이미 해 본 연구, 검증 기준)를 찾아 정리합니다.</p>
<p class="muted">남은 횟수 {max(left, 0)}번. 회색 글씨는 예시입니다. 자세한 설명은 <a href="/guide">안내 및 설명</a>, 결과가 어떻게 나오는지는 <a href="/example">예시</a>에 있습니다.</p>
{f'<div class="err">{e(err)}</div>' if err else ''}{form}"""
    return page(TITLE, body, code)


def mine_page(code) -> str:
    admin = bool(code["admin"])
    with db() as con:
        if admin:
            jobs = con.execute("SELECT j.*, c.label FROM jobs j LEFT JOIN codes c ON j.code=c.code ORDER BY created DESC").fetchall()
        else:
            jobs = con.execute("SELECT *, NULL AS label FROM jobs WHERE code=? ORDER BY created DESC", (code["code"],)).fetchall()
    note = (f'<p class="muted">관리 코드라 모든 사람의 조사가 보입니다. 쓴 비용 {spent_usd():.2f}달러 / 상한 {TOTAL_USD:.0f}달러'
            f'{" (흉내 실행)" if FAKE else ""}.</p>' if admin else "")
    return page(TITLE, f"<h1>내 조사</h1>{note}{job_rows(jobs, admin)}", code)


def _stage_progress(run_dir: Path | None) -> str:
    done = {}
    if run_dir and (run_dir / "pool.jsonl").exists():
        for line in (run_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("kind") == "done":
                done[d.get("tag")] = d.get("content", {}).get("status")
    items = []
    for s in STAGE_ORDER:
        if s in done:
            items.append(f'<li><span class="d">✓</span> {STAGE_USER[s]}</li>')
        else:
            items.append(f'<li><span class="w">·</span> <span class="muted">{STAGE_USER[s]}</span></li>')
    return f'<ul class="steps">{"".join(items)}</ul>'


def job_wait_page(code, job) -> str:
    card = json.loads(job["card"])
    if job["status"] == "queued":
        with db() as con:
            ahead = con.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running') AND created<?",
                                (job["created"],)).fetchone()[0]
        state = f"대기 중입니다. 앞에 {ahead}개가 있습니다(하나에 약 10분)."
        prog = ""
    else:
        mins = int((time.time() - (job["started"] or time.time())) // 60)
        state = f"조사 중입니다. {mins}분 지났습니다."
        prog = _stage_progress(RUNS / job["run_id"] if job["run_id"] else None)
    body = f"""<h1>{e(card.get('question', ''))}</h1><div class="info">{state} 이 페이지는 저절로 새로 고쳐집니다.</div>{prog}"""
    return page(TITLE, body, code, refresh=15)


def _bib(ev: dict) -> str:
    b = ev.get("bibliography") or {}
    authors = ", ".join((b.get("authors") or [])[:3]) + (" 외" if len(b.get("authors") or []) > 3 else "")
    journal = b.get("journal")
    journal = journal.get("name") if isinstance(journal, dict) else journal
    doi = b.get("doi") or ""
    link = f' <a href="{e(doi)}" target="_blank" rel="noopener">DOI</a>' if doi.startswith("http") else ""
    meta = " · ".join(x for x in (authors, str(b.get("year") or ""), journal or "", ev.get("source") or "") if x)
    return f'<span class="t">{e(b.get("title", ""))}</span>{link}<br><span class="m">{e(meta)}</span>'


def _fb(target: str, state: dict, job_id: str | None) -> str:
    if not job_id:
        return ""
    btns = "".join(f'<button type="button" data-t="{e(target)}" data-l="{l}" aria-pressed='
                   f'"{"true" if state.get((target, l)) else "false"}">{l}</button>' for l in LABELS)
    return f'<div class="fb">{btns}</div>'


def _paper(eid: str, ev: dict, state: dict, job_id: str | None) -> str:
    quotes = "".join(f'<div class="quote">“{e(q)}”</div>' for q in ev.get("quotes") or [])
    return (f'<li><div class="bib">{_bib(ev)}</div><details><summary>초록에서 가져온 근거 문장</summary>{quotes}'
            f'<div class="quote">뜻풀이: {e(ev.get("paraphrase", ""))}</div></details>{_fb("e:" + eid, state, job_id)}</li>')


def _anchor(no: str) -> str:
    return "s-" + no.replace(".", "-")


def render_result(result: dict, card: dict, state: dict, job_id: str | None) -> str:
    ev = result.get("evidence") or {}
    out = ['<div class="card"><table>']
    for k, name, _, _ in FIELDS:
        if card.get(k):
            out.append(f"<tr><td style='white-space:nowrap'>{name}</td><td>{e(card[k])}</td></tr>")
    out.append("</table></div>")
    tip = "문장 끝 표시에 마우스를 올리면 뜻이 나옵니다."
    if job_id:
        tip += " 문장과 문헌마다 해당하는 버튼을 눌러 주세요(누른 것은 바로 저장됩니다)."
    out.append(f'<p class="muted">{tip}</p>')
    for item, title, _ in ITEMS:
        if item == VENUE_ITEM:
            continue
        out.append(f"<h2>{item}. {e(title)}</h2>")
        sents = result["items"].get(item) or []
        if not sents:
            out.append('<p class="muted">(없음)</p>')
        for s in sents:
            no = s.get("no", "")
            badges = []
            if s.get("flag"):
                cls, tip = VERDICT.get(s["flag"], ("b-bad", ""))
                badges.append(f'<span class="badge {cls}" title="{e(tip)}">{e(s["flag"])}</span>')
            chk = s.get("check")
            if chk:
                cls, tip = VERDICT.get(chk["verdict"], ("b-bad", "답 대조에서 맞지 않았습니다."))
                badges.append(f'<span class="badge {cls}" title="{e(tip)}">{e(chk["verdict"])}</span>')
            refs = [c for c in s.get("cites") or [] if re.fullmatch(r"\d+\.\d+", c)]
            refs_html = "".join(f'<a class="ref" href="#{_anchor(c)}">→ {c}</a>' for c in refs)
            papers = [c for c in s.get("cites") or [] if c in ev]
            cites = f'<ul class="cites">{"".join(_paper(c, ev[c], state, job_id) for c in papers)}</ul>' if papers else ""
            fb = "" if s.get("rule") else _fb("s:" + no, state, job_id)
            out.append(f'<div class="sent{" rule" if s.get("rule") else ""}" id="{_anchor(no)}"><span class="no">{e(no)}</span>'
                       f'{e(s.get("text", ""))} {" ".join(badges)}{refs_html}{fb}{cites}</div>')
    dropped = result.get("dropped_sentences") or []
    if dropped:
        rows = "".join(f'<div class="quote">{e(d.get("text", ""))}<br><span class="m">빠진 까닭: {e(d.get("reason", ""))}</span></div>'
                       for d in dropped)
        out.append(f"<details><summary>답 대조에서 빠진 문장 {len(dropped)}개 보기</summary>{rows}</details>")
    unused = result.get("unused_passed") or {}
    n = sum(len(v) for v in unused.values())
    if n:
        out.append(f"<h2>부록. 근거로 통과했지만 답에 쓰지 않은 문헌 {n}편</h2>")
        out.append('<p class="muted">놓친 문헌이 있는지 볼 때 여기를 보세요.</p>')
        for b, by in unused.items():
            lis = "".join(_paper(eid, by[eid], state, job_id) for eid in sorted(by))
            out.append(f'<details><summary>{e(BRANCH_KO.get(b, b))} 갈래 {len(by)}편</summary><ul class="cites">{lis}</ul></details>')
    if result.get("attribution"):
        out.append(f'<p class="muted" style="margin-top:32px">{e(result["attribution"])}</p>')
    return "\n".join(out)


FB_JS = """<script>
document.addEventListener('click', async ev => {
  const b = ev.target.closest('.fb button'); if (!b) return;
  const on = b.getAttribute('aria-pressed') !== 'true';
  b.setAttribute('aria-pressed', on);
  try {
    const r = await fetch('/fb', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({job: document.body.dataset.job, target: b.dataset.t, label: b.dataset.l, on})});
    if (!r.ok) throw 0;
  } catch (_) { b.setAttribute('aria-pressed', !on); }
});
</script>"""


def job_result_page(code, job) -> str:
    run_dir = RUNS / job["run_id"]
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    card = json.loads(job["card"])
    with db() as con:
        state = {(r["target"], r["label"]): r["on_"] for r in
                 con.execute("SELECT * FROM feedback WHERE job_id=?", (job["id"],)).fetchall()}
        sv = con.execute("SELECT * FROM survey WHERE job_id=?", (job["id"],)).fetchone()
    survey = "".join(f'<label for="{k}">{i}. {q}</label><textarea id="{k}" name="{k}" maxlength="2000">'
                     f'{e(sv[k] if sv and sv[k] else "")}</textarea>' for i, (k, q) in enumerate(SURVEY, 1))
    saved = '<div class="info">저장했습니다. 고맙습니다.</div>' if sv else ""
    body = (f"<h1>{e(card.get('question', ''))}</h1>" + render_result(result, card, state, job["id"]) +
            f'<h2>마지막으로 세 가지만</h2>{saved}<div class="card"><form method="post" action="/survey/{job["id"]}">'
            f'{survey}<p style="margin-top:12px"><button>저장</button></p></form></div>')
    return page(TITLE, body, code).replace("<body>", f'<body data-job="{e(job["id"])}">', 1).replace(
        "</body>", FB_JS + "</body>")


def job_fail_page(code, job) -> str:
    body = (f"<h1>{e(json.loads(job['card']).get('question', ''))}</h1>"
            f'<div class="err">{STATUS_KO.get(job["status"])}: {e(job["note"] or "")}. 이 실행은 남은 횟수에서 빼지 않았습니다. 다시 넣어 주세요.</div>')
    return page(TITLE, body, code)


def example_page(code) -> str:
    result = json.loads((HERE / "example" / "result.json").read_text(encoding="utf-8"))
    card = json.loads((HERE / "example" / "card.json").read_text(encoding="utf-8"))
    body = (f"<h1>예시 결과: {e(card.get('question', ''))}</h1>"
            '<div class="info">실제로 돌린 결과입니다. 이 화면에서는 피드백 버튼이 없습니다.</div>' +
            render_result(result, card, {}, None))
    return page(TITLE, body, code)


# ---------------------------------------------------------------- 요청 처리


class App(BaseHTTPRequestHandler):
    server_version = "harness"

    def log_message(self, fmt, *args):  # 접근 기록에 쿠키·본문을 남기지 않는다
        sys.stderr.write(f"{self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}\n")

    def _code(self):
        c = SimpleCookie(self.headers.get("Cookie", ""))
        return code_row(c["hc"].value) if "hc" in c else None

    def _send(self, body: str | bytes, status=200, ctype="text/html; charset=utf-8", headers=()):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, to: str, headers=()):
        self.send_response(303)
        self.send_header("Location", to)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", "0")
        self.end_headers()

    @staticmethod
    def _cookie(code: str) -> str:
        # Lax: 카톡·메일에서 링크를 눌러 들어온 첫 요청에도 쿠키가 실린다
        return f"hc={code}; Path=/; HttpOnly; SameSite=Lax; Max-Age=7776000" + ("; Secure" if COOKIE_SECURE else "")

    def _form(self) -> dict:
        n = min(int(self.headers.get("Content-Length", 0)), 100_000)
        raw = self.rfile.read(n).decode("utf-8", "replace")
        return {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()}

    def _job(self, job_id: str, code):
        with db() as con:
            j = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if j and (j["code"] == code["code"] or code["admin"]):
            return j
        return None

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/static/app.css":
            return self._send((HERE / "static" / "app.css").read_bytes(), ctype="text/css; charset=utf-8")
        m = re.fullmatch(r"/c/([A-Za-z0-9_-]{4,40})", path)
        if m:  # 사람마다 보내는 링크: 코드가 맞으면 로그인한 채로 문헌 찾기를 연다
            c = code_row(m.group(1))
            if not c:
                return self._send(login_page("링크의 코드가 맞지 않습니다."), status=403)
            return self._redirect("/", [("Set-Cookie", self._cookie(c["code"]))])
        code = self._code()
        if path == "/guide":
            guide = (HERE / "static" / "guide.html").read_text(encoding="utf-8")
            return self._send(guide.replace("<!--NAV-->", nav_html(code), 1))
        if path == "/example":
            return self._send(example_page(code))
        if not code:
            return self._send(login_page())
        if path == "/":
            return self._send(home_page(code))
        if path == "/mine":
            return self._send(mine_page(code))
        if path == "/admin":
            return self._redirect("/mine")
        m = re.fullmatch(r"/job/([A-Za-z0-9_-]+)", path)
        if m and (job := self._job(m.group(1), code)):
            if job["status"] in ("queued", "running"):
                return self._send(job_wait_page(code, job))
            if job["status"] == "done":
                return self._send(job_result_page(code, job))
            return self._send(job_fail_page(code, job))
        return self._send(page(TITLE, "<p>없는 페이지입니다.</p>", code), status=404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/login":
            f = self._form()
            c = code_row(f.get("code", "").strip())
            if not c:
                return self._send(login_page("코드가 맞지 않습니다."), status=403)
            return self._redirect("/", [("Set-Cookie", self._cookie(c["code"]))])
        if path == "/logout":
            return self._redirect("/", [("Set-Cookie", "hc=; Path=/; Max-Age=0")])
        code = self._code()
        if not code:
            return self._send("코드가 필요합니다.", status=403, ctype="text/plain; charset=utf-8")
        if path == "/run":
            f = self._form()
            card = {k: f.get(k, "").strip()[:MAX_LEN] for k, *_ in FIELDS}
            missing = [name for k, name, req, _ in FIELDS if req and not card[k]]
            if missing:
                return self._send(home_page(code, f"빈 칸: {', '.join(missing)}", card), status=400)
            if used_runs(code["code"]) >= code["max_runs"]:
                return self._send(home_page(code, "쓸 수 있는 횟수를 다 썼습니다."), status=400)
            card["excluded_fields"] = []
            job_id = time.strftime("%Y%m%d%H%M%S") + "-" + secrets.token_hex(3)
            with _lock, db() as con:
                con.execute("INSERT INTO jobs(id, code, card, status, created) VALUES(?,?,?,?,?)",
                            (job_id, code["code"], json.dumps(card, ensure_ascii=False), "queued", time.time()))
            return self._redirect(f"/job/{job_id}")
        if path == "/fb":
            n = min(int(self.headers.get("Content-Length", 0)), 10_000)
            try:
                d = json.loads(self.rfile.read(n))
                job = self._job(str(d["job"]), code)
                assert job and job["status"] == "done" and d["label"] in LABELS
                assert re.fullmatch(r"[se]:[A-Za-z0-9_.\-]{1,80}", d["target"])
            except Exception:
                return self._send("잘못된 요청", status=400, ctype="text/plain; charset=utf-8")
            with _lock, db() as con:
                con.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?,?,?)",
                            (job["id"], d["target"], d["label"], 1 if d["on"] else 0, time.time()))
            return self._send("ok", ctype="text/plain; charset=utf-8")
        m = re.fullmatch(r"/survey/([A-Za-z0-9_-]+)", path)
        if m and (job := self._job(m.group(1), code)) and job["status"] == "done":
            f = self._form()
            with _lock, db() as con:
                con.execute("INSERT OR REPLACE INTO survey VALUES(?,?,?,?,?)",
                            (job["id"], *(f.get(k, "")[:2000] for k, _ in SURVEY), time.time()))
            return self._redirect(f"/job/{job['id']}#s-done")
        return self._send("없는 요청", status=404, ctype="text/plain; charset=utf-8")


# ---------------------------------------------------------------- 명령


def export() -> Path:
    out = DATA / "export"
    out.mkdir(parents=True, exist_ok=True)
    with db() as con:
        for table in ("jobs", "feedback", "survey"):
            rows = con.execute(f"SELECT * FROM {table}").fetchall()
            with open(out / f"{table}.csv", "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                if rows:
                    w.writerow(rows[0].keys())
                    w.writerows([tuple(r) for r in rows])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    a = sub.add_parser("add-code")
    a.add_argument("--label", required=True, help="누구 코드인지 운영자만 보는 표시(이름 대신 별칭)")
    a.add_argument("--runs", type=int, default=3)
    a.add_argument("--admin", action="store_true")
    sub.add_parser("codes")
    sub.add_parser("export")
    args = ap.parse_args(argv)
    init_db()
    if args.cmd == "add-code":
        code = secrets.token_urlsafe(6)
        with db() as con:
            con.execute("INSERT INTO codes VALUES(?,?,?,?,?)", (code, args.label, args.runs, int(args.admin), time.time()))
        print(code)
    elif args.cmd == "codes":
        with db() as con:
            for r in con.execute("SELECT * FROM codes ORDER BY created"):
                print(r["code"], r["label"], f"{used_runs(r['code'])}/{r['max_runs']}", "관리" if r["admin"] else "")
    elif args.cmd == "export":
        print(export())
    else:
        recover()
        threading.Thread(target=worker, daemon=True).start()
        print(f"http://{args.host}:{args.port} (하네스 {HARNESS}, {'흉내 실행' if FAKE else '실제 실행'})")
        ThreadingHTTPServer((args.host, args.port), App).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
