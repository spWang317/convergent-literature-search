"""문서 풀: 단계들이 문서를 올리고 가져가는 한 곳.

- 문서는 표시(종류·갈래 또는 완료·단계), ID, 내용, 만든 단계, 시각을 가진다. 올린 문서는 고치지 않는다.
  내용은 올릴 때 JSON으로 굳혀 두고, 가져갈 때마다 새 사본을 준다.
- 어느 단계가 무엇을 올리는지(POSTS), 무엇을 가져가는지(SUBSCRIPTIONS), 언제 시작하는지(START)는
  설계 문서 풀 탭의 두 표를 옮긴 것이다.
- 한 단계의 완료가 올라가면 그 단계는 닫힌다. 닫힌 단계가 더 올리려 하면 거절한다.
- 시간 상한을 넘긴 단계에는 규칙이 "시간 초과" 완료를 대신 올리고 그때까지의 수를 적는다.
- 시간 상한은 잠자기 동안 멈추는 시계(timer_clock, 기본 time.monotonic)로 잰다. 문서 시각은 벽시계(clock)다.
"""
from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

# 갈래 ----------------------------------------------------------------------
METHOD, TARGET, BRIDGE, PREMISE, CRITERIA = "method", "target_theory", "bridge", "premise", "criteria"
BRANCHES = (METHOD, TARGET, BRIDGE, PREMISE, CRITERIA)
BRANCH_KO = {METHOD: "방법", TARGET: "대상 이론", BRIDGE: "다리", PREMISE: "전제", CRITERIA: "판정"}
NA_FORBIDDEN = (TARGET, BRIDGE)

# 단계 ----------------------------------------------------------------------
S0, S1, S3, S4, S5, S6, ASSEMBLE = "S0", "S1", "S3", "S4", "S5", "S6", "assemble"
STAGES = (S0, S1) + BRANCHES + (S3, S4, S5, S6, ASSEMBLE)
STAGE_KO = {S0: "S0", S1: "S1", S3: "S3", S4: "S4", S5: "S5", S6: "S6", ASSEMBLE: "결과 조립", **BRANCH_KO}
RULE = "rule"   # 규칙이 단계 대신 올린 문서의 만든 단계

# 문서 종류 -------------------------------------------------------------------
INPUT_CARD, MEMO, TERMS, EVIDENCE, CHECK = "input_card", "memo", "terms", "evidence", "check"
VENUE, ANSWER, ANSWER_CHECK, DONE, RESULT = "venue", "answer", "answer_check", "done", "result"
SKELETON = "answer_skeleton"   # 답뼈대: S5가 LLM을 부르기 전에 올리는 규칙 부분(2~5항 규칙 문장, 7항)
KIND_KO = {INPUT_CARD: "입력카드", MEMO: "위임메모", TERMS: "용어표", EVIDENCE: "근거", CHECK: "근거확인",
           VENUE: "게재지후보", ANSWER: "답", SKELETON: "답뼈대", ANSWER_CHECK: "답확인", DONE: "완료",
           RESULT: "결과"}
BRANCHED_KINDS = (MEMO, TERMS, EVIDENCE)

# 완료 상태 -------------------------------------------------------------------
ST_OK, ST_NA, ST_EMPTY, ST_TIMEOUT, ST_FAILED = "정상", "해당 없음", "결과 없음", "시간 초과", "실패"
DONE_STATUSES = (ST_OK, ST_NA, ST_EMPTY, ST_TIMEOUT, ST_FAILED)

# 올림 표: 단계 → 올릴 수 있는 종류. 완료는 자기 단계의 것만(해당 없음 갈래의 완료는 S1이 올림).
POSTS = {
    S0: {INPUT_CARD, DONE},
    S1: {MEMO, DONE},
    **{b: {TERMS, EVIDENCE, DONE} for b in BRANCHES},
    S3: {CHECK, EVIDENCE, DONE},       # 근거: 다른 갈래의 질문에 답하는 근거를 그 갈래로 옮긴 것
    S4: {VENUE, DONE},
    S5: {SKELETON, ANSWER, DONE},
    S6: {ANSWER_CHECK, DONE},
    ASSEMBLE: {RESULT, DONE},
}


def label(kind: str, tag: str | None = None) -> str:
    return f"{kind}·{tag}" if tag else kind


def label_ko(kind: str, tag: str | None = None) -> str:
    return f"{KIND_KO[kind]}·{STAGE_KO.get(tag, tag)}" if tag else KIND_KO[kind]


# 가져감 표: 단계 → 가져갈 표시. "종류·*"는 모든 갈래·단계.
SUBSCRIPTIONS: dict[str, tuple[str, ...]] = {
    S1: (label(INPUT_CARD),),
    METHOD: (label(MEMO, METHOD),),
    TARGET: (label(MEMO, TARGET),),
    PREMISE: (label(MEMO, PREMISE),),
    BRIDGE: (label(MEMO, BRIDGE), label(TERMS, METHOD), label(TERMS, TARGET)),
    CRITERIA: (label(MEMO, CRITERIA), label(TERMS, METHOD), label(TERMS, TARGET)),
    S3: (label(MEMO, "*"), label(EVIDENCE, "*"), *(label(DONE, b) for b in BRANCHES)),
    S4: (label(CHECK), label(EVIDENCE, "*"), label(MEMO, "*")),
    S5: (label(INPUT_CARD), label(MEMO, "*"), label(CHECK), label(EVIDENCE, "*"), label(DONE, "*")),
    S6: (label(ANSWER), label(EVIDENCE, "*"), label(CHECK)),
    ASSEMBLE: (label(ANSWER), label(SKELETON), label(ANSWER_CHECK), label(VENUE), label(DONE, "*"),
               label(EVIDENCE, "*"), label(CHECK)),
}
FINAL_ONLY = (S6, ASSEMBLE)   # 답은 "최종"만 가져가는 단계


class PoolError(Exception):
    pass


class StageClosedError(PoolError):
    """완료가 이미 올라간 단계가 문서를 더 올리려 함."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    kind: str
    tag: str | None          # 갈래(위임메모·용어표·근거) 또는 단계(완료)
    stage: str               # 만든 단계. 규칙이 대신 올린 완료는 "rule"
    created_at: float
    _content: str = field(repr=False)
    meta_json: str = field(default="{}", repr=False)

    @property
    def label(self) -> str:
        return label(self.kind, self.tag)

    @property
    def content(self) -> Any:
        return json.loads(self._content)

    @property
    def meta(self) -> dict:
        return json.loads(self.meta_json)

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "kind": self.kind, "tag": self.tag, "label": self.label,
                "label_ko": label_ko(self.kind, self.tag), "stage": self.stage, "created_at": self.created_at,
                "created_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.created_at)),
                "content": self.content, "meta": self.meta}


def _matches(pattern: str, lbl: str) -> bool:
    if pattern.endswith("·*"):
        return lbl.startswith(pattern[:-1])
    return pattern == lbl


_PREFIX = {INPUT_CARD: "card", MEMO: "memo", TERMS: "terms", EVIDENCE: "ev", CHECK: "chk", VENUE: "venue",
           ANSWER: "ans", SKELETON: "skel", ANSWER_CHECK: "anschk", DONE: "done", RESULT: "result"}


# 시작 조건 ------------------------------------------------------------------------
def _all_done(*stages: str) -> Callable[["DocumentPool"], bool]:
    return lambda pool: all(pool.done_of(s) is not None for s in stages)


def _s3_start(pool: "DocumentPool") -> bool:
    # 근거가 올라오는 대로 판정한다. 근거가 하나도 없이 갈래가 모두 끝나도 시작한다.
    return bool(pool.find(f"{EVIDENCE}·*")) or _all_done(*BRANCHES)(pool)


START: dict[str, Callable[["DocumentPool"], bool]] = {
    S1: _all_done(S0),
    METHOD: _all_done(S1), TARGET: _all_done(S1), PREMISE: _all_done(S1),
    BRIDGE: _all_done(METHOD, TARGET), CRITERIA: _all_done(METHOD, TARGET),
    S3: _s3_start,
    S4: _all_done(S3), S5: _all_done(S3),
    S6: _all_done(S5),
    ASSEMBLE: _all_done(S6, S4),
}
# 시간 상한을 재기 시작하는 조건(없으면 시작 조건과 같다). S3는 다섯 갈래의 완료가 모두 온 때부터.
TIMER_START: dict[str, Callable[["DocumentPool"], bool]] = {S3: _all_done(*BRANCHES)}


def default_time_limits(branch_sec: float = 600.0, other_sec: float = 300.0) -> dict[str, float]:
    return {s: (branch_sec if s in BRANCHES else other_sec) for s in STAGES if s != S0}


class DocumentPool:
    def __init__(self, clock: Callable[[], float] = time.time, time_limits: dict[str, float] | None = None,
                 timer_clock: Callable[[], float] | None = None):
        """clock: 문서 시각. timer_clock: 시간 상한을 재는 시계. 주지 않으면 clock이 벽시계일 때 time.monotonic,
        clock을 따로 준 경우(시험의 가짜 시계)는 그 clock."""
        self._docs: list[Document] = []
        self._ids: set[str] = set()
        self._closed: dict[str, str] = {}      # 단계 → 완료 문서 ID
        self._lock = threading.RLock()
        self._seq: dict[str, int] = {}
        self.clock = clock
        self.timer_clock = timer_clock or (time.monotonic if clock is time.time else clock)
        self._progress: dict[str, dict] = {}   # 단계가 완료 전에 남긴 진행 기록(시간 초과 완료에 옮겨 적음)
        self.time_limits = dict(default_time_limits() if time_limits is None else time_limits)
        self._timer_at: dict[str, float] = {}
        self._listeners: list[Callable[[Document], None]] = []
        self.rejected: list[dict] = []          # 닫힌 단계가 올리려다 거절된 기록

    def add_listener(self, fn: Callable[[Document], None]) -> None:
        self._listeners.append(fn)

    # 올림 --------------------------------------------------------------------
    def _validate(self, kind: str, stage: str, tag: str | None, content: Any) -> str | None:
        """올림 표 검사. 완료 문서의 표시(어느 단계의 완료인가)를 돌려준다."""
        if kind not in _PREFIX:
            raise PoolError(f"모르는 문서 종류: {kind}")
        if kind == DONE:
            of = tag or stage
            if of not in STAGES:
                raise PoolError(f"모르는 단계의 완료: {of}")
            if not isinstance(content, dict) or content.get("status") not in DONE_STATUSES:
                raise PoolError(f"완료 문서에는 상태가 있어야 함: {DONE_STATUSES}")
            allowed = stage == of or stage == RULE or (
                stage == S1 and of in BRANCHES and content.get("status") == ST_NA)
            if not allowed:
                raise PoolError(f"{stage}는 완료·{of}를 올릴 수 없음")
            return of
        if stage not in POSTS or kind not in POSTS[stage]:
            raise PoolError(f"{stage}는 {kind}를 올릴 수 없음")
        if kind in BRANCHED_KINDS:
            if kind == EVIDENCE and stage == S3 and not (isinstance(content, dict) and content.get("moved_from")):
                raise PoolError("S3는 옮긴 근거(moved_from)만 올릴 수 있음")
            if tag not in BRANCHES:
                raise PoolError(f"{kind}에는 갈래 표시가 있어야 함")
            if stage in BRANCHES and tag != stage:
                raise PoolError(f"{stage} 갈래는 {tag} 표시로 올릴 수 없음")
            return tag
        return None

    def post(self, kind: str, stage: str, content: Any, tag: str | None = None, meta: dict | None = None,
             doc_id: str | None = None, fields_fn: Callable[[], dict] | None = None) -> Document:
        """fields_fn을 주면 잠금을 잡은 뒤 그 결과를 내용에 더한다(규칙이 대신 올리는 완료의 수를 닫히는 순간에 셈)."""
        tag = self._validate(kind, stage, tag, content)
        meta_json = json.dumps(meta or {}, ensure_ascii=False)
        with self._lock:
            if fields_fn is not None:
                content = {**content, **fields_fn()}
            frozen = json.dumps(content, ensure_ascii=False)
            owner = tag if kind == DONE else stage
            if owner in self._closed or (kind == DONE and tag in self._closed):
                self.rejected.append({"stage": stage, "kind": kind, "tag": tag, "time": self.clock()})
                raise StageClosedError(f"{owner}는 이미 완료를 올렸음")
            if doc_id is None:
                key = f"{_PREFIX[kind]}-{tag}" if tag else _PREFIX[kind]
                self._seq[key] = self._seq.get(key, 0) + 1
                doc_id = f"{key}-{self._seq[key]:03d}"
            if doc_id in self._ids:
                raise PoolError(f"같은 ID가 이미 있음: {doc_id}")
            doc = Document(doc_id, kind, tag, stage, self.clock(), frozen, meta_json)
            self._docs.append(doc)
            self._ids.add(doc_id)
            if kind == DONE:
                self._closed[tag] = doc_id
            self._update_timers()
            listeners = list(self._listeners)
        for fn in listeners:
            fn(doc)
        return doc

    def post_done(self, stage: str, status: str, meta: dict | None = None, of: str | None = None,
                  fields_fn: Callable[[], dict] | None = None, **fields) -> Document:
        """stage가 완료·(of 또는 stage)를 올린다."""
        return self.post(DONE, stage, {"status": status, **fields}, tag=of or stage, meta=meta, fields_fn=fields_fn)

    def inject(self, docs: Iterable[dict]) -> list[Document]:
        """저장한 문서(dump 형식)를 원래 ID와 만든 단계 그대로 넣는다(앞 단계 건너뛰기, 이어 가기).
        올림 표와 완료 상태를 검사하고, 완료는 마지막에 넣는다."""
        items = sorted(docs, key=lambda d: d["kind"] == DONE)
        out = []
        for d in items:
            out.append(self.post(d["kind"], d["stage"], copy.deepcopy(d["content"]), tag=d.get("tag"),
                                 meta={**(d.get("meta") or {}), "injected": True}, doc_id=d.get("doc_id")))
        return out

    # 가져감 ------------------------------------------------------------------
    def all(self) -> list[Document]:
        with self._lock:
            return list(self._docs)

    def get(self, doc_id: str) -> Document | None:
        with self._lock:
            return next((d for d in self._docs if d.doc_id == doc_id), None)

    def find(self, pattern: str) -> list[Document]:
        return [d for d in self.all() if _matches(pattern, d.label)]

    def subscribed(self, stage: str) -> list[Document]:
        """단계가 구독하는 표시의 문서만. S6과 결과 조립은 "최종" 답만."""
        pats = SUBSCRIPTIONS.get(stage, ())
        out = [d for d in self.all() if any(_matches(p, d.label) for p in pats)]
        if stage in FINAL_ONLY:
            out = [d for d in out if d.kind != ANSWER or d.content.get("final") is True]
        return out

    def done_of(self, stage: str) -> Document | None:
        with self._lock:
            did = self._closed.get(stage)
        return self.get(did) if did else None

    def is_closed(self, stage: str) -> bool:
        with self._lock:
            return stage in self._closed

    def is_ready(self, stage: str) -> bool:
        cond = START.get(stage)
        return cond is not None and cond(self)

    # 시간 상한 -----------------------------------------------------------------
    def _update_timers(self) -> None:
        now = self.timer_clock()
        for st in STAGES:
            if st in self._timer_at or st == S0:
                continue
            cond = TIMER_START.get(st) or START.get(st)
            if cond is not None and cond(self):
                self._timer_at[st] = now

    def timer_started_at(self, stage: str) -> float | None:
        return self._timer_at.get(stage)

    def set_progress(self, stage: str, **fields) -> None:
        """단계가 완료 전에 진행 기록을 남긴다(갈래는 검색어, 몫, 조회 실패, 소스별 성공한 조회 수).
        문서가 아니라 규칙이 시간 초과 완료를 대신 올릴 때 옮겨 적는 데만 쓴다."""
        with self._lock:
            self._progress.setdefault(stage, {}).update(copy.deepcopy(fields))

    def progress(self, stage: str) -> dict:
        with self._lock:
            return copy.deepcopy(self._progress.get(stage, {}))

    def rule_done_fields(self, stage: str) -> dict:
        """규칙이 단계 대신 완료를 올릴 때 적는 것: 갈래는 올린 근거 수와 진행 기록(검색어, 몫, 조회 실패),
        S3는 통과 수."""
        if stage in BRANCHES:
            prog = self.progress(stage)
            counts = {**(prog.pop("counts", None) or {}), "evidence_posted": len(self.find(f"{EVIDENCE}·{stage}"))}
            return {**prog, "counts": counts}
        if stage == S3:
            from .s3_rules import done_counts
            return {"counts": done_counts(self)}
        return {}

    def enforce_timeouts(self, now: float | None = None) -> list[Document]:
        """재기 시작한 뒤 상한을 넘기고도 완료가 없는 단계에 규칙이 "시간 초과" 완료를 올린다(now는 timer_clock 값)."""
        now = self.timer_clock() if now is None else now
        due = [(st, t0) for st, t0 in list(self._timer_at.items())
               if not self.is_closed(st) and st in self.time_limits and now - t0 > self.time_limits[st]]
        posted = []
        for st, t0 in due:
            try:
                posted.append(self.post_done(RULE, ST_TIMEOUT, of=st, meta={"posted_by": "timeout_rule"},
                                             elapsed_sec=round(now - t0, 3), limit_sec=self.time_limits[st],
                                             fields_fn=lambda st=st: self.rule_done_fields(st)))
            except StageClosedError:
                pass
        return posted

    def dump(self) -> list[dict]:
        return [d.to_dict() for d in self.all()]
