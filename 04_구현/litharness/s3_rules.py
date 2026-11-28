"""S3 근거 확인의 규칙 부분: 통과 여부, 끝남 계산, 완료·S3의 통과 수."""
from __future__ import annotations

from collections import Counter

from .pool import BRANCHES, BRIDGE, CHECK, DONE, EVIDENCE, PREMISE, Document
from .slots import JUDGE_FAILED, PROXIMITIES, UNDECIDABLE, YES


def is_passed(paraphrase_supported: str, answers_question: str) -> bool:
    """통과는 두 판정이 모두 "예"인 근거."""
    return paraphrase_supported == YES and answers_question == YES


def expected_evidence(branch_dones: list[Document]) -> int | None:
    """다섯 갈래의 완료에 적힌 근거 수의 합. 완료가 하나라도 없으면 None. 해당 없음은 0."""
    by = {d.tag: d for d in branch_dones if d.kind == DONE and d.tag in BRANCHES}
    if set(by) != set(BRANCHES):
        return None
    return sum(int(((d.content.get("counts") or {}).get("evidence_posted")) or 0) for d in by.values())


def is_finished(branch_dones: list[Document], checks: list[Document]) -> bool:
    exp = expected_evidence(branch_dones)
    return exp is not None and len({c.content["evidence_id"] for c in checks}) >= exp


def counts_from(evidence: list[Document], checks: list[Document]) -> dict:
    """통과 수(갈래별, 전제 번호별, 가까움별), 막은 수, 판단 불가 목록, 판정 실패 수(갈래별),
    갈래별 근거 수와 판정하지 못한 근거 수(S3가 시간 초과·실패로 끝난 경우)."""
    ev = {d.doc_id: d for d in evidence}
    by_branch: Counter = Counter({b: 0 for b in BRANCHES})
    by_premise: Counter = Counter()
    by_prox: Counter = Counter({p: 0 for p in PROXIMITIES})
    blocked = judge_failed = 0
    judge_failed_by_branch: Counter = Counter({b: 0 for b in BRANCHES})
    undecidable = []
    for d in checks:
        c = d.content
        e = ev.get(c["evidence_id"])
        if e is None:
            continue
        b = e.tag
        if c.get("passed"):
            by_branch[b] += 1
            if b == PREMISE:
                for n in e.content.get("premise_numbers") or []:
                    by_premise[str(n)] += 1
            if b == BRIDGE:
                by_prox[e.content.get("proximity") or "미표시"] += 1
            continue
        if JUDGE_FAILED in (c.get("paraphrase_supported"), c.get("answers_question")):
            judge_failed += 1
            judge_failed_by_branch[b] += 1
        else:
            blocked += 1
        if c.get("answers_question") == UNDECIDABLE:
            undecidable.append({"evidence_id": e.doc_id, "check_id": d.doc_id, "branch": b,
                                "paper_id": e.content.get("paper_id"),
                                "title": (e.content.get("bibliography") or {}).get("title", "")})
    checked = {d.content["evidence_id"] for d in checks}
    evidence_by_branch = {b: sum(1 for e in evidence if e.tag == b) for b in BRANCHES}
    unchecked_by_branch = {b: sum(1 for e in evidence if e.tag == b and e.doc_id not in checked) for b in BRANCHES}
    return {"passed_by_branch": dict(by_branch), "passed_by_premise": dict(by_premise),
            "passed_by_proximity": dict(by_prox), "blocked": blocked, "judge_failed": judge_failed,
            "judge_failed_by_branch": dict(judge_failed_by_branch),
            # 다른 갈래로 옮긴 근거: 원래 갈래별 수, 옮겨 온 갈래별 수
            "moved_out_by_branch": dict(Counter(c.content.get("branch") for c in checks if c.content.get("moved_to"))),
            "moved_in_by_branch": dict(Counter(e.tag for e in evidence if e.content.get("moved_from"))),
            "undecidable": undecidable, "checks": len(checks), "evidence_by_branch": evidence_by_branch,
            "unchecked_by_branch": unchecked_by_branch, "unchecked": sum(unchecked_by_branch.values())}


def done_counts(pool) -> dict:
    return counts_from(pool.find(f"{EVIDENCE}·*"), pool.find(CHECK))
