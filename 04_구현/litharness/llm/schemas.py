"""자리마다의 구조화 출력 스키마(output_config.format의 json_schema).

스키마는 출력의 꼴만 정한다. 값의 규칙(검색어 수, 문장 수, 근거 ID가 통과한 것인지 등)은
litharness.slots의 검사 함수가 본다. 쓰는 제약은 type, enum, required, additionalProperties뿐이다.
"""
from __future__ import annotations

from ..items import ANSWER_ITEM, DECIDE_ITEM, EVIDENCE_ITEMS
from ..pool import BRANCHES
from ..slots import FIELD_NATURES, FOLLOW_VALUES, PROXIMITIES, SUPPORT_VALUES, NO, UNDECIDABLE, YES


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR = {"type": "string"}
STR_LIST = {"type": "array", "items": STR}

_MEMO = _obj({
    "question": STR,
    "premises": STR_LIST,
    "seeds_ko": STR_LIST,
    "seeds_en": STR_LIST,
    "field_natures": {"type": "array", "items": {"type": "string", "enum": list(FIELD_NATURES)}},
    "not_applicable": STR,
})

S1_SPLIT = _obj({**{b: _MEMO for b in BRANCHES}, "target_terms": _obj({"ko": STR, "en": STR})})

S1_SOURCES = _obj({"korea_related": {"type": "string", "enum": [YES, NO]}, "reason": STR})

S2_QUERIES = _obj({"terms": {"type": "array", "items": _obj({"term": STR})}})

S2_RELEVANCE = _obj({"scores": {"type": "array", "items": _obj({
    "paper_id": STR,
    "score": {"type": "integer", "enum": [0, 1, 2, 3]},
    "proximity": {"type": "string", "enum": [*PROXIMITIES, ""]},
})}})

S2_EXTRACT = _obj({
    "has_evidence": {"type": "boolean"},
    "quotes": STR_LIST,
    "paraphrase": STR,
    "premise_numbers": {"type": "array", "items": {"type": "integer"}},
})

S2_TERMS = _obj({"entries": {"type": "array", "items": _obj({
    "term": STR, "aliases": STR_LIST, "paper_ids": STR_LIST})}})

S3_JUDGE = _obj({
    "paraphrase_supported": {"type": "string", "enum": [YES, NO]},
    "answers_question": {"type": "string", "enum": [YES, NO, UNDECIDABLE]},
    "reasons": STR,
    "other_branch": {"type": "string", "enum": [*BRANCHES, ""]},
    "other_proximity": {"type": "string", "enum": [*PROXIMITIES, ""]},
    "other_premise_numbers": {"type": "array", "items": {"type": "integer"}},
})

S5_REVISE = _obj({"revised": {"type": "array", "items": _obj({"no": STR, "text": STR, "cites": STR_LIST})}})

_CITED = _obj({"text": STR, "cites": STR_LIST})
_KEYED = _obj({"key": STR, "text": STR, "cites": STR_LIST})
S5_WRITE = _obj({"items": _obj({
    ANSWER_ITEM: {"type": "array", "items": _CITED},
    **{k: {"type": "array", "items": _KEYED} for k in EVIDENCE_ITEMS},
    DECIDE_ITEM: {"type": "array", "items": _obj({"text": STR})},
})})

S6_SUPPORT = _obj({"verdict": {"type": "string", "enum": list(SUPPORT_VALUES)}, "reason": STR})
S6_FOLLOW = _obj({"verdict": {"type": "string", "enum": list(FOLLOW_VALUES)}, "reason": STR})


def schema_for(slot: str, request=None) -> dict:
    if slot == "s6_check":
        item = (getattr(request, "sentence", None) or {}).get("item")
        return S6_FOLLOW if item == ANSWER_ITEM else S6_SUPPORT
    return {
        "s1_split": S1_SPLIT, "s1_sources": S1_SOURCES, "s2_queries": S2_QUERIES, "s2_relevance": S2_RELEVANCE, "s2_extract": S2_EXTRACT,
        "s2_terms": S2_TERMS, "s3_judge": S3_JUDGE, "s5_write": S5_WRITE, "s5_revise": S5_REVISE,
    }[slot]
