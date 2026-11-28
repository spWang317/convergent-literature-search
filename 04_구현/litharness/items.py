"""결과의 항 구성 한 곳. 답(S5), 답 검사, 스키마, 나누어 쓰기, 결과 조립, 결과.md가 모두 이 표를 읽는다.

항: 1 답, 2 대상 분야가 이 대상을 어떻게 봐 왔나, 3 방법, 4 선례, 5 전제, 6 판정, 7 연구자가 정할 것,
8 비어 있는 곳, 9 게재지 지형. 9항은 게재지 조사(S4)가 정상으로 끝났을 때만 결과에 낸다.
"""
from __future__ import annotations

from .pool import BRIDGE, CRITERIA, METHOD, PREMISE, TARGET

# (번호, 제목, 근거를 대는 갈래)
ITEMS = (
    ("1", "물음에 대한 답과 그 조건", None),
    ("2", "대상 분야가 이 대상을 어떻게 봐 왔나", TARGET),
    ("3", "방법 선택지와 각 후보가 가정하는 것", METHOD),
    ("4", "선례 (같은 대상, 가까운 대상, 먼 대상)", BRIDGE),
    ("5", "전제에서 걸리는 것", PREMISE),
    ("6", "판정 기준", CRITERIA),
    ("7", "연구자가 정할 것", None),
    ("8", "비어 있는 곳", None),
    ("9", "게재지 지형", None),
)
ITEM_TITLES = {n: t for n, t, _ in ITEMS}
ANSWER_ITEM, DECIDE_ITEM, GAPS_ITEM, VENUE_ITEM = "1", "7", "8", "9"
ITEM_OF_BRANCH = {b: n for n, _, b in ITEMS if b}
BRANCH_OF_ITEM = {n: b for b, n in ITEM_OF_BRANCH.items()}
EVIDENCE_ITEMS = tuple(n for n, _, b in ITEMS if b)            # 근거 문장 항(통과한 근거 ID를 단다)
LLM_ITEMS = (ANSWER_ITEM, *EVIDENCE_ITEMS, DECIDE_ITEM)       # S5가 쓰는 항
