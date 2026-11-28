# 융합 분야 문헌 찾기

한 분야의 대상을 다른 분야의 방법으로 보는 연구 물음을 받아, 다섯 갈래(방법, 대상 이론, 다리, 전제, 판정)로 나눠 KCI와 OpenAlex에서 근거를 찾고, 답의 문장마다 근거로 받쳐지는지 확인하는 선행연구 조사 에이전트.

## 구성

| 경로 | 내용 |
|---|---|
| `04_구현/litharness/` | 단계 S0~S6. 규칙 부분(`s1_rules`, `s2_rules`, `s3_rules`, `answer_rules`), 문서 풀(`pool`), 실행 기록(`runlog`), LLM 자리와 지시문(`llm/`, `llm/prompts/`), 소스 연결(`sources/`: KCI, OpenAlex) |
| `04_구현/run.py` | 입력 카드 하나로 한 번 실행. 결과는 `runs/<실행 id>/`에 남는다 |
| `04_구현/run_baseline.py` | 갈래를 나누지 않은 비교용 판 |
| `04_구현/tests/` | 시험. 가짜 LLM으로 끝에서 끝까지 돌리는 시험 포함 |
| `04_구현/mcp_server.py` | 학술 검색 MCP 서버. 하네스의 KCI·OpenAlex 연결을 도구 두 개(`search_papers`, `get_paper`)로 내놓는다 |
| `05_실사용/web/` | 실사용 웹 앱(접근 코드, 대기열, 진행 표시, 결과, 피드백, 설문, 관리). `fake_run.py`로 LLM 없이 화면을 시험할 수 있다 |

## 실행

```sh
cd 04_구현
python3 -m unittest discover -s tests     # 네트워크 없이 도는 시험
python3 run.py <입력 카드.json>            # 실제 실행: .env에 KCI_API_KEY, ANTHROPIC_API_KEY
```

입력 카드는 대상, 대상 분야, 자료와 표현, 물음(필수)과 조건, 염두에 둔 방법(선택)으로 이루어진다. 예: `05_실사용/web/example/card.json`.

## MCP 서버

```sh
cd 04_구현
python3 -m venv .venv-mcp && .venv-mcp/bin/pip install -r requirements-mcp.txt
claude mcp add scholarly-search -- "$PWD/.venv-mcp/bin/python" "$PWD/mcp_server.py"   # Claude Code에 등록
```

- `search_papers(query, source="openalex"|"kci", field="title"|"keyword", limit)`: 논문 검색. 결과마다 `paper_id`, 제목, 저자, 연도, 학술지, DOI, 초록 앞부분.
- `get_paper(paper_id)`: 전체 초록, 키워드, 인용 수.
- 키는 `.env`(KCI_API_KEY, OPENALEX_API_KEY)에서 읽고 응답·오류에서 가린다. 서버를 한 번 켜는 동안 소스마다 실제 호출은 200번까지.

## 빠진 것

- 키(`.env`), 실행 결과(`runs/`), 검색 캐시, 실사용 데이터베이스는 올리지 않는다.
- 실제 KCI 응답으로 만든 시험 자료(`tests/fixtures/kci_real_*`)는 KCI 자료 이용 조건 때문에 올리지 않는다. 해당 시험은 자료가 없으면 건너뛴다.
