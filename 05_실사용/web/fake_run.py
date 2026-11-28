"""화면 시험용: 하네스를 부르지 않고 예시 결과를 새 실행 폴더에 천천히 옮긴다(LLM·소스 호출 없음, 비용 0)."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("card")
ap.add_argument("--runs", required=True)
ap.add_argument("--example", required=True)
ap.add_argument("--step-sec", type=float, default=0.6)
a = ap.parse_args()

ex = Path(a.example)
run = Path(a.runs) / (time.strftime("%Y%m%d-%H%M%S") + "-fake")
run.mkdir(parents=True)
shutil.copy(a.card, run / "input_card.json")
stages = ["S0", "S1", "method", "premise", "target_theory", "criteria", "bridge", "S3", "S5", "S6", "assemble"]
with open(run / "pool.jsonl", "w", encoding="utf-8") as fh:
    for s in stages:
        time.sleep(a.step_sec)
        fh.write(json.dumps({"kind": "done", "tag": s, "content": {"status": "정상"}}, ensure_ascii=False) + "\n")
        fh.flush()
shutil.copy(ex / "result.json", run / "result.json")
(run / "outcome.json").write_text(json.dumps({"valid": True}))
(run / "llm_cost_summary.json").write_text(json.dumps({"total": {"cost_usd": 0.0}}))
print(f"실행 {run.name}: 끝남 True")
sys.exit(0)
