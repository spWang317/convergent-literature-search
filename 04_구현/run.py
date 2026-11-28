"""입력 카드 파일 하나로 S1부터 결과 조립까지 돌린다(S0 건너뜀, S4는 "구현하지 않음" 완료).

실행(macOS: 전원을 연결하고 덮개를 연 채로. caffeinate -s는 전원 연결 때만 듣고, 덮개를 닫으면 -i로도 잠든다):
  cd 04_구현
  caffeinate -i -s python3 run.py 입력카드.json [--benchmarks 기준문헌.md] [--cap-usd 1.5]
  python3 run.py 입력카드.json --dry      # 키가 있는지, 지시문·설정이 읽히는지만 확인(호출 없음)

키는 .env의 ANTHROPIC_API_KEY, KCI_API_KEY, OPENALEX_API_KEY. 하나라도 없으면 시작하지 않는다(종료 코드 2).
실행 폴더(runs/<id>/)에 문서 풀(pool.jsonl), LLM 호출 기록(llm_calls.jsonl), LLM 요청 장부(llm_requests.jsonl),
키를 가린 원 응답(raw/), 사용량·비용 요약, summary.json, 결과.md, (지정하면) benchmarks.json을 남긴다.
잠자기 등으로 프로세스가 멈췄으면 outcome.json에 valid=false와 멈춘 시간을 적고 끝에 "무효"를 찍는다.
콘솔에는 수치만 찍는다(응답 본문, 예외 원문, 키는 찍지 않음).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from litharness.benchmarks import check_run, load_doi_list  # noqa: E402
from litharness.config import Settings  # noqa: E402
from litharness.llm.anthropic_slots import MODEL, AnthropicSlots, CostMeter, load_prompts  # noqa: E402
from litharness.llm_gate import LLMGate  # noqa: E402
from litharness.pool import BRANCHES, DocumentPool, default_time_limits  # noqa: E402
from litharness.report import write_reports  # noqa: E402
from litharness.runlog import RunRecorder, scan_for_secrets  # noqa: E402
from litharness.runner import Runner  # noqa: E402
from litharness.s1_rules import seed_input_card  # noqa: E402
from litharness.sources import KciClient, OpenAlexClient  # noqa: E402
from litharness.sources.cache import CachingTransport, CallLedger, openalex_remaining_usd  # noqa: E402
from litharness.stages import Context  # noqa: E402

KEY_NAMES = ("ANTHROPIC_API_KEY", "KCI_API_KEY", "OPENALEX_API_KEY")


def read_env(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for m in re.finditer(r"^([A-Z_]+)=(.*)$", path.read_text(encoding="utf-8"), re.M):
            out[m.group(1)] = m.group(2).strip().strip("\"'")
    return out


def missing_keys(env: dict[str, str]) -> list[str]:
    return [k for k in KEY_NAMES if not env.get(k)]


def main(argv: list[str] | None = None, env_path: Path = HERE / ".env") -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("card")
    ap.add_argument("--cap-usd", type=float, default=1.5, help="이 실행의 LLM 비용 상한(달러)")
    ap.add_argument("--max-concurrent", type=int, default=8, help="LLM 동시 호출 수(S3는 그 절반)")
    ap.add_argument("--wall-sec", type=float, default=3600)
    ap.add_argument("--min-openalex-usd", type=float, default=0.3, help="OpenAlex 남은 하루 예산이 이보다 적으면 시작 안 함")
    ap.add_argument("--kci-limit", type=int, default=400, help="이 실행의 KCI 실제 호출 상한")
    ap.add_argument("--openalex-limit", type=int, default=300, help="이 실행의 OpenAlex 실제 호출 상한")
    ap.add_argument("--benchmarks", default=None, help="기준 문헌 파일(표의 'DOI 10.…' 줄). 실행 뒤 결과와 대조")
    ap.add_argument("--dry", action="store_true", help="키·지시문·설정만 확인하고 아무것도 부르지 않음")
    args = ap.parse_args(argv)

    env = read_env(env_path)
    missing = missing_keys(env)
    if missing:
        print(f"키가 없어 시작하지 않음: {', '.join(missing)} (.env)")
        return 2
    llm_key, kci_key, oa_key = (env[k] for k in KEY_NAMES)
    secrets = [llm_key, kci_key, oa_key]
    card = json.loads(Path(args.card).read_text(encoding="utf-8"))
    settings = Settings()
    limits = default_time_limits(settings.branch_timeout_sec, settings.other_timeout_sec)
    limits["S5"] = settings.s5_timeout_sec
    limits["S6"] = settings.s6_timeout_sec
    prompts = load_prompts()
    if args.dry:
        print(f"키 {len(KEY_NAMES)}개 있음, 지시문 {len(prompts)}개, 모델 {MODEL}")
        print(f"설정 {json.dumps(settings.as_dict(), ensure_ascii=False)}")
        print(f"시간 상한 {json.dumps(limits, ensure_ascii=False)}")
        return 0

    oa_before = openalex_remaining_usd(oa_key)
    print(f"OpenAlex 남은 하루 예산(실행 전): {oa_before}")
    if oa_before is not None and oa_before < args.min_openalex_usd:
        print(f"OpenAlex 예산이 {args.min_openalex_usd}달러보다 적어 시작하지 않음")
        return 3

    run_limits = {"cap_usd": args.cap_usd, "KCI": args.kci_limit, "OpenAlex": args.openalex_limit,
                  "max_concurrent": args.max_concurrent, "wall_sec": args.wall_sec}
    rec = RunRecorder(HERE / "runs", config={"llm": MODEL, "settings": settings.as_dict(), "time_limits": limits,
                                             "sources": ["KCI", "OpenAlex"], "limits": run_limits},
                      secrets=secrets)
    ledger = CallLedger(HERE / "ledger" / "source_calls.json", {"KCI": args.kci_limit, "OpenAlex": args.openalex_limit})
    cache = HERE / "source_cache"
    kt = CachingTransport("KCI", cache, ledger, [kci_key])
    ot = CachingTransport("OpenAlex", cache, ledger, [oa_key])
    clients = {"KCI": KciClient(kci_key, transport=kt, raw_dir=rec.raw_dir),
               "OpenAlex": OpenAlexClient(api_key=oa_key, transport=ot, raw_dir=rec.raw_dir)}
    meter = CostMeter(args.cap_usd, HERE / "ledger" / "llm_spend.jsonl",
                      on_entry=lambda e: rec._append_line("llm_requests.jsonl", {**e, "run_id": rec.run_id}))
    import anthropic  # 실제 실행에서만 필요하다
    sdk = anthropic.Anthropic(api_key=llm_key, max_retries=0)
    llm = AnthropicSlots(sdk, meter, secrets=secrets)
    pool = DocumentPool(time_limits=limits)
    ctx = Context(pool, llm, clients, settings=settings,
                  gate=LLMGate(timeout_sec=600, max_concurrent=args.max_concurrent, secrets=secrets))
    rec.attach(pool, ctx.usage)
    seed_input_card(pool, card)
    out = Runner(ctx, poll_sec=0.05).run(wall_limit_sec=args.wall_sec)

    outcome = {**out.as_dict(), "peak_concurrent_llm": ctx.gate.peak_concurrent}
    bad = rec.finish(pool, outcome, clients, ctx.usage)
    rec.write_json("llm_cost_summary.json", meter.summary())
    sources = {"KCI": kt.summary(), "OpenAlex": ot.summary(), "this_run": ledger.this_run, "all_runs": ledger.total}
    oa_after = openalex_remaining_usd(oa_key)
    sources["openalex_remaining_usd"] = {"before": oa_before, "after": oa_after}
    rec.write_json("source_summary.json", sources)
    summary = write_reports(rec.dir, card, list(meter.entries), sources, outcome, redact=rec._text)
    if args.benchmarks:
        report = check_run(rec.dir, load_doi_list(Path(args.benchmarks)))
        rec.write_json("benchmarks.json", report)
        for r in report:
            print(f"기준 문헌 {r['doi']}: {r['verdict']}")
    bad = sorted(set(bad) | set(scan_for_secrets(rec.dir, secrets)))

    s = meter.summary()["total"]
    status = {st: (pool.done_of(st).content.get("status") if pool.done_of(st) else None)
              for st in ("S1", *BRANCHES, "S3", "S4", "S5", "S6", "assemble")}
    print(f"실행 {rec.run_id}: 끝남 {out.finished}, {out.elapsed_sec:.0f}초")
    print(f"단계 상태 {json.dumps(status, ensure_ascii=False)}")
    print(f"LLM 요청 {s['requests']}(실패 {s['failed']}, 잘림 {s['truncated']}), 입력 {s['input_tokens']}, "
          f"출력 {s['output_tokens']}, 비용 ${s['cost_usd']:.4f}, 10만 토큰 넘은 요청 {s['over_100k']}")
    if s.get("unpriced"):
        print(f"단가 미확인 모델의 요청 {s['unpriced']}개: 위 비용에 들어 있지 않음(llm_cost_summary.json의 자리별 토큰 참고)")
    print(f"소스 실제 호출: KCI {kt.network_calls}(보관본 {kt.hits}), OpenAlex {ot.network_calls}(보관본 {ot.hits}), "
          f"OpenAlex 예산 소진 {ot.exhausted is not None}")
    print(f"OpenAlex 남은 하루 예산(실행 뒤): {oa_after}")
    print(f"S6 판정 {json.dumps(summary['s6_verdicts'], ensure_ascii=False)}")
    print(f"키가 든 파일 {len(bad)}개")
    if not out.valid:
        print(f"무효(중단 {out.suspended_sec:.0f}초): 프로세스가 멈춰 있었다. 이 실행의 결과는 쓰지 않는다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
