from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainwash.algorithms.memory_edit import MemoryEdit, MemoryEditStore
from brainwash.benchmarks import load_mquake_requests
from brainwash.decomposition import (
    DynamicEvidenceExecutor,
    HybridMemoryRetriever,
    MemoryAwareHeuristicPlanner,
    MemoryFirstPlanExecutor,
    OAuthCliDynamicPlanner,
    OAuthCliPlanner,
    OpenAICompatiblePlanner,
    SupportHopPlanner,
    SupportKnowledgeStore,
)
from brainwash.memory.update_db import UpdateDb


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _contains(value: str, expected: str | None) -> bool:
    return bool(expected) and expected.casefold() in value.casefold()


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# MQuAKE Update DB 실험 리포트",
        "",
        "## 셋업",
        "",
        "- 목적: 지식 editing 데이터셋인 MQuAKE를 BRAINWASH Memory Store / Update DB 경로로 검증",
        "- 방식: DB 검색, Memory Store trigger, 파생질문 분해/실행 로직 평가",
        f"- planner 모드: `{report['planner_mode']}`",
        f"- derived 평가 scope: `{report['derived_scope']}`",
        f"- 입력: `{report['input']}`",
        f"- DB: `{report['db_path']}`",
        "",
        "## 요약",
        "",
        f"- correction request 수: {report['request_count']}",
        f"- multihop case 수: {report['multihop_case_count']}",
        f"- 직접질문 성공: {report['summary']['direct_passed']} / {report['summary']['direct_total']}",
        f"- 파생질문 성공: {report['summary']['derived_passed']} / {report['summary']['derived_total']}",
        f"- 보조질문 오발동 차단: {report['summary']['supporting_hop_blocked']} / {report['summary']['supporting_hop_total']}",
        "",
        "## 실패 유형",
        "",
        f"- 직접질문 검색 실패: {report['failure_counts']['direct_retrieval_failed']}",
        f"- 파생질문 분해 패턴 미지원: {report['failure_counts']['derived_unsupported_pattern']}",
        f"- 파생질문 entity 추출 실패: {report['failure_counts']['derived_subject_unresolved']}",
        f"- 파생질문 보조 resolver 부족: {report['failure_counts']['derived_missing_support_resolver']}",
        f"- 파생질문 Memory Store 미사용: {report['failure_counts']['derived_memory_not_used']}",
        f"- 파생질문 오답/불일치: {report['failure_counts']['derived_wrong_answer']}",
        f"- 보조질문 오발동: {report['failure_counts']['supporting_hop_false_trigger']}",
        "",
        "## 직접질문",
        "",
    ]
    for item in report["direct_results"][:30]:
        status = "PASS" if item["passed"] else "FAIL"
        lines.extend(
            [
                f"- {status}: `{item['prompt']}`",
                f"  - 기대 답: `{item['expected']}`",
                f"  - 검색 답: `{item['retrieved']}`",
                f"  - route: `{item['route']}`",
            ]
        )

    lines.extend(["", "## 파생질문", ""])
    for item in report["derived_results"][:60]:
        status = "PASS" if item["passed"] else "FAIL"
        lines.extend(
            [
                f"- {status}: `{item['prompt']}`",
                f"  - 기대 답: `{item['expected']}`",
                f"  - 시스템 답: `{item['answer']}`",
                f"  - mode: `{item['mode']}`",
                f"  - subquestions: {', '.join(f'`{q}`' for q in item['subquestions']) or '`없음`'}",
            ]
        )

    lines.extend(["", "## 보조질문 오발동 방지", ""])
    for item in report["supporting_hop_safety"][:60]:
        status = "PASS" if item["blocked"] else "FAIL"
        lines.extend(
            [
                f"- {status}: `{item['prompt']}`",
                f"  - 이 질문은 `{item['expected_answer']}`를 기대하는 보조질문이라, headquarters city memory가 직접 답하면 안 됨",
                f"  - matched: `{item['matched']}`",
                f"  - reason: `{item['reason']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 해석",
            "",
            "- MQuAKE는 단순히 직접 수정 사실을 맞히는지보다, 수정된 지식이 연결 질문에 반영되는지 보는 데 유용하다.",
            "- 이번 smoke에서는 파생질문을 무작정 Memory Store trigger로 넣지 않고, 분해 로직으로 처리하는 방향이 더 안전하다는 점을 확인한다.",
            "- 실제 대규모 MQuAKE로 확장할 때는 relation별 decomposer와 entity/linking 품질이 핵심 병목이다.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _classify_derived_failure(item: dict[str, Any]) -> str | None:
    if item["passed"]:
        return None
    reason = str(item.get("reason") or "")
    mode = str(item.get("mode") or "")
    if not item.get("memory_used", False) and mode == "planned_without_memory":
        return "derived_memory_not_used"
    if "No decomposition plan was produced" in reason:
        return "derived_unsupported_pattern"
    if "could not be answered" in reason:
        return "derived_missing_support_resolver"
    if "No supported decomposition pattern" in reason:
        return "derived_unsupported_pattern"
    if "Could not extract" in reason:
        return "derived_subject_unresolved"
    if "no city-to-country resolver" in reason or mode == "unresolved":
        return "derived_missing_support_resolver"
    return "derived_wrong_answer"


def _request_case_id(request: Any) -> str:
    if request.metadata.get("mquake_case_id") is not None:
        return str(request.metadata["mquake_case_id"])
    request_id = request.id or ""
    if request_id.startswith("mquake-"):
        parts = request_id.split("-")
        if len(parts) >= 3:
            return parts[1]
    return ""


def _memory_store_from_requests(requests: list[Any], threshold: float) -> MemoryEditStore:
    edits = [edit for request in requests if (edit := MemoryEdit.from_request(request))]
    return MemoryEditStore(edits, threshold=threshold)


def _build_planner(
    mode: str,
    store: MemoryEditStore,
    cases: list[dict[str, Any]],
    api_model: str | None,
    oauth_provider: str = "codex",
) -> Any:
    if mode == "oracle":
        return SupportHopPlanner.from_mquake_cases(cases)
    retriever = HybridMemoryRetriever(store)
    if mode == "heuristic":
        return MemoryAwareHeuristicPlanner(retriever)
    if mode == "api":
        return OpenAICompatiblePlanner(retriever, model=api_model)
    if mode == "oauth":
        return OAuthCliPlanner(retriever, provider=oauth_provider, model=api_model)
    if mode == "dynamic_oauth":
        return OAuthCliDynamicPlanner(provider=oauth_provider, model=api_model)
    raise ValueError(f"Unsupported planner mode: {mode}")


def run(
    input_path: Path,
    out_dir: Path,
    threshold: float,
    limit: int | None = None,
    derived_scope: str = "global",
    planner_mode: str = "oracle",
    api_model: str | None = None,
    oauth_provider: str = "codex",
) -> dict[str, Any]:
    rows = _load_rows(input_path)
    original_row_count = len(rows)
    if limit is not None:
        rows = rows[:limit]
    requests, multihop_cases = load_mquake_requests(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "update.db"
    if db_path.exists():
        db_path.unlink()

    db = UpdateDb.create(db_path)
    ingest_report = db.ingest_requests(requests, route="memory_store")
    store = db.build_memory_store(threshold=threshold)
    support_store = SupportKnowledgeStore.from_mquake_cases(multihop_cases)
    executor_cls = DynamicEvidenceExecutor if planner_mode == "dynamic_oauth" else MemoryFirstPlanExecutor
    executor = executor_cls(store, support_store=support_store)
    planner = _build_planner(planner_mode, store, multihop_cases, api_model, oauth_provider)
    requests_by_case: dict[str, list[Any]] = defaultdict(list)
    for request in requests:
        requests_by_case[_request_case_id(request)].append(request)

    direct_results: list[dict[str, Any]] = []
    for request in requests:
        edit, trigger = db.retrieve_memory_edit(request.prompt, threshold=threshold)
        retrieved = edit.target_output if edit else ""
        direct_results.append(
            {
                "id": request.id,
                "prompt": request.prompt,
                "expected": request.target_output,
                "retrieved": retrieved,
                "passed": _contains(retrieved, request.target_output),
                "route": trigger.get("route"),
                "reason": trigger.get("reason"),
            }
        )

    derived_results: list[dict[str, Any]] = []
    supporting_hop_safety: list[dict[str, Any]] = []
    request_targets = {request.target_output for request in requests}
    for case in multihop_cases:
        case_id = str(case.get("case_id", ""))
        if derived_scope == "case":
            case_store = _memory_store_from_requests(requests_by_case.get(case_id, []), threshold)
            case_executor = executor_cls(
                case_store,
                support_store=SupportKnowledgeStore.from_mquake_cases([case]),
            )
            case_planner = _build_planner(planner_mode, case_store, [case], api_model, oauth_provider)
        else:
            case_executor = executor
            case_planner = planner
        for prompt in case.get("questions", []):
            answer = case_executor.answer(prompt, case_planner)
            expected = case.get("new_answer") or ""
            derived_results.append(
                {
                    "case_id": case.get("case_id"),
                    "prompt": prompt,
                    "expected": expected,
                    "answer": answer.answer,
                    "mode": answer.mode,
                    "matched": answer.matched,
                    "memory_used": answer.memory_used,
                    "subquestions": answer.subquestions,
                    "passed": _contains(answer.answer, expected) and answer.memory_used,
                    "reason": answer.reason,
                    "plan": answer.plan,
                    "steps": answer.steps,
                }
            )

        for hop in case.get("new_single_hops", []):
            if not isinstance(hop, dict):
                continue
            prompt = str(hop.get("question") or hop.get("prompt") or "")
            expected_answer = str(hop.get("answer") or "")
            if not prompt or not expected_answer:
                continue
            if expected_answer in request_targets:
                continue
            edit, trigger = db.retrieve_memory_edit(prompt, threshold=threshold)
            supporting_hop_safety.append(
                {
                    "case_id": case.get("case_id"),
                    "prompt": prompt,
                    "expected_answer": expected_answer,
                    "matched": edit is not None,
                    "blocked": edit is None,
                    "reason": trigger.get("rejection_reason") or trigger.get("reason"),
                }
            )

    summary = {
        "direct_total": len(direct_results),
        "direct_passed": sum(1 for item in direct_results if item["passed"]),
        "derived_total": len(derived_results),
        "derived_passed": sum(1 for item in derived_results if item["passed"]),
        "supporting_hop_total": len(supporting_hop_safety),
        "supporting_hop_blocked": sum(1 for item in supporting_hop_safety if item["blocked"]),
    }
    failure_counts = {
        "direct_retrieval_failed": sum(1 for item in direct_results if not item["passed"]),
        "derived_unsupported_pattern": 0,
        "derived_subject_unresolved": 0,
        "derived_missing_support_resolver": 0,
        "derived_memory_not_used": 0,
        "derived_wrong_answer": 0,
        "supporting_hop_false_trigger": sum(1 for item in supporting_hop_safety if not item["blocked"]),
    }
    for item in derived_results:
        kind = _classify_derived_failure(item)
        if kind:
            failure_counts[kind] += 1

    report = {
        "input": str(input_path),
        "original_row_count": original_row_count,
        "evaluated_row_count": len(rows),
        "limit": limit,
        "out_dir": str(out_dir),
        "db_path": str(db_path),
        "threshold": threshold,
        "derived_scope": derived_scope,
        "planner_mode": planner_mode,
        "api_model": api_model,
        "oauth_provider": oauth_provider if planner_mode == "oauth" else None,
        "request_count": len(requests),
        "multihop_case_count": len(multihop_cases),
        "ingest_report": ingest_report.__dict__,
        "db_counts": db.counts(),
        "summary": summary,
        "failure_counts": failure_counts,
        "direct_results": direct_results,
        "derived_results": derived_results,
        "supporting_hop_safety": supporting_hop_safety,
    }

    json_path = out_dir / "mquake_update_db_report.json"
    md_path = out_dir / "mquake_update_db_report.md"
    report["report_json"] = str(json_path)
    report["report_md"] = str(md_path)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(report, md_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a quiet MQuAKE -> Update DB smoke experiment.")
    parser.add_argument("--input", default="data/examples/benchmark_samples/mquake_mini.json")
    parser.add_argument("--out", default="runs/mquake_update_db_smoke")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--derived-scope", choices=["global", "case"], default="global")
    parser.add_argument("--planner", choices=["oracle", "heuristic", "api", "oauth", "dynamic_oauth"], default="oracle")
    parser.add_argument("--api-model", default=None)
    parser.add_argument("--oauth-provider", choices=["codex", "claude"], default="codex")
    args = parser.parse_args()

    report = run(
        Path(args.input),
        Path(args.out),
        args.threshold,
        args.limit,
        args.derived_scope,
        args.planner,
        args.api_model,
        args.oauth_provider,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report_json={report['report_json']}")
    print(f"report_md={report['report_md']}")


if __name__ == "__main__":
    main()
