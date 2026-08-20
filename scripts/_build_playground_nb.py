"""플레이그라운드 노트북 생성 — pluggable LLM(플래너+베이스) + SQLite 영속."""
import json
from pathlib import Path

SETUP = '''\
import os, sys, re
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# 프로젝트 루트('brainwash' 폴더를 담은 상위 디렉토리) 자동 탐지
root = os.path.abspath("")
while root and not os.path.isdir(os.path.join(root, "brainwash")):
    parent = os.path.dirname(root)
    if parent == root:
        break
    root = parent
if root not in sys.path:
    sys.path.insert(0, root)

from brainwash.semantic import EmbeddingMatcher, set_matcher
from brainwash.memory.update_db import UpdateDb
from brainwash.schema import CorrectionRequest
from brainwash.decomposition import (
    HybridMemoryRetriever, MemoryFirstPlanExecutor,
    SupportKnowledgeStore, OAuthCliPlanner,
)

print("임베더 로딩 중… (최초 1회)")
set_matcher(EmbeddingMatcher())   # 메모리 검색용 하이브리드(임베딩) 켜기
print("준비 완료 ✅")'''

HELPERS = '''\
# ══════════════════════════════════════════════════════════════════
#  LLM 백엔드 — 여기 한 줄만 바꾸면 플래너·베이스 모델이 통째로 스왑됨
#     "claude_cli" : 로컬 Claude Code 로그인 (키 불필요!)  ← 기본
#     "api"        : Anthropic API (ANTHROPIC_API_KEY 필요, 0.5 셀에서 설정)
#     "qwen"       : 로컬 Qwen2.5-1.5B (실제 배포/브레인워싱 대상, 빠름·플래닝 약함)
# ══════════════════════════════════════════════════════════════════
LLM_BACKEND = "claude_cli"

def llm_complete(prompt, system=""):
    if LLM_BACKEND == "api":
        from api.llm_client import LLMConfig, complete
        model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5")
        return complete("claude", prompt, system=system, config=LLMConfig(claude_model=model))
    if LLM_BACKEND == "claude_cli":
        from api.oauth_cli_client import complete
        return complete("claude", prompt, system=system)
    if LLM_BACKEND == "qwen":
        return _qwen_complete(prompt, system)
    raise ValueError(f"모르는 백엔드: {LLM_BACKEND}")

def _short(text):
    text = re.sub(r"[*_`]", "", text or "").strip()
    parts = re.split(r"(?<=[.!?])\\s|\\n", text, maxsplit=1)
    return parts[0].strip() if parts and parts[0].strip() else text.strip()

def base_answer(question):
    """메모리에 없을 때 LLM의 '원래 지식'으로 답 (짧게)."""
    return _short(llm_complete(question, system="Answer in one short phrase. No explanation."))

# 로컬 Qwen 백엔드 (LLM_BACKEND='qwen' 일 때만 사용)
_QW = {}
def _qwen_complete(prompt, system="", max_new=256):
    if not _QW:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = "Qwen/Qwen2.5-1.5B-Instruct"
        _QW["tok"] = AutoTokenizer.from_pretrained(name)
        _QW["dev"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        _QW["model"] = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map={"": _QW["dev"]}).eval()
    import torch
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text = _QW["tok"].apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = _QW["tok"](text, return_tensors="pt").to(_QW["dev"])
    with torch.no_grad():
        out = _QW["model"].generate(**inp, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=_QW["tok"].eos_token_id)
    return _QW["tok"].decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()

# ── 저장은 SQLite, 조회는 하이브리드 검색 + LLM 플래너(자동 멀티홉) ──
DB_PATH = os.path.join(root, "runs", "playground", "knowledge.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
db = UpdateDb.create(DB_PATH)          # 없으면 생성, 있으면 연다 (영속)
_NO_PLAN = "__NO_PLAN__"

def add_fact(prompt, answer, subject=None, answer_type="text", bad=None):
    meta = {"answer_type": answer_type}
    if subject:
        meta["subject"] = subject
    req = CorrectionRequest(prompt=prompt, kind="fact", target_output=answer, bad_output=bad, metadata=meta)
    rep = db.ingest_requests([req], route="memory_store")
    print(f"💾 SQLite 저장: {prompt!r} → {answer!r}   (memory_records +{rep.memory_records})")

def _store():
    return db.build_memory_store()

def list_facts():
    edits = _store().edits
    print(f"📚 저장된 사실 {len(edits)}개   (파일: {DB_PATH})")
    for e in edits:
        print(f"   {e.prompt!r} → {e.target_output!r}")

def ask(question, verbose=True):
    """LLM 플래너가 판단: 메모리로 답 → 부족하면 멀티홉 분해 → 없으면 베이스 모델."""
    store = _store()
    retriever = HybridMemoryRetriever(store)
    planner = OAuthCliPlanner(retriever, complete_func=lambda p, s: llm_complete(p, s))
    executor = MemoryFirstPlanExecutor(store, support_store=SupportKnowledgeStore([]),
                                       base_model=base_answer)
    res = executor.answer(question, planner, base_answer=_NO_PLAN)
    print(f"질문: {question!r}")
    if res.answer == _NO_PLAN:            # 플래너가 계획을 안 냄 → 베이스 모델
        ans = base_answer(question)
        print(f"➜ [베이스 모델] {ans!r}   (관련 메모리 없음 → 원래 지식)")
        return ans
    if verbose:
        for s in res.steps:
            src = {"memory_store": "메모리", "support_store": "support", "base_model": "베이스"}.get(s["source"], s["source"])
            print(f"   {s['id']}: {s['rendered_query']!r} → {_short(str(s['answer']))!r} [{src}]")
    tag = "메모리로 교정" if res.memory_used else "베이스 모델"
    print(f"➜ [{tag}] {_short(str(res.answer))!r}")
    return res.answer

def reset():
    global db
    db.close()
    try:
        if os.path.exists(DB_PATH):
            os.remove(DB_PATH)
    except OSError as e:
        print("파일 삭제 실패:", e)
    db = UpdateDb.create(DB_PATH)
    print("🧹 DB 초기화")

print(f"도우미 준비 완료 ✅   (LLM 백엔드: {LLM_BACKEND},  DB: {DB_PATH})")'''

KEY = '''\
import os
# 이 셀은 LLM_BACKEND="api" 를 쓸 때만 필요합니다. 기본(claude_cli)은 키 불필요 — 그냥 넘어가세요.
os.environ.setdefault("CLAUDE_MODEL", "claude-sonnet-5")   # api 모델 (원하면 변경)
# api 쓰려면 아래 주석 풀고 키 넣기:
# os.environ["ANTHROPIC_API_KEY"] = "<your-anthropic-api-key>"
print("설정 OK — 기본 백엔드 claude_cli는 키 불필요.")'''

EX1 = '''\
reset()
print("—— 편집 전 (메모리 없음 → 베이스 모델의 원래 지식) ——")
ask("Where is the Eiffel Tower located?")

print("\\n—— 지식 주입 (SQLite에 저장) ——")
add_fact("Where is the Eiffel Tower located?", "Busan", subject="Eiffel Tower")

print("\\n—— 편집 후 ——")
ask("Where is the Eiffel Tower located?")            # 직접 → 메모리 'Busan'
print()
ask("에펠탑은 어느 도시에 있나요?")                    # 한국어 → 메모리 'Busan'
print()
ask("Which country is the Eiffel Tower located in?") # 멀티홉! Eiffel→Busan→국가 → 'South Korea'
print()
ask("Where is the Colosseum located?")               # 무관 → 베이스 모델 (Rome)
'''

EX2 = '''\
# 영속성 확인: 새 연결을 열어도 저장한 사실이 그대로 (커널 재시작해도 유지)
fresh = UpdateDb.create(DB_PATH)
edits = fresh.build_memory_store().edits
print(f"🔁 새 연결에서 본 저장된 사실: {len(edits)}개")
for e in edits:
    print(f"   {e.prompt!r} → {e.target_output!r}")
fresh.close()'''

EX3 = '''\
# reset()  # ← 처음부터 다시 하려면 주석 해제

# ◀ 여기에 내 지식을 넣으세요 (SQLite에 저장)
add_fact("Who is the CEO of Acme Corp?", "Minji Kim", subject="Acme Corp", answer_type="person")

# ◀ 질문 — 메모리로 답, 멀티홉이면 자동 분해, 없으면 베이스 모델 (표현·언어 자유)
ask("Who runs Acme Corp?")
print()
ask("Acme Corp의 대표는 누구인가요?")
print()
list_facts()'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


nb = {
    "cells": [
        md("# BRAINWASH 지식 편집 플레이그라운드\n\n"
           "사실을 주입하면 **SQLite에 저장**되고, 질문하면 **LLM 플래너가 판단**한다:\n"
           "메모리로 답 → 부족하면 **자동 멀티홉 분해** → 관련 없으면 **베이스 모델**(원래 지식).\n\n"
           "**LLM 백엔드는 한 줄로 스왑**된다 (`LLM_BACKEND`): 테스트는 `claude_cli`, "
           "실제 배포는 로컬 `qwen`(브레인워싱 대상). 검색은 하이브리드(임베딩)라 한국어·패러프레이즈도 매칭.\n\n"
           "> ⚠️ `claude_cli` 백엔드는 질문마다 CLI를 여러 번 호출해 **느립니다**(질문당 수십 초). 정상입니다."),
        md("## 0. 준비 (최초 1회 임베더 로딩)"),
        code(SETUP),
        md("## 0.5 (선택) API 키 — `api` 백엔드일 때만\n\n"
           "**기본 `claude_cli`는 키가 필요 없습니다** (로컬 Claude Code 로그인 사용). 이 셀은 그냥 실행하고 넘어가면 됩니다.\n"
           "Anthropic API를 쓰고 싶을 때만 이 셀에서 키를 설정하세요."),
        code(KEY),
        md("## 1. 저장소 & 도우미 (한 번만 실행)\n\n"
           "- `LLM_BACKEND` — 플래너·베이스 모델 백엔드 (여기 바꿔 스왑)\n"
           "- `add_fact(질문, 답, subject=)` — SQLite에 사실 저장\n"
           "- `ask(질문)` — LLM 플래너 기반 답 (메모리 / 자동 멀티홉 / 베이스)\n"
           "- `list_facts()` · `reset()`"),
        code(HELPERS),
        md("## ① 지식 편집 — 전/후 + 자동 멀티홉\n\n"
           "**편집 전**엔 베이스 모델이 원래 지식(Paris)으로, **편집 후**(→Busan)엔 메모리가 덮어쓴다.\n"
           "`\"which country...\"` 처럼 도시로는 부족한 질문은 **자동 멀티홉**(Eiffel→Busan→국가)으로 전파돼 "
           "South Korea가 나온다. 무관한 질문은 베이스 모델이 답한다."),
        code(EX1),
        md("## ② 영속성 — 새 연결에도 남아있다"),
        code(EX2),
        md("## ③ 직접 해보기 (여기 고쳐가며 테스트)"),
        code(EX3),
        code("# 빈 셀 — 자유롭게 테스트\n"),
    ],
    "metadata": {
        "kernelspec": {"display_name": "BRAINWASH (Python 3.11)", "language": "python", "name": "brainwash"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("notebooks/knowledge_edit_playground.ipynb")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
