You are a senior AI engineering reviewer.

Review the entire codebase in this directory and produce 
a detailed report covering the following sections:

---

## 1. WHAT IS BUILT
List every file that exists and what it does in one line each.
Be specific — not "handles queries" but "runs BM25 + vector 
search, fuses with RRF, returns top 5 chunks".

---

## 2. WHAT IS WORKING
For each component, state clearly:
- Does it run without errors?
- Has it been tested end to end?
- What is the evidence it works? (test output, logs, etc.)

---

## 3. WHAT IS BROKEN OR INCOMPLETE
List every file or function that is:
- Incomplete (stubbed, TODO, pass statements)
- Broken (throws errors, wrong logic)
- Missing entirely but needed

For each issue state:
- File and function name
- Exact problem
- Severity: CRITICAL / MEDIUM / LOW

---

## 4. CODE QUALITY ISSUES
Review for:
- Functions doing more than one job
- Hardcoded values that should be in config.py
- Missing error handling (bare except, no logging)
- Missing type hints
- Using print() instead of logging
- Synchronous calls where async is needed
- Any import that suggests LangChain or LlamaIndex 
  (flag immediately — not allowed)

---

## 5. THE PIPELINE END TO END
Trace exactly what happens when:
- POST /ingest is called with a DOCX file
- POST /query is called with a question

At each step state:
- What function runs
- What it returns
- What could fail and why

---

## 6. PHASE 1 COMPLETION STATUS
Phase 1 goal is:
- DOCX ingested and chunked by clause
- Chunks embedded and stored in ChromaDB
- BM25 index built and saved
- Vector search returning results
- BM25 search returning results
- RRF fusion combining both
- Mistral generating answer from fused context
- POST /ingest and POST /query working end to end

For each item above state:
✅ Complete
⚠️ Partial — what's missing
❌ Not started

---

## 7. WHAT TO BUILD NEXT — PRIORITY ORDER
Based on the review, list the next 5 tasks in exact 
priority order.

For each task:
- What it is
- Which file to edit
- Estimated complexity: SMALL / MEDIUM / LARGE
- Why it's this priority

---

## 8. RISKS
List any architectural decisions that will cause problems
later if not addressed now. Be direct. Don't sugarcoat.

---

Rules for this review:
- Be specific, not general
- Reference actual file names and function names
- If you can't find a file that should exist, say so
- Don't suggest adding Redis, Docker, Celery, or any 
  framework not already in the stack
- Don't suggest LangChain or LlamaIndex
- The stack is: python-docx, ChromaDB, rank_bm25, 
  nomic-embed-text, Mistral via Ollama, FastAPI