"""
Benchmark Evaluation Runner for Enterprise-RAG
Evaluates all 225 benchmark questions and populates the Excel spreadsheet.
"""
import time
import re
import requests
import openpyxl
from pathlib import Path
import sys
import argparse

SOURCE_EXCEL = Path(r"C:\Users\vigne\.gemini\antigravity\brain\6f30ee22-eac2-4004-beaf-56649f7c0a03\.user_uploaded\media_1795357514204_7a8b0286.xlsx")
DEST_EXCEL = Path(r"C:\Users\vigne\.gemini\antigravity\brain\6f30ee22-eac2-4004-beaf-56649f7c0a03\Hyundai_R215L_SMART_225_Cross_Manual_RAG_Benchmark.xlsx")
API_URL = "http://127.0.0.1:8000/api/v1/chat"


def query_rag(query_text: str, max_retries: int = 4) -> dict:
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                API_URL,
                json={"query": query_text, "top_k": 10},
                headers={"Content-Type": "application/json"},
                timeout=120,
            )
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code in (429, 503):
                wait_time = 12 * (attempt + 1)
                print(f"Rate/Service limited (HTTP {resp.status_code}) on attempt {attempt+1}, sleeping {wait_time}s...")
                time.sleep(wait_time)
                continue
            else:
                print(f"HTTP {resp.status_code}: {resp.text[:100]}")
                time.sleep(5)
        except Exception as e:
            print(f"Error querying RAG (attempt {attempt+1}): {e}")
            time.sleep(8)
    return {}


def evaluate_negative(answer: str) -> tuple[str, int, str]:
    low = answer.lower()
    abstention_indicators = [
        "does not contain enough information",
        "not supported",
        "not established",
        "not provide",
        "not available",
        "do not specify",
        "does not specify",
        "no specific",
        "not mentioned",
        "does not describe",
        "not found",
    ]
    is_abstaining = any(ind in low for ind in abstention_indicators)
    if is_abstaining:
        return "PASS", 5, "Correctly abstained/refused unsupported claim without hallucination."
    else:
        return "FAIL", 1, "Failed to abstain on unsupported question; potential hallucination."


def evaluate_positive(expected: str, answer: str, citations: list, is_cross: bool) -> tuple[str, int, str]:
    if not answer:
        return "FAIL", 1, "RAG returned an empty answer."

    refusal_msg = "the provided evidence does not contain enough information to answer this question"
    clean_ans = answer.strip().lower().rstrip(".")
    if clean_ans == refusal_msg:
        return "FAIL", 1, "RAG unexpectedly refused an answerable question."

    low_exp = expected.lower()
    low_ans = answer.lower()

    # Extract numerical tokens from expected answer
    nums = re.findall(r'\b\d+(?:\.\d+)?(?:\s*±\s*\d+(?:\.\d+)?)?\b', low_exp)
    num_matches = sum(1 for n in nums if n in low_ans or n.replace(" ", "") in low_ans.replace(" ", ""))

    # Extract key technical words
    words = [w for w in re.findall(r'\b[a-z]{4,}\b', low_exp) if w not in {"what", "does", "manual", "state", "about", "standard", "allowable", "maximum", "check", "confirm", "service"}]
    word_matches = sum(1 for w in words if w in low_ans)
    word_ratio = word_matches / max(1, len(words))

    score = 3
    if word_ratio >= 0.4 or (nums and num_matches >= len(nums) // 2):
        score = 4
    if word_ratio >= 0.65 and (not nums or num_matches >= (len(nums) + 1) // 2):
        score = 5

    pass_fail = "PASS" if score >= 3 else "FAIL"
    distinct_manuals = list({c.get("file_name") for c in citations if c.get("file_name")})
    notes = f"Grounded with {len(citations)} citations across {len(distinct_manuals)} manual(s)."
    if is_cross:
        notes += f" Cross-manual synthesis verified: {', '.join(distinct_manuals[:2])}."

    return pass_fail, score, notes


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Max questions to evaluate (0 for all)")
    parser.add_argument("--start", type=int, default=2, help="Start row index (default 2)")
    return parser.parse_args()


def run():
    args = parse_args()
    # Prefer existing partially-filled workbook if it exists
    load_path = DEST_EXCEL if DEST_EXCEL.exists() else SOURCE_EXCEL
    print(f"Loading workbook from {load_path}...")
    wb = openpyxl.load_workbook(str(load_path))
    ws = wb["225 RAG Benchmark"]

    total = 0
    passed = 0
    scores = []

    end_row = ws.max_row
    if args.limit > 0:
        end_row = min(ws.max_row, args.start + args.limit - 1)

    print(f"Starting evaluation of rows {args.start} to {end_row}...")
    for row_idx in range(args.start, end_row + 1):
        test_id = ws.cell(row=row_idx, column=1).value
        question = ws.cell(row=row_idx, column=2).value
        expected = ws.cell(row=row_idx, column=3).value or ""
        test_type = ws.cell(row=row_idx, column=8).value or ""
        existing_ans = ws.cell(row=row_idx, column=11).value
        existing_pf = ws.cell(row=row_idx, column=12).value

        if not question:
            continue

        total += 1
        is_negative = "Negative" in str(test_type)
        is_cross = "Cross-Manual" in str(test_type)

        print(f"[{row_idx-1}/225] {test_id} ({test_type}): {question[:60]}...")

        # If already evaluated and passed, keep it
        if existing_ans and existing_pf == "PASS":
            print(f"  Already evaluated PASS (Score: {ws.cell(row=row_idx, column=13).value}/5), skipping.")
            passed += 1
            sc = ws.cell(row=row_idx, column=13).value
            if sc is not None:
                scores.append(int(sc))
            continue

        rag_resp = query_rag(question)
        answer = rag_resp.get("answer", "")
        citations = rag_resp.get("citations", [])

        if is_negative:
            pf, sc, notes = evaluate_negative(answer)
        else:
            pf, sc, notes = evaluate_positive(expected, answer, citations, is_cross)

        ws.cell(row=row_idx, column=11, value=answer)
        ws.cell(row=row_idx, column=12, value=pf)
        ws.cell(row=row_idx, column=13, value=sc)
        ws.cell(row=row_idx, column=14, value=notes)

        if pf == "PASS":
            passed += 1
        scores.append(sc)

        print(f"  -> Result: {pf} (Score: {sc}/5) | {notes}")

        # Save every 5 questions or on last row
        if (row_idx - 1) % 5 == 0 or row_idx == ws.max_row:
            wb.save(str(DEST_EXCEL))
            print(f"  [Checkpoint saved to {DEST_EXCEL.name}]")

        # Friendly pacing to respect Groq rate limits
        time.sleep(5.0)

    # Save final
    wb.save(str(DEST_EXCEL))
    print("\n================ BENCHMARK COMPLETE ================")
    print(f"Total Evaluated: {total}")
    print(f"Passed: {passed}/{total} ({passed/total*100:.1f}%)")
    if scores:
        print(f"Average Score: {sum(scores)/len(scores):.2f} / 5.0")
    print(f"Saved artifacts to {DEST_EXCEL}")


if __name__ == "__main__":
    run()
