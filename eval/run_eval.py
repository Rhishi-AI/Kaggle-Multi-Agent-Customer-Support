import os
import sys
import json
import time
import csv
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app import run_triage, ACTIVE_LLM_PROVIDER

def main():
    eval_dir = Path(__file__).parent
    scenarios_path = eval_dir / "scenarios.json"
    results_path = eval_dir / "results.csv"

    if not scenarios_path.exists():
        print(f"Error: {scenarios_path} not found.")
        sys.exit(1)

    with open(scenarios_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    api_key = os.environ.get("GEMINI_API_KEY")
    mode = "Gemini 2.5 Flash (Live)" if api_key else "Deterministic Rule-Based (Offline Mock)"
    print(f"\n=======================================================")
    print(f" SupportGuard Evaluation Benchmark Suite")
    print(f" Mode: {mode}")
    print(f" Total Test Scenarios: {len(scenarios)}")
    print(f"=======================================================\n")

    results = []
    correct_topic = 0
    correct_urgency = 0
    total_latency = 0.0

    for idx, sc in enumerate(scenarios, 1):
        subject = sc["subject"]
        body = sc["body"]
        exp_topic = sc["expected_topic"]
        exp_urgency = sc["expected_urgency"]

        start_time = time.perf_counter()
        try:
            pred = run_triage(subject, body, api_key=api_key)
        except Exception as e:
            pred = {"topic": "Error", "urgency": "Error"}
        latency = time.perf_counter() - start_time
        total_latency += latency

        pred_topic = pred.get("topic", "Unknown")
        pred_urgency = pred.get("urgency", "Unknown")

        topic_match = (pred_topic == exp_topic)
        urgency_match = (pred_urgency == exp_urgency)

        if topic_match:
            correct_topic += 1
        if urgency_match:
            correct_urgency += 1

        results.append({
            "id": sc["id"],
            "subject": subject,
            "expected_topic": exp_topic,
            "predicted_topic": pred_topic,
            "topic_match": topic_match,
            "expected_urgency": exp_urgency,
            "predicted_urgency": pred_urgency,
            "urgency_match": urgency_match,
            "latency_seconds": round(latency, 4)
        })

        t_mark = "PASS" if topic_match else "FAIL"
        u_mark = "PASS" if urgency_match else "FAIL"
        print(f"[{idx:02d}/{len(scenarios)}] Topic: {t_mark} ('{pred_topic}' vs '{exp_topic}') | Urgency: {u_mark} ('{pred_urgency}' vs '{exp_urgency}') | {latency:.2f}s")

    # Write results CSV
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "subject", "expected_topic", "predicted_topic", "topic_match",
            "expected_urgency", "predicted_urgency", "urgency_match", "latency_seconds"
        ])
        writer.writeheader()
        writer.writerows(results)

    n = len(scenarios)
    topic_acc = (correct_topic / n) * 100
    urgency_acc = (correct_urgency / n) * 100
    avg_latency = total_latency / n

    print("\n-------------------------------------------------------")
    print(" SUMMARY BENCHMARK RESULTS")
    print("-------------------------------------------------------")
    print(f" Test Set Size:              {n} tickets")
    print(f" Topic Classification Acc:   {topic_acc:.1f}% ({correct_topic}/{n})")
    print(f" Urgency Classification Acc: {urgency_acc:.1f}% ({correct_urgency}/{n})")
    print(f" Average Triage Latency:     {avg_latency:.3f} seconds / request")
    print(f" Raw Outputs Written To:     {results_path}")
    print("-------------------------------------------------------\n")

if __name__ == "__main__":
    main()
