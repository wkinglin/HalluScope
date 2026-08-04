"""Resume AMBER LLaVA experiment from round 2 structured_det."""
import json
import os
import sys

sys.path.insert(0, "/pfs/jinweilin/workspace/HalluScope")

from halluscope.mitigation.run_amber_mitigation import (
    VLLMEngine, run_feedback_round, print_summary
)

OUTPUT_DIR = "/pfs/jinweilin/workspace/HalluScope/results/amber_mitigation_llava7b"
AMBER_DATA_DIR = "/pfs/jinweilin/workspace/HalluBenchmark/AMBER/data"
IMAGE_DIR = "/pfs/jinweilin/workspace/HalluBenchmark/AMBER/image"
TARGET_URL = "http://localhost:8000/v1"
DIAGNOSIS_URL = "http://localhost:8001/v1"
MAX_WORKERS = 20
MAX_TOKENS = 512
DIAGNOSIS_MAX_TOKENS = 2048
SIMILARITY_SCORE = 0.8
MODES = ["simple", "structured_det", "structured", "suggestion"]
MAX_ROUNDS = 4


def load_prev_results(round_num, mode):
    prev_round = round_num - 1
    if prev_round == 0:
        resp_file = os.path.join(OUTPUT_DIR, "round_0", "responses.jsonl")
    else:
        resp_file = os.path.join(OUTPUT_DIR, f"round_{prev_round}", mode, "responses.jsonl")
    results = []
    with open(resp_file, "r") as f:
        for line in f:
            results.append(json.loads(line))
    return results


def is_round_done(round_num, mode):
    timing_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "timing.json")
    return os.path.exists(timing_file)


def main():
    target_engine = VLLMEngine(TARGET_URL, max_workers=MAX_WORKERS, max_tokens=MAX_TOKENS)
    diagnosis_engine = VLLMEngine(DIAGNOSIS_URL, max_workers=20, max_tokens=DIAGNOSIS_MAX_TOKENS)

    all_metrics = {}
    all_timing = {}

    for round_num in range(2, MAX_ROUNDS + 1):
        for mode in MODES:
            if is_round_done(round_num, mode):
                print(f"Skipping round {round_num} {mode} (already done)")
                continue

            prev_results = load_prev_results(round_num, mode)
            print(f"Loaded {len(prev_results)} prev results for round {round_num} mode={mode}")

            new_results, metrics, timing = run_feedback_round(
                target_engine, diagnosis_engine,
                IMAGE_DIR, prev_results,
                mode, round_num,
                OUTPUT_DIR, AMBER_DATA_DIR,
                SIMILARITY_SCORE)
            all_metrics[f"round_{round_num}_{mode}"] = metrics
            all_timing[f"round_{round_num}_{mode}"] = timing

    # Print final summary
    print("\n" + "=" * 80)
    print("COMPLETED ROUNDS:")
    for round_num in range(1, MAX_ROUNDS + 1):
        for mode in MODES:
            eval_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "eval_results.json")
            if os.path.exists(eval_file):
                with open(eval_file) as f:
                    m = json.load(f)["metrics"]
                print(f"  R{round_num} {mode}: CHAIR={m['CHAIR']}, Cover={m['Cover']}, Hal={m['Hal']}, Cog={m['Cog']}")

    print("\nDone!")


if __name__ == "__main__":
    main()
