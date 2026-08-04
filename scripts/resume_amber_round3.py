"""Resume AMBER experiment from round 3 with higher concurrency."""
import json
import os
import sys

sys.path.insert(0, "/pfs/jinweilin/workspace/HalluScope")

from halluscope.mitigation.run_amber_mitigation import (
    VLLMEngine, run_feedback_round, print_summary
)

OUTPUT_DIR = "results/amber_timing_original"
AMBER_DATA_DIR = "/pfs/jinweilin/workspace/HalluBenchmark/AMBER/data"
IMAGE_DIR = "/pfs/jinweilin/workspace/HalluBenchmark/AMBER/image"
TARGET_URL = "http://localhost:8000/v1"
DIAGNOSIS_URL = "http://localhost:8001/v1"
MAX_WORKERS = 20
MAX_TOKENS = 512
DIAGNOSIS_MAX_TOKENS = 2048
SIMILARITY_SCORE = 0.8
MODES = ["simple", "structured_det", "structured", "suggestion"]
START_ROUND = 3
MAX_ROUNDS = 4


def load_prev_results(round_num, mode):
    """Load responses from previous round as input for next round."""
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


def main():
    target_engine = VLLMEngine(TARGET_URL, max_workers=MAX_WORKERS, max_tokens=MAX_TOKENS)
    diagnosis_engine = VLLMEngine(DIAGNOSIS_URL, max_workers=MAX_WORKERS, max_tokens=DIAGNOSIS_MAX_TOKENS)

    all_metrics = {}
    all_timing = {}

    # Load existing metrics
    for round_num in range(1, START_ROUND):
        for mode in MODES:
            timing_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "timing.json")
            if os.path.exists(timing_file):
                with open(timing_file) as f:
                    all_timing[f"round_{round_num}_{mode}"] = json.load(f)
            eval_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "eval_results.json")
            if os.path.exists(eval_file):
                with open(eval_file) as f:
                    all_metrics[f"round_{round_num}_{mode}"] = json.load(f)

    # Resume from START_ROUND
    mode_results = {}
    for mode in MODES:
        mode_results[mode] = load_prev_results(START_ROUND, mode)
        print(f"Loaded {len(mode_results[mode])} prev results for mode={mode}")

    for round_num in range(START_ROUND, MAX_ROUNDS + 1):
        for mode in MODES:
            # Skip if already done
            timing_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "timing.json")
            if os.path.exists(timing_file):
                print(f"Skipping round {round_num} {mode} (already done)")
                # Load results for next round
                resp_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "responses.jsonl")
                mode_results[mode] = [json.loads(l) for l in open(resp_file)]
                with open(timing_file) as f:
                    all_timing[f"round_{round_num}_{mode}"] = json.load(f)
                eval_file = os.path.join(OUTPUT_DIR, f"round_{round_num}", mode, "eval_results.json")
                if os.path.exists(eval_file):
                    with open(eval_file) as f:
                        all_metrics[f"round_{round_num}_{mode}"] = json.load(f)
                continue

            new_results, metrics, timing = run_feedback_round(
                target_engine, diagnosis_engine,
                IMAGE_DIR, mode_results[mode],
                mode, round_num,
                OUTPUT_DIR, AMBER_DATA_DIR,
                SIMILARITY_SCORE)
            mode_results[mode] = new_results
            all_metrics[f"round_{round_num}_{mode}"] = metrics
            all_timing[f"round_{round_num}_{mode}"] = timing

    # Save timing summary
    timing_file = os.path.join(OUTPUT_DIR, "timing_summary.json")
    with open(timing_file, "w") as f:
        json.dump(all_timing, f, indent=2)

    print("\nDone! Timing summary saved.")


if __name__ == "__main__":
    main()
