"""Run AMBER R1 from the original experiment's round_0, only CRITIC and HalluScope modes."""
import json
import os
import sys

sys.path.insert(0, "/pfs/jinweilin/workspace/HalluScope")

from halluscope.mitigation.run_amber_mitigation import (
    VLLMEngine, run_feedback_round
)

INPUT_DIR = "/pfs/jinweilin/workspace/HalluScope/results/amber_mitigation_qwen3vl8b/round_0"
OUTPUT_DIR = "/pfs/jinweilin/workspace/HalluScope/results/amber_r1_from_original"
AMBER_DATA_DIR = "/pfs/jinweilin/workspace/HalluBenchmark/AMBER/data"
IMAGE_DIR = "/pfs/jinweilin/workspace/HalluBenchmark/AMBER/image"
TARGET_URL = "http://localhost:8000/v1"
DIAGNOSIS_URL = "http://localhost:8001/v1"
MAX_WORKERS = 20
MAX_TOKENS = 512
DIAGNOSIS_MAX_TOKENS = 2048
SIMILARITY_SCORE = 0.8
MODES = ["structured_det", "structured", "suggestion"]


def main():
    target_engine = VLLMEngine(TARGET_URL, max_workers=MAX_WORKERS, max_tokens=MAX_TOKENS)
    diagnosis_engine = VLLMEngine(DIAGNOSIS_URL, max_workers=MAX_WORKERS, max_tokens=DIAGNOSIS_MAX_TOKENS)

    # Load round 0 results
    resp_file = os.path.join(INPUT_DIR, "responses.jsonl")
    prev_results = []
    with open(resp_file, "r") as f:
        for line in f:
            prev_results.append(json.loads(line))
    print(f"Loaded {len(prev_results)} baseline results from {resp_file}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for mode in MODES:
        timing_file = os.path.join(OUTPUT_DIR, "round_1", mode, "timing.json")
        if os.path.exists(timing_file):
            print(f"Skipping {mode} (already done)")
            continue

        print(f"\n{'='*60}")
        print(f"Running Round 1 - {mode}")
        print(f"{'='*60}")

        new_results, metrics, timing = run_feedback_round(
            target_engine, diagnosis_engine,
            IMAGE_DIR, prev_results,
            mode, 1,
            OUTPUT_DIR, AMBER_DATA_DIR,
            SIMILARITY_SCORE)

        print(f"  CHAIR={metrics['CHAIR']}, Hal={metrics['Hal']}, Cog={metrics['Cog']}")
        print(f"  Cost/sample={timing['avg_per_sample_s']:.2f}s, Total={timing['total_s']:.0f}s")

    print("\nDone!")


if __name__ == "__main__":
    main()
