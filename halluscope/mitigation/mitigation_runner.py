import json
import argparse
import copy
import traceback
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from PIL import Image

from halluscope.mitigation.mcq_evaluator import (
    extract_mcq_answer, compare_answers, format_choices,
    has_hallucinations, count_hallucinations,
)
from halluscope.mitigation.answer_judge import judge_correctness_batch
from halluscope.mitigation.inference_engine import create_engine
from halluscope.mitigation.feedback_utils import (
    strip_hallucination_types, extract_suggestion,
    generate_structured_summary, generate_structured_summary_from_detection,
    load_image_absolute,
    load_image_relative, SKIP_DIAGNOSIS_MODES,
)
from halluscope.prompts.eval_prompt import (
    SYSTEM_PROMPT, INSTRUCTION, INPUT_TEMPLATE_NO_IMAGE,
    SYSTEM_PROMPT_WITH_SUGGESTION,
)
from halluscope.prompts.reanswer_prompts import (
    FREEFORM_SYSTEM_PROMPT, FREEFORM_INSTRUCTION,
    FREEFORM_REANSWER_SYSTEM_PROMPT,
    FREEFORM_SIMPLE_INSTRUCTION, FREEFORM_SIMPLE_PLUS_INSTRUCTION,
    FREEFORM_DET_ONLY_INSTRUCTION,
    FREEFORM_STRUCTURED_INSTRUCTION,
    FREEFORM_STRUCTURED_WITH_RESPONSE_INSTRUCTION,
    FREEFORM_SUGGESTION_INSTRUCTION,
    FREEFORM_NO_HALLUCINATION_INSTRUCTION,
    MCQ_SYSTEM_PROMPT, MCQ_INSTRUCTION,
    REANSWER_SYSTEM_PROMPT, REANSWER_INSTRUCTION,
    REANSWER_INSTRUCTION_NO_HALLUCINATION,
    MCQ_SIMPLE_INSTRUCTION, MCQ_SIMPLE_PLUS_INSTRUCTION,
    MCQ_DET_ONLY_INSTRUCTION,
    MCQ_STRUCTURED_INSTRUCTION, MCQ_STRUCTURED_PLUS_INSTRUCTION,
    MCQ_SUGGESTION_INSTRUCTION, MCQ_NO_HALLUCINATION_INSTRUCTION,
)

ALL_MODES = [
    "simple",
    "simple_plus",
    "det_only",
    "structured",
    "structured_plus",
    "suggestion",
    "structured_det",
    "structured_cls",
    "suggestion_cls",
]
ALL_STRATEGIES = ["wrong_only", "all"]

MODE_ALIASES = {
    "structured_cls": "structured",
    "suggestion_cls": "suggestion",
}


class DataAdapter(ABC):
    @abstractmethod
    def load_image(self, sample: Dict) -> Image.Image: ...

    @abstractmethod
    def get_response(self, sample: Dict) -> str: ...

    @abstractmethod
    def set_response(self, sample: Dict, response: str) -> None: ...

    @abstractmethod
    def build_initial_message(self, sample: Dict) -> List[Dict]: ...

    @abstractmethod
    def build_reanswer_message(self, sample: Dict, mode: str) -> List[Dict]: ...

    @abstractmethod
    def evaluate_batch(self, samples: List[Dict], response_key: str, **kwargs) -> List[bool]: ...

    @abstractmethod
    def is_correct(self, sample: Dict) -> bool: ...


class FreeformAdapter(DataAdapter):
    def load_image(self, sample):
        return load_image_absolute(sample)

    def get_response(self, sample):
        return sample.get('model_response', '')

    def set_response(self, sample, response):
        sample['model_response'] = response

    def build_initial_message(self, sample):
        text = FREEFORM_INSTRUCTION.format(question=sample['question'])
        return [
            {"role": "system", "content": FREEFORM_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": text}
            ]}
        ]

    def build_reanswer_message(self, sample, mode):
        diagnosed = sample.get('diagnosed_response', '')
        q = sample['question']
        prev = self.get_response(sample)

        if mode == "simple":
            text = FREEFORM_SIMPLE_INSTRUCTION.format(question=q)
        elif mode == "simple_plus":
            text = FREEFORM_SIMPLE_PLUS_INSTRUCTION.format(question=q, previous_response=prev)
        elif mode in ("det_only", "structured_det", "structured", "structured_plus", "suggestion"):
            if not has_hallucinations(diagnosed):
                text = FREEFORM_NO_HALLUCINATION_INSTRUCTION.format(question=q)
            elif mode == "det_only":
                text = FREEFORM_DET_ONLY_INSTRUCTION.format(
                    question=q, diagnosed_response=strip_hallucination_types(diagnosed))
            elif mode == "structured_det":
                summary = generate_structured_summary_from_detection(
                    strip_hallucination_types(diagnosed))
                if summary:
                    text = FREEFORM_STRUCTURED_INSTRUCTION.format(question=q, structured_summary=summary)
                else:
                    text = FREEFORM_NO_HALLUCINATION_INSTRUCTION.format(question=q)
            elif mode == "structured":
                summary = generate_structured_summary(diagnosed)
                if summary:
                    text = FREEFORM_STRUCTURED_INSTRUCTION.format(question=q, structured_summary=summary)
                else:
                    text = FREEFORM_NO_HALLUCINATION_INSTRUCTION.format(question=q)
            elif mode == "structured_plus":
                summary = generate_structured_summary(diagnosed)
                if summary:
                    text = FREEFORM_STRUCTURED_WITH_RESPONSE_INSTRUCTION.format(
                        question=q, structured_summary=summary, previous_response=prev)
                else:
                    text = FREEFORM_NO_HALLUCINATION_INSTRUCTION.format(question=q)
            elif mode == "suggestion":
                suggestion = sample.get('suggestion', '')
                if suggestion:
                    text = FREEFORM_SUGGESTION_INSTRUCTION.format(question=q, suggestion=suggestion)
                else:
                    text = FREEFORM_NO_HALLUCINATION_INSTRUCTION.format(question=q)
        else:
            text = FREEFORM_NO_HALLUCINATION_INSTRUCTION.format(question=q)

        return [
            {"role": "system", "content": FREEFORM_REANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": text}
            ]}
        ]

    def evaluate_batch(self, samples, response_key='reanswer_response', max_workers=16, **kwargs):
        return judge_correctness_batch(samples, response_key=response_key, max_workers=max_workers)

    def is_correct(self, sample):
        return sample.get('reanswer_correct', False)


class MCQAdapter(DataAdapter):
    def __init__(self, image_base_dir: str):
        self.image_base_dir = image_base_dir

    def load_image(self, sample):
        return load_image_relative(sample, self.image_base_dir)

    def get_response(self, sample):
        return sample.get('latest_response', sample.get('initial_response', ''))

    def set_response(self, sample, response):
        sample['latest_response'] = response

    def build_initial_message(self, sample):
        choices_text = format_choices(sample.get('choices', []))
        text = MCQ_INSTRUCTION.format(question=sample['question'], choices=choices_text)
        return [
            {"role": "system", "content": MCQ_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": text}
            ]}
        ]

    def build_reanswer_message(self, sample, mode):
        diagnosed = sample.get('diagnosed_response', '')
        q = sample['question']
        choices_text = format_choices(sample.get('choices', []))
        prev = self.get_response(sample)

        if mode == "simple":
            text = MCQ_SIMPLE_INSTRUCTION.format(question=q, choices=choices_text)
        elif mode == "simple_plus":
            text = MCQ_SIMPLE_PLUS_INSTRUCTION.format(
                question=q, choices=choices_text, previous_response=prev)
        elif mode in ("det_only", "structured_det", "structured", "structured_plus", "suggestion"):
            if not has_hallucinations(diagnosed):
                text = MCQ_NO_HALLUCINATION_INSTRUCTION.format(question=q, choices=choices_text)
            elif mode == "det_only":
                text = MCQ_DET_ONLY_INSTRUCTION.format(
                    question=q, choices=choices_text,
                    diagnosed_response=strip_hallucination_types(diagnosed))
            elif mode == "structured_det":
                summary = generate_structured_summary_from_detection(
                    strip_hallucination_types(diagnosed))
                if summary:
                    text = MCQ_STRUCTURED_INSTRUCTION.format(
                        question=q, choices=choices_text, structured_summary=summary)
                else:
                    text = MCQ_NO_HALLUCINATION_INSTRUCTION.format(question=q, choices=choices_text)
            elif mode == "structured":
                summary = generate_structured_summary(diagnosed)
                if summary:
                    text = MCQ_STRUCTURED_INSTRUCTION.format(
                        question=q, choices=choices_text, structured_summary=summary)
                else:
                    text = MCQ_NO_HALLUCINATION_INSTRUCTION.format(question=q, choices=choices_text)
            elif mode == "structured_plus":
                summary = generate_structured_summary(diagnosed)
                if summary:
                    text = MCQ_STRUCTURED_PLUS_INSTRUCTION.format(
                        question=q, choices=choices_text,
                        structured_summary=summary, previous_response=prev)
                else:
                    text = MCQ_NO_HALLUCINATION_INSTRUCTION.format(question=q, choices=choices_text)
            elif mode == "suggestion":
                suggestion = sample.get('suggestion', '')
                if suggestion:
                    text = MCQ_SUGGESTION_INSTRUCTION.format(
                        question=q, choices=choices_text, suggestion=suggestion)
                else:
                    text = MCQ_NO_HALLUCINATION_INSTRUCTION.format(question=q, choices=choices_text)
        else:
            text = MCQ_NO_HALLUCINATION_INSTRUCTION.format(question=q, choices=choices_text)

        return [
            {"role": "system", "content": REANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": text}
            ]}
        ]

    def evaluate_batch(self, samples, response_key='reanswer_response', **kwargs):
        results = []
        for s in samples:
            resp = s.get(response_key, '')
            answer = extract_mcq_answer(resp, len(s.get('choices', [])))
            gt = s.get('ground_truth', '')
            s['reanswer_answer'] = answer
            results.append(compare_answers(answer, gt))
        return results

    def is_correct(self, sample):
        return sample.get('reanswer_correct', False)


class MitigationRunner:
    def __init__(self, adapter: DataAdapter, mode: str, strategy: str,
                 max_rounds: int, diagnosis_model: str, target_model: str,
                 input_path: str, output_dir: str,
                 base_total: int, base_correct: int,
                 batch_size: int = 16, judge_workers: int = 16,
                 max_samples: Optional[int] = None):
        self.adapter = adapter
        self.mode = MODE_ALIASES.get(mode, mode)
        self.strategy = strategy
        self.max_rounds = max_rounds
        self.diagnosis_model = diagnosis_model
        self.target_model = target_model
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base_total = base_total
        self.base_correct = base_correct
        self.batch_size = batch_size
        self.judge_workers = judge_workers
        self.max_samples = max_samples

    def _content_to_text(self, content) -> str:
        if isinstance(content, str):
            return content

        parts = []
        for item in content:
            if item.get('type') == 'text':
                parts.append(item.get('text', ''))
            elif item.get('type') == 'image':
                parts.append('<image>')
        return "\n".join(parts)

    def _append_mitigation_message(
        self,
        sample: Dict,
        round_num: int,
        phase: str,
        role: str,
        content,
        **extra,
    ) -> None:
        entry = {
            'round': round_num,
            'phase': phase,
            'role': role,
            'content': copy.deepcopy(content),
        }
        entry.update(extra)
        sample.setdefault('mitigation_history', []).append(entry)

    def _append_diagnosis_record(
        self,
        sample: Dict,
        round_num: int,
        prompt_message: List[Dict],
        response: str,
        **extra,
    ) -> None:
        entry = {
            'round': round_num,
            'prompt': copy.deepcopy(prompt_message),
            'response': response,
        }
        entry.update(extra)
        sample.setdefault('diagnosis_records', []).append(entry)

    def _history_to_messages(self, sample: Dict) -> List[Dict]:
        return [
            {
                'role': msg.get('role', 'user'),
                'content': copy.deepcopy(msg.get('content', '')),
            }
            for msg in sample.get('mitigation_history', [])
        ]

    def _merge_followup_prompt(self, prompt_message: List[Dict]) -> Dict:
        system_text = ""
        user_message = None

        for msg in prompt_message:
            if msg.get('role') == 'system':
                system_text = self._content_to_text(msg.get('content', ''))
            elif msg.get('role') == 'user':
                user_message = msg

        if user_message is None:
            return {"role": "user", "content": system_text}

        user_content = copy.deepcopy(user_message.get('content', ''))
        if isinstance(user_content, str):
            merged_text = f"{system_text}\n\n{user_content}".strip() if system_text else user_content
            return {"role": "user", "content": merged_text}

        merged_content = []
        text_merged = False
        for item in user_content:
            if item.get('type') == 'image':
                continue
            if item.get('type') == 'text' and not text_merged:
                text = item.get('text', '')
                merged_text = f"{system_text}\n\n{text}".strip() if system_text else text
                new_item = copy.deepcopy(item)
                new_item['text'] = merged_text
                merged_content.append(new_item)
                text_merged = True
            else:
                merged_content.append(copy.deepcopy(item))

        if system_text and not text_merged:
            merged_content.append({"type": "text", "text": system_text})

        return {"role": "user", "content": merged_content}

    def _ensure_sample_state(self, sample: Dict) -> None:
        history = sample.setdefault('mitigation_history', [])
        sample.setdefault('diagnosis_records', [])
        if history:
            return

        initial_message = self.adapter.build_initial_message(sample)
        initial_response = self.adapter.get_response(sample)
        sample['initial_response'] = initial_response
        for msg in initial_message:
            self._append_mitigation_message(
                sample,
                round_num=0,
                phase='initial_prompt',
                role=msg.get('role', 'unknown'),
                content=msg.get('content', ''),
            )
        self._append_mitigation_message(
            sample,
            round_num=0,
            phase='initial_response',
            role='assistant',
            content=initial_response,
        )

    def _coerce_correct_flag(self, value) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {'true', '1', 'yes', 'y', 'correct'}:
                return True
            if normalized in {'false', '0', 'no', 'n', 'wrong', 'incorrect'}:
                return False
        return None

    def _split_initial_wrong_samples(self, samples: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        known_flags = []
        for sample in samples:
            flag = None
            for key in ('is_correct', 'correct'):
                if key in sample:
                    flag = self._coerce_correct_flag(sample.get(key))
                    if flag is not None:
                        break
            known_flags.append(flag)

        if any(flag is not None for flag in known_flags):
            initially_wrong = []
            initially_correct = []
            for sample, flag in zip(samples, known_flags):
                self._ensure_sample_state(sample)
                sample['initial_correct'] = bool(flag)
                if flag:
                    initially_correct.append(sample)
                else:
                    initially_wrong.append(sample)
            return initially_wrong, initially_correct

        print("No initial correctness flag found, evaluating initial responses...")
        response_key = 'model_response' if isinstance(self.adapter, FreeformAdapter) else 'latest_response'
        correctness = self.adapter.evaluate_batch(
            samples, response_key=response_key, max_workers=self.judge_workers)

        initially_wrong = []
        initially_correct = []
        for sample, is_correct in zip(samples, correctness):
            self._ensure_sample_state(sample)
            sample['initial_correct'] = is_correct
            sample['is_correct'] = is_correct
            if is_correct:
                initially_correct.append(sample)
            else:
                initially_wrong.append(sample)
        return initially_wrong, initially_correct

    def run_diagnosis_batch(self, engine, samples, round_num: int):
        if self.mode in SKIP_DIAGNOSIS_MODES:
            return samples

        system_prompt = SYSTEM_PROMPT_WITH_SUGGESTION if self.mode == "suggestion" else SYSTEM_PROMPT
        results = []
        for batch_start in tqdm(range(0, len(samples), self.batch_size), desc="Diagnosing"):
            batch = samples[batch_start:batch_start + self.batch_size]
            try:
                messages, images = [], []
                message_map = {}
                for s in batch:
                    response = self.adapter.get_response(s)
                    input_text = INPUT_TEMPLATE_NO_IMAGE.format(
                        question=s.get('question', ''), answer=response)
                    text = (INSTRUCTION + "\n\n" + input_text) if INSTRUCTION else input_text
                    prompt_message = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": [
                            {"type": "image"}, {"type": "text", "text": text}
                        ]}
                    ]
                    messages.append(prompt_message)
                    message_map[id(s)] = prompt_message
                    images.append(self.adapter.load_image(s))
                responses = engine.infer_batch(messages, images)
                for s, resp in zip(batch, responses):
                    prompt_message = message_map[id(s)]
                    self._ensure_sample_state(s)
                    s['diagnosed_response'] = resp
                    s['has_hallucinations'] = has_hallucinations(resp)
                    s['hallucination_types'] = count_hallucinations(resp)
                    if self.mode == "suggestion":
                        s['suggestion'] = extract_suggestion(resp)
                    self._append_diagnosis_record(
                        s,
                        round_num=round_num,
                        prompt_message=prompt_message,
                        response=resp,
                        has_hallucinations=s['has_hallucinations'],
                        hallucination_types=s['hallucination_types'],
                        suggestion=s.get('suggestion', ''),
                    )
                    results.append(s)
            except Exception as e:
                print(f"Diagnosis error at batch {batch_start}: {e}")
                for s in batch:
                    self._ensure_sample_state(s)
                    s['diagnosed_response'] = self.adapter.get_response(s)
                    s['has_hallucinations'] = False
                    s['hallucination_types'] = {}
                    if self.mode == "suggestion":
                        s['suggestion'] = ''
                    self._append_diagnosis_record(
                        s,
                        round_num=round_num,
                        prompt_message=[],
                        response=s['diagnosed_response'],
                        has_hallucinations=False,
                        hallucination_types={},
                        suggestion=s.get('suggestion', ''),
                        error=str(e),
                    )
                    results.append(s)
        return results

    def run_reanswer_batch(self, engine, samples, round_num: int):
        results = []
        for batch_start in tqdm(range(0, len(samples), self.batch_size), desc=f"Re-answering ({self.mode})"):
            batch = samples[batch_start:batch_start + self.batch_size]
            try:
                messages, images = [], []
                message_map = {}
                for s in batch:
                    self._ensure_sample_state(s)
                    prompt_message = self.adapter.build_reanswer_message(s, self.mode)
                    followup_user = self._merge_followup_prompt(prompt_message)
                    full_history = self._history_to_messages(s) + [followup_user]
                    messages.append(full_history)
                    message_map[id(s)] = followup_user
                    images.append(self.adapter.load_image(s))
                responses = engine.infer_batch(messages, images)
                for s, resp in zip(batch, responses):
                    followup_user = message_map[id(s)]
                    s['reanswer_response'] = resp
                    self._append_mitigation_message(
                        s,
                        round_num=round_num,
                        phase='repair_prompt',
                        role=followup_user.get('role', 'user'),
                        content=followup_user.get('content', ''),
                    )
                    self._append_mitigation_message(
                        s,
                        round_num=round_num,
                        phase='repair_response',
                        role='assistant',
                        content=resp,
                    )
                    results.append(s)
            except Exception as e:
                print(f"Reanswer error at batch {batch_start}: {e}")
                traceback.print_exc()
                for s in batch:
                    self._ensure_sample_state(s)
                    s['reanswer_response'] = ''
                    self._append_mitigation_message(
                        s,
                        round_num=round_num,
                        phase='repair_response',
                        role='assistant',
                        content='',
                        error=str(e),
                    )
                    results.append(s)
        return results

    def run(self):
        print(f"Loading data from {self.input_path}")
        with open(self.input_path, 'r', encoding='utf-8') as f:
            all_data = json.load(f)
        if self.max_samples:
            all_data = all_data[:self.max_samples]

        total_samples = len(all_data)
        print(f"Loaded {total_samples} samples, mode={self.mode}, strategy={self.strategy}, "
              f"max_rounds={self.max_rounds}")

        if self.strategy == "wrong_only":
            return self._run_wrong_only(all_data)
        else:
            return self._run_all(all_data)

    def _run_wrong_only(self, all_data):
        tracked_samples, initially_correct = self._split_initial_wrong_samples(all_data)
        total_wrong = len(tracked_samples)
        cumulative_corrected = 0
        round_stats = []

        print(f"Initial wrong samples selected for mitigation: {total_wrong}")
        print(f"Initial correct samples excluded from mitigation rounds: {len(initially_correct)}")

        if total_wrong == 0:
            print("No initially wrong samples found. Nothing to run.")
            self._save_and_report([], len(all_data))
            return []

        for round_num in range(1, self.max_rounds + 1):
            if not tracked_samples:
                print(f"\nRound {round_num}: No more wrong samples. Stopping.")
                break

            print(f"\n{'='*60}")
            print(f"Round {round_num}: processing all {len(tracked_samples)} initially wrong samples")
            print(f"{'='*60}")

            round_dir = self.output_dir / f"round_{round_num}"
            round_dir.mkdir(parents=True, exist_ok=True)

            if self.mode not in SKIP_DIAGNOSIS_MODES:
                print(f"Loading diagnosis model: {self.diagnosis_model}")
                diag_engine = create_engine(model_path=self.diagnosis_model)
                diagnosed = self.run_diagnosis_batch(diag_engine, tracked_samples, round_num)
                del diag_engine
                with open(round_dir / "diagnosed.json", 'w', encoding='utf-8') as f:
                    json.dump(diagnosed, f, ensure_ascii=False, indent=2)
            else:
                diagnosed = tracked_samples

            print(f"Loading target model: {self.target_model}")
            target_engine = create_engine(model_path=self.target_model)
            reanswered = self.run_reanswer_batch(target_engine, diagnosed, round_num)
            del target_engine

            print("Judging correctness...")
            correctness = self.adapter.evaluate_batch(
                reanswered, response_key='reanswer_response', max_workers=self.judge_workers)
            for s, c in zip(reanswered, correctness):
                s['reanswer_correct'] = c

            newly_corrected = [s for s in reanswered if s.get('reanswer_correct')]
            current_wrong = [s for s in reanswered if not s.get('reanswer_correct')]
            cumulative_corrected += len(newly_corrected)

            for s in current_wrong:
                self.adapter.set_response(s, s.get('reanswer_response', ''))

            round_stat = {
                'round': round_num,
                'input_count': len(reanswered),
                'current_correct': len(newly_corrected),
                'current_wrong': len(current_wrong),
                'round_accuracy': len(newly_corrected) / len(reanswered) if reanswered else 0,
                'cumulative_corrected': cumulative_corrected,
                'cumulative_correction_rate': cumulative_corrected / total_wrong if total_wrong else 0,
                'equiv_full_acc': (self.base_correct + cumulative_corrected) / self.base_total if self.base_total else 0,
                'W2C': len(newly_corrected),
                'C2W': 0,
                'net_gain': cumulative_corrected,
            }
            round_stats.append(round_stat)
            self._print_round_stat(round_stat)

            with open(round_dir / "corrected.json", 'w', encoding='utf-8') as f:
                json.dump(newly_corrected, f, ensure_ascii=False, indent=2)
            with open(round_dir / "still_wrong.json", 'w', encoding='utf-8') as f:
                json.dump(current_wrong, f, ensure_ascii=False, indent=2)
            with open(round_dir / "results.json", 'w', encoding='utf-8') as f:
                json.dump(reanswered, f, ensure_ascii=False, indent=2)

            tracked_samples = current_wrong

        self._save_and_report(round_stats, len(all_data))
        return round_stats

    def _run_all(self, all_data):
        total_samples = len(all_data)

        print("Running initial evaluation...")
        init_correctness = self.adapter.evaluate_batch(
            all_data, response_key='model_response', max_workers=self.judge_workers)
        prev_correct_ids = set()
        for s, c in zip(all_data, init_correctness):
            s['is_correct'] = c
            if c:
                prev_correct_ids.add(s.get('id', ''))

        print(f"Initial: {len(prev_correct_ids)}/{total_samples} correct "
              f"({len(prev_correct_ids)/total_samples:.1%})")

        round_stats = []
        samples = all_data

        for round_num in range(1, self.max_rounds + 1):
            print(f"\n{'='*60}")
            print(f"Round {round_num}: processing all {len(samples)} samples")
            print(f"{'='*60}")

            round_dir = self.output_dir / f"round_{round_num}"
            round_dir.mkdir(parents=True, exist_ok=True)

            if self.mode not in SKIP_DIAGNOSIS_MODES:
                print(f"Loading diagnosis model: {self.diagnosis_model}")
                diag_engine = create_engine(model_path=self.diagnosis_model)
                diagnosed = self.run_diagnosis_batch(diag_engine, samples, round_num)
                del diag_engine
                with open(round_dir / "diagnosed.json", 'w', encoding='utf-8') as f:
                    json.dump(diagnosed, f, ensure_ascii=False, indent=2)
            else:
                diagnosed = samples

            print(f"Loading target model: {self.target_model}")
            target_engine = create_engine(model_path=self.target_model)
            reanswered = self.run_reanswer_batch(target_engine, diagnosed, round_num)
            del target_engine

            print("Judging correctness...")
            correctness = self.adapter.evaluate_batch(
                reanswered, response_key='reanswer_response', max_workers=self.judge_workers)

            curr_correct_ids = set()
            for s, c in zip(reanswered, correctness):
                s['reanswer_correct'] = c
                if c:
                    curr_correct_ids.add(s.get('id', ''))

            w2c = curr_correct_ids - prev_correct_ids
            c2w = prev_correct_ids - curr_correct_ids
            net_gain = len(w2c) - len(c2w)

            for s in reanswered:
                self.adapter.set_response(s, s.get('reanswer_response', ''))

            round_stat = {
                'round': round_num,
                'input_count': len(reanswered),
                'total_correct': len(curr_correct_ids),
                'total_wrong': total_samples - len(curr_correct_ids),
                'W2C': len(w2c),
                'C2W': len(c2w),
                'net_gain': net_gain,
                'accuracy': len(curr_correct_ids) / total_samples if total_samples else 0,
                'equiv_full_acc': len(curr_correct_ids) / total_samples if total_samples else 0,
            }
            round_stats.append(round_stat)

            print(f"\n[Round {round_num} Results]")
            print(f"  Correct: {len(curr_correct_ids)}/{total_samples} ({round_stat['accuracy']:.1%})")
            print(f"  W2C: {len(w2c)}, C2W: {len(c2w)}, Net: {net_gain:+d}")

            corrected_samples = [s for s in reanswered if s.get('id', '') in w2c]
            degraded_samples = [s for s in reanswered if s.get('id', '') in c2w]
            with open(round_dir / "w2c.json", 'w', encoding='utf-8') as f:
                json.dump(corrected_samples, f, ensure_ascii=False, indent=2)
            with open(round_dir / "c2w.json", 'w', encoding='utf-8') as f:
                json.dump(degraded_samples, f, ensure_ascii=False, indent=2)
            with open(round_dir / "results.json", 'w', encoding='utf-8') as f:
                json.dump(reanswered, f, ensure_ascii=False, indent=2)

            prev_correct_ids = curr_correct_ids
            samples = reanswered

        self._save_and_report_all(round_stats, total_samples)
        return round_stats

    def _print_round_stat(self, stat):
        print(f"\n[Round {stat['round']} Results]")
        print(f"  Correct now: {stat['current_correct']}/{stat['input_count']} "
              f"({stat['round_accuracy']:.1%})")
        print(f"  Cumulative corrected from initial wrong set: {stat['cumulative_corrected']} "
              f"({stat['cumulative_correction_rate']:.1%})")
        print(f"  W2C: {stat['W2C']}, C2W: {stat['C2W']}")
        print(f"  Equiv full acc: {stat['equiv_full_acc']:.4f}")

    def _save_and_report(self, round_stats, total_input):
        summary = {
            'mode': self.mode,
            'strategy': self.strategy,
            'diagnosis_model': self.diagnosis_model,
            'target_model': self.target_model,
            'total_input': total_input,
            'base_total': self.base_total,
            'base_correct': self.base_correct,
            'rounds': round_stats,
        }
        with open(self.output_dir / "summary.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        self._print_summary_table(round_stats)

    def _save_and_report_all(self, round_stats, total_samples):
        summary = {
            'mode': self.mode,
            'strategy': self.strategy,
            'diagnosis_model': self.diagnosis_model,
            'target_model': self.target_model,
            'total_samples': total_samples,
            'rounds': round_stats,
        }
        with open(self.output_dir / "summary.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*70}")
        print(f"MULTI-ROUND SUMMARY (mode={self.mode}, strategy=all)")
        print(f"{'='*70}")
        print(f"{'Round':>6} {'Total':>8} {'Correct':>8} {'Acc':>8} {'W2C':>6} {'C2W':>6} {'Net':>6}")
        print("-" * 70)
        for stat in round_stats:
            print(f"{stat['round']:>6} {stat['input_count']:>8} {stat['total_correct']:>8} "
                  f"{stat['accuracy']:>7.1%} {stat['W2C']:>6} {stat['C2W']:>6} "
                  f"{stat['net_gain']:>+5d}")
        print(f"{'='*70}")

    def _print_summary_table(self, round_stats):
        print(f"\n{'='*70}")
        print(f"MULTI-ROUND SUMMARY (mode={self.mode}, strategy=wrong_only)")
        print(f"{'='*70}")
        print(f"{'Round':>6} {'Input':>8} {'Correct':>8} {'Acc':>8} {'W2C':>6} {'C2W':>6} {'FullAcc':>8}")
        print("-" * 70)
        for stat in round_stats:
            print(f"{stat['round']:>6} {stat['input_count']:>8} {stat['current_correct']:>8} "
                  f"{stat['round_accuracy']:>7.1%} {stat['W2C']:>6} {stat['C2W']:>6} "
                  f"{stat['equiv_full_acc']:>7.4f}")
        print(f"{'='*70}")


def cmd_infer(args):
    adapter = _make_adapter(args.data_type, getattr(args, 'image_base_dir', None))

    print(f"Loading data from {args.input}")
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if args.max_samples:
        data = data[:args.max_samples]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    engine = create_engine(model_path=args.model)

    results = []
    for batch_start in tqdm(range(0, len(data), args.batch_size), desc="Inferring"):
        batch = data[batch_start:batch_start + args.batch_size]
        try:
            messages, images = [], []
            for s in batch:
                messages.append(adapter.build_initial_message(s))
                images.append(adapter.load_image(s))
            responses = engine.infer_batch(messages, images)
            for s, resp in zip(batch, responses):
                adapter.set_response(s, resp)
                results.append(s)
        except Exception as e:
            print(f"Inference error at batch {batch_start}: {e}")
            for s in batch:
                adapter.set_response(s, '')
                results.append(s)
    del engine

    print("Judging correctness...")
    response_key = 'model_response' if args.data_type == 'freeform' else 'latest_response'
    correctness = adapter.evaluate_batch(results, response_key=response_key, max_workers=args.judge_workers)
    for s, c in zip(results, correctness):
        s['is_correct'] = c

    correct_samples = [s for s in results if s.get('is_correct')]
    wrong_samples = [s for s in results if not s.get('is_correct')]
    print(f"\nResults: {len(correct_samples)}/{len(results)} correct "
          f"({len(correct_samples)/len(results):.1%})")

    with open(output_dir / "results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(output_dir / "correct_samples.json", 'w', encoding='utf-8') as f:
        json.dump(correct_samples, f, ensure_ascii=False, indent=2)
    with open(output_dir / "wrong_samples.json", 'w', encoding='utf-8') as f:
        json.dump(wrong_samples, f, ensure_ascii=False, indent=2)


def cmd_feedback(args):
    adapter = _make_adapter(args.data_type, getattr(args, 'image_base_dir', None))
    runner = MitigationRunner(
        adapter=adapter,
        mode=args.mode,
        strategy=args.strategy,
        max_rounds=args.max_rounds,
        diagnosis_model=args.diagnosis_model or '',
        target_model=args.target_model,
        input_path=args.input,
        output_dir=args.output_dir,
        base_total=args.base_total,
        base_correct=args.base_correct,
        batch_size=args.batch_size,
        judge_workers=args.judge_workers,
        max_samples=args.max_samples,
    )
    runner.run()


def _make_adapter(data_type, image_base_dir=None):
    if data_type == 'mcq':
        if not image_base_dir:
            raise ValueError("--image_base_dir is required for mcq data_type")
        return MCQAdapter(image_base_dir)
    return FreeformAdapter()


def main():
    parser = argparse.ArgumentParser(description="Unified Mitigation Runner")
    subparsers = parser.add_subparsers(dest='command', required=True)

    p_infer = subparsers.add_parser('infer', help='Initial inference')
    p_infer.add_argument('--model', type=str, required=True)
    p_infer.add_argument('--input', type=str, required=True)
    p_infer.add_argument('--output_dir', type=str, required=True)
    p_infer.add_argument('--data_type', type=str, required=True, choices=['freeform', 'mcq'])
    p_infer.add_argument('--image_base_dir', type=str, default=None)
    p_infer.add_argument('--batch_size', type=int, default=16)
    p_infer.add_argument('--judge_workers', type=int, default=16)
    p_infer.add_argument('--max_samples', type=int, default=None)

    p_fb = subparsers.add_parser('feedback', help='Multi-round feedback')
    p_fb.add_argument('--mode', type=str, required=True, choices=ALL_MODES)
    p_fb.add_argument('--strategy', type=str, default='wrong_only', choices=ALL_STRATEGIES)
    p_fb.add_argument('--data_type', type=str, required=True, choices=['freeform', 'mcq'])
    p_fb.add_argument('--diagnosis_model', type=str, default=None)
    p_fb.add_argument('--target_model', type=str, required=True)
    p_fb.add_argument('--input', type=str, required=True)
    p_fb.add_argument('--output_dir', type=str, required=True)
    p_fb.add_argument('--base_total', type=int, required=True)
    p_fb.add_argument('--base_correct', type=int, required=True)
    p_fb.add_argument('--image_base_dir', type=str, default=None)
    p_fb.add_argument('--max_rounds', type=int, default=4)
    p_fb.add_argument('--batch_size', type=int, default=16)
    p_fb.add_argument('--judge_workers', type=int, default=16)
    p_fb.add_argument('--max_samples', type=int, default=None)

    args = parser.parse_args()
    if args.command == 'infer':
        cmd_infer(args)
    elif args.command == 'feedback':
        cmd_feedback(args)


if __name__ == "__main__":
    main()
