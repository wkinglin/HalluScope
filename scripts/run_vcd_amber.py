"""
VCD (Visual Contrastive Decoding) on AMBER benchmark with Qwen3-VL-8B.

Core idea: contrast logits from original image vs diffusion-noised image
    logits_final = (1 + alpha) * logits_orig - alpha * logits_noisy

Uses model.generate() with a custom LogitsProcessor to avoid KV cache issues.

Reference: Leng et al., "Mitigating Object Hallucinations in Large Vision-Language
Models through Visual Contrastive Decoding", CVPR 2024.
"""

import json
import argparse
import os
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

DISCRIMINATIVE_START_ID = 1005


# ── VCD diffusion noise ─────────────────────────────────────────────────────

def add_diffusion_noise(image_tensor, noise_step):
    num_steps = 1000
    betas = torch.linspace(-6, 6, num_steps)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas = 1 - betas
    alphas_prod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)

    noise = torch.randn_like(image_tensor)
    return alphas_bar_sqrt[noise_step] * image_tensor + one_minus_alphas_bar_sqrt[noise_step] * noise


def make_noisy_image(image, noise_step):
    img_t = T.ToTensor()(image)
    noisy_t = add_diffusion_noise(img_t, noise_step).clamp(0, 1)
    return T.ToPILImage()(noisy_t)


# ── yes/no extraction ────────────────────────────────────────────────────────

def extract_yes_no(response):
    text = response.strip()
    lower = text.lower()
    if lower.startswith("yes"):
        return "Yes"
    if lower.startswith("no"):
        return "No"
    if "yes" in lower and "no" not in lower:
        return "Yes"
    if "no" in lower and "yes" not in lower:
        return "No"
    return text


# ── VCD LogitsProcessor ─────────────────────────────────────────────────────

class VCDLogitsProcessor(LogitsProcessor):
    """At each generation step, run a parallel forward on the noisy-image
    inputs and apply contrastive decoding to the original logits."""

    def __init__(self, model, noisy_inputs, cd_alpha, cd_beta):
        self.model = model
        self.noisy_inputs = noisy_inputs
        self.cd_alpha = cd_alpha
        self.cd_beta = cd_beta
        self.noisy_past_kv = None
        self.step = 0
        self.noisy_extra = {
            k: v for k, v in noisy_inputs.items()
            if k not in ("input_ids", "attention_mask")
        }

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        if self.step == 0:
            out = self.model(
                input_ids=self.noisy_inputs["input_ids"],
                attention_mask=self.noisy_inputs["attention_mask"],
                use_cache=True,
                **self.noisy_extra,
            )
            self.noisy_past_kv = out.past_key_values
            noisy_logits = out.logits[:, -1, :]
        else:
            last_token = input_ids[:, -1:]
            out = self.model(
                input_ids=last_token,
                past_key_values=self.noisy_past_kv,
                use_cache=True,
            )
            self.noisy_past_kv = out.past_key_values
            noisy_logits = out.logits[:, -1, :]

        self.step += 1

        vcd_scores = (1 + self.cd_alpha) * scores - self.cd_alpha * noisy_logits

        if self.cd_beta > 0:
            cutoff = torch.log(torch.tensor(self.cd_beta, device=scores.device)) + scores.max(dim=-1, keepdim=True).values
            vcd_scores[scores < cutoff] = float('-inf')

        return vcd_scores


# ── inference ────────────────────────────────────────────────────────────────

def prepare_inputs(processor, image, query, device):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": query},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


@torch.no_grad()
def vcd_generate(model, processor, image, noisy_image, query, args):
    inputs_orig = prepare_inputs(processor, image, query, model.device)
    inputs_noisy = prepare_inputs(processor, noisy_image, query, model.device)

    vcd_processor = VCDLogitsProcessor(model, inputs_noisy, args.cd_alpha, args.cd_beta)

    output_ids = model.generate(
        **inputs_orig,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        logits_processor=LogitsProcessorList([vcd_processor]),
    )

    prompt_len = inputs_orig["input_ids"].shape[1]
    return processor.tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)


# ── main ─────────────────────────────────────────────────────────────────────

def main(args):
    from transformers import AutoProcessor
    try:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
        print("Using Qwen3VLForConditionalGeneration")
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        print("Falling back to Qwen2_5_VLForConditionalGeneration")

    print(f"Loading model from {args.model_path} ...")
    model = ModelCls.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    queries = json.load(open(args.query_file, "r", encoding="utf-8"))
    print(f"Loaded {len(queries)} queries")

    if args.resume and os.path.exists(args.output_file):
        existing = json.load(open(args.output_file, "r", encoding="utf-8"))
        done_ids = {item["id"] for item in existing}
        results = existing
        print(f"Resuming: {len(done_ids)} already done")
    else:
        results = []
        done_ids = set()

    for item in tqdm(queries, desc="VCD Inference"):
        if item["id"] in done_ids:
            continue

        is_disc = item["id"] >= DISCRIMINATIVE_START_ID
        query = item["query"] + (" Please answer Yes or No." if is_disc else "")

        img_path = os.path.join(args.image_dir, item["image"])
        image = Image.open(img_path).convert("RGB")
        noisy_image = make_noisy_image(image, args.noise_step)

        try:
            resp = vcd_generate(model, processor, image, noisy_image, query, args)
        except Exception as e:
            print(f"\nError on id={item['id']}: {e}")
            resp = ""

        if is_disc:
            resp = extract_yes_no(resp)

        results.append({"id": item["id"], "response": resp})

        if len(results) % args.save_every == 0:
            _save(results, args.output_file)

    _save(results, args.output_file)
    print(f"Done. Saved {len(results)} results to {args.output_file}")


def _save(results, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    results_sorted = sorted(results, key=lambda x: x["id"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results_sorted, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VCD on AMBER with Qwen3-VL")
    parser.add_argument("--model_path", type=str, default="/pfs/jinweilin/model/Qwen3-VL-8B-Instruct")
    parser.add_argument("--query_file", type=str, default="/pfs/jinweilin/workspace/HalluBenchmark/AMBER/data/query/query_all.json")
    parser.add_argument("--image_dir", type=str, default="/pfs/jinweilin/workspace/HalluBenchmark/AMBER/image")
    parser.add_argument("--output_file", type=str, default="/pfs/jinweilin/workspace/HalluBenchmark/AMBER/output/VCD_Qwen3-VL-8B/all.json")
    parser.add_argument("--noise_step", type=int, default=500)
    parser.add_argument("--cd_alpha", type=float, default=1.0)
    parser.add_argument("--cd_beta", type=float, default=0.1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda:2")
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()
    main(args)
