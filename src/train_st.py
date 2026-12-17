"""
Contrastive Retrieval Fine-Tuning with Sentence-Transformers, ModernBERT, GradCache, and LoRA/QLoRA.

Supports four training modes via `--mode`:
  - `auto`  (default): Uses LoRA if `peft` is installed, otherwise falls back to full fine-tuning.
  - `lora`           : Parameter-efficient LoRA via `peft` (merged back to standard weights on save).
  - `qlora`          : 4-bit NF4 quantization (`bitsandbytes`) + LoRA for larger encoders on 8 GB GPUs.
  - `full`           : Full-parameter fine-tuning.

Uses `CachedMultipleNegativesRankingLoss` (GradCache) with `BatchSamplers.NO_DUPLICATES` so
8 GB GPUs can train with large effective batch sizes (e.g., 64 = 63 in-batch negatives) using
small micro-batches (`--mini-batch-size 8`).

Citation for ModernBERT:
  Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S.,
  Gallagher, A., Biswas, R., Ladhak, F., Aarsen, T., Cooper, N., Adams, G.,
  Howard, J., & Poli, I. (2024). Smarter, Better, Faster, Longer: A Modern
  Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning
  and Inference. arXiv preprint arXiv:2412.13663. https://arxiv.org/abs/2412.13663
"""

import argparse
import csv
import gc
import os
import tempfile

# Prevent CUDA memory fragmentation on 8GB GPUs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerModelCardData,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
try:
    from sentence_transformers.sentence_transformer.losses import (
        CachedMultipleNegativesRankingLoss,
        MultipleNegativesRankingLoss,
    )
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers
except ImportError:
    from sentence_transformers.losses import (
        CachedMultipleNegativesRankingLoss,
        MultipleNegativesRankingLoss,
    )
    from sentence_transformers.training_args import BatchSamplers

from optiDataset import (
    build_active_pdf_category_map,
    clean_pdf_text,
    format_context_text,
)

# 1. Configuration & Paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
pdf_dir = os.path.join(project_root, "pdfFiles")
csv_path = os.path.join(project_root, "synthetic_queries.csv")
feedback_csv_path = os.path.join(project_root, "feedback_log.csv")

PRETRAINED_RETRIEVAL_MODEL = "Alibaba-NLP/gte-modernbert-base"
output_model_path = os.path.join(project_root, "bert-sentence-transformer")

MODERNBERT_BIBTEX = """
@misc{warner2024smarterbetterfasterlonger,
      title={Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference},
      author={Benjamin Warner and Antoine Chaffin and Benjamin Clavié and Orion Weller and Oskar Hallström and Said Taghadouini and Alexis Gallagher and Raja Biswas and Faisal Ladhak and Tom Aarsen and Nathan Cooper and Griffin Adams and Jeremy Howard and Iacopo Poli},
      year={2024},
      eprint={2412.13663},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2412.13663},
}
""".strip()


def _pkg_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def resolve_training_mode(requested_mode: str, cuda_available: bool | None = None) -> str:
    """Resolve training mode (`auto`, `lora`, `qlora`, `full`) based on installed packages and hardware."""
    mode = (requested_mode or "auto").strip().lower()
    has_peft = _pkg_available("peft")
    has_bnb = _pkg_available("bitsandbytes")
    has_cuda = torch.cuda.is_available() if cuda_available is None else cuda_available

    if mode == "full":
        return "full"
    if mode == "lora":
        if not has_peft:
            raise RuntimeError(
                "LoRA mode requested, but `peft` is not installed. Install with: pip install peft"
            )
        return "lora"
    if mode == "qlora":
        if not has_peft or not has_bnb:
            raise RuntimeError(
                "QLoRA mode requested, but `peft` and `bitsandbytes` are required. "
                "Install with: pip install peft bitsandbytes"
            )
        if not has_cuda:
            raise RuntimeError("QLoRA 4-bit quantization requires a CUDA GPU. Use `--mode lora` or `--mode full`.")
        return "qlora"
    # auto: prefer LoRA if peft is available (portable across GPUs/CPU), else full
    return "lora" if has_peft else "full"


def select_precision(cuda_available: bool | None = None, major_cc: int | None = None) -> tuple[bool, bool]:
    """
    Choose `(use_fp16, use_bf16)` safely for the active GPU:
    - Ampere+ (SM >= 8.0): native bf16
    - Turing/Volta/Pascal (SM < 8.0, e.g. RTX 2070): fp16
    - CPU / no CUDA: FP32 (False, False)
    """
    has_cuda = torch.cuda.is_available() if cuda_available is None else cuda_available
    if not has_cuda:
        return False, False
    if major_cc is None:
        major_cc = torch.cuda.get_device_capability(0)[0]
    if major_cc >= 8 and torch.cuda.is_bf16_supported():
        return False, True
    return True, False


def build_lora_config(lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """Build an architecture-agnostic PEFT LoRA config targeting all linear layers (works for ModernBERT & others)."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules="all-linear",
    )


def build_qlora_bnb_config(use_bf16: bool = False):
    """Build a 4-bit NF4 double-quantization BitsAndBytesConfig for QLoRA."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )


def load_base_sentence_transformer(
    model_name: str = PRETRAINED_RETRIEVAL_MODEL,
    mode: str = "full",
    use_bf16: bool = False,
) -> SentenceTransformer:
    model_card_data = SentenceTransformerModelCardData(
        language="en",
        license="apache-2.0",
        model_name="ModernBERT HVAC/BMS Technical Search Encoder",
    )
    print(f"Loading retrieval-pretrained model: {model_name} [mode={mode}]...")

    if mode == "qlora":
        bnb_config = build_qlora_bnb_config(use_bf16=use_bf16)
        return SentenceTransformer(
            model_name,
            model_card_data=model_card_data,
            model_kwargs={"quantization_config": bnb_config, "device_map": "auto"},
        )

    model = SentenceTransformer(
        model_name,
        model_card_data=model_card_data,
    )
    # Ensure master weights are FP32 so PyTorch AMP GradScaler (fp16=True) does not fail
    # when a Hugging Face checkpoint (like gte-modernbert-base) defaults to float16 weights.
    return model.float()


def load_training_pairs(
    synthetic_csv: str = csv_path,
    feedback_csv: str = feedback_csv_path,
    manuals_dir: str = pdf_dir,
) -> tuple[Dataset, int, int, int]:
    """
    Load `(anchor, positive)` training pairs from synthetic_queries.csv and
    2x-weighted 👍 technician pairs from feedback_log.csv.
    Returns `(dataset, synthetic_count, up_count, down_count)`.
    """
    live_cat_map = build_active_pdf_category_map(manuals_dir) if os.path.exists(manuals_dir) else {}

    anchors: list[str] = []
    positives: list[str] = []

    with open(synthetic_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            query = (row.get("query") or "").strip()
            paragraph = clean_pdf_text((row.get("paragraph") or "").strip())
            file_name = (row.get("file_name") or "").strip()
            category = live_cat_map.get(file_name, (row.get("category") or "").strip())
            if query and paragraph:
                passage = format_context_text(paragraph, file_name=file_name, category=category)
                anchors.append(query)
                positives.append(passage)

    synthetic_count = len(anchors)
    up_count = 0
    down_count = 0

    if os.path.exists(feedback_csv):
        with open(feedback_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rating = (row.get("rating") or "").strip().lower()
                file_name = (row.get("file_name") or "").strip()
                if rating == "up" and file_name != "Standard Engineering Formula":
                    query = (row.get("search_query") or row.get("user_query") or "").strip()
                    paragraph = clean_pdf_text((row.get("paragraph") or "").strip())
                    category = live_cat_map.get(file_name, "")
                    if query and paragraph:
                        passage = format_context_text(paragraph, file_name=file_name, category=category)
                        # Weight real field-validated queries 2x relative to synthetic pairs.
                        # BatchSamplers.NO_DUPLICATES guarantees identical pairs never share a batch.
                        anchors.extend([query, query])
                        positives.extend([passage, passage])
                        up_count += 1
                elif rating == "down":
                    down_count += 1

    dataset = Dataset.from_dict({"anchor": anchors, "positive": positives})
    return dataset, synthetic_count, up_count, down_count


def append_modernbert_citation(readme_path: str):
    """Ensure the generated SentenceTransformer README includes the ModernBERT developer citation."""
    if not os.path.exists(readme_path):
        return
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()
    if "warner2024smarterbetterfasterlonger" not in content:
        citation_block = f"\n#### ModernBERT\n```bibtex\n{MODERNBERT_BIBTEX}\n```\n"
        if "## Citation" in content:
            content = content + citation_block
        else:
            content = content + f"\n## Citation\n\n### BibTeX\n{citation_block}"
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(content)


def _get_backbone(model: SentenceTransformer):
    """Return the underlying Hugging Face transformer module (compatible with ST v3–v6+)."""
    first = model[0]
    if "model" in getattr(first, "_modules", {}):
        return first._modules["model"]
    return first.auto_model


def _set_backbone(model: SentenceTransformer, backbone):
    """Replace the underlying Hugging Face transformer module (compatible with ST v3–v6+)."""
    first = model[0]
    if "model" in getattr(first, "_modules", {}):
        first._modules["model"] = backbone
    else:
        first.auto_model = backbone


def save_merged_model(
    model: SentenceTransformer,
    mode: str,
    base_model_name: str,
    save_path: str,
):
    """
    Save a standard, inference-ready SentenceTransformer directory at `save_path`:
    - For `lora`: merges the LoRA adapter into the FP32 backbone via `merge_and_unload()`.
    - For `qlora`: exports the LoRA adapter, reloads the unquantized base model on CPU,
      and merges cleanly so inference requires no `bitsandbytes` or 4-bit overhead.
    - For `full`: saves directly.
    """
    if mode == "lora":
        print("Merging LoRA adapter weights into base encoder...")
        _set_backbone(model, _get_backbone(model).merge_and_unload())
        model.save(save_path)
    elif mode == "qlora":
        from peft import PeftModel

        print("Exporting QLoRA adapter and merging cleanly into unquantized base encoder...")
        with tempfile.TemporaryDirectory() as adapter_dir:
            _get_backbone(model).save_pretrained(adapter_dir)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            base_model = SentenceTransformer(base_model_name, device="cpu").float()
            merged_backbone = PeftModel.from_pretrained(_get_backbone(base_model), adapter_dir)
            _set_backbone(base_model, merged_backbone.merge_and_unload())
            base_model.save(save_path)
    else:
        model.save(save_path)


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Nukumi's SentenceTransformer retriever with GradCache and LoRA/QLoRA."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "lora", "qlora", "full"],
        default="auto",
        help="Training mode: 'auto' uses LoRA if peft is installed else full (default: auto).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=PRETRAINED_RETRIEVAL_MODEL,
        help=f"Base Hugging Face retrieval model (default: {PRETRAINED_RETRIEVAL_MODEL}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Effective contrastive batch size for GradCache (default: 64 = 63 in-batch negatives).",
    )
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=8,
        help="Micro-batch size for CachedMultipleNegativesRankingLoss VRAM cap (default: 8).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: 2e-4 for lora/qlora, 2e-5 for full).",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank r (default: 16).",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=32,
        help="LoRA scaling alpha (default: 32).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=512,
        help="Maximum sequence length in tokens (default: 512).",
    )
    parser.add_argument(
        "--no-grad-cache",
        action="store_true",
        help="Disable GradCache and use standard MultipleNegativesRankingLoss instead.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional cap on optimizer steps (useful for quick smoke tests; default: -1 = full epochs).",
    )
    args = parser.parse_args()

    if not os.path.exists(csv_path):
        print(f"Error: Training data not found at {csv_path}")
        return

    mode = resolve_training_mode(args.mode)
    use_fp16, use_bf16 = select_precision()
    learning_rate = args.lr if args.lr is not None else (2e-4 if mode in ("lora", "qlora") else 2e-5)

    print("Loading training pairs from CSV...")
    train_dataset, synthetic_count, up_count, down_count = load_training_pairs()
    print(f"Loaded {synthetic_count} synthetic training pairs from {csv_path}.")
    if os.path.exists(feedback_csv_path):
        print(
            f"Loaded {up_count} real technician 👍 pairs (weighted 2x) from {feedback_csv_path} "
            f"({down_count} 👎 entries logged for review)."
        )
    print(f"Total training examples: {len(train_dataset)}")

    model = load_base_sentence_transformer(model_name=args.model, mode=mode, use_bf16=use_bf16)
    model.max_seq_length = args.max_seq_length

    if mode == "qlora":
        from peft import prepare_model_for_kbit_training

        _set_backbone(
            model,
            prepare_model_for_kbit_training(
                _get_backbone(model),
                use_gradient_checkpointing=True,
            ),
        )

    if mode in ("lora", "qlora"):
        from peft import get_peft_model

        lora_config = build_lora_config(lora_r=args.lora_r, lora_alpha=args.lora_alpha)
        _set_backbone(model, get_peft_model(_get_backbone(model), lora_config))
        _get_backbone(model).print_trainable_parameters()

    if args.no_grad_cache:
        train_loss = MultipleNegativesRankingLoss(model=model)
    else:
        train_loss = CachedMultipleNegativesRankingLoss(
            model=model,
            mini_batch_size=min(args.mini_batch_size, args.batch_size),
        )

    print(
        f"Starting Contrastive Learning [mode={mode}, batch_size={args.batch_size}, "
        f"mini_batch={args.mini_batch_size}, lr={learning_rate}, fp16={use_fp16}, bf16={use_bf16}]..."
    )

    with tempfile.TemporaryDirectory() as trainer_out_dir:
        training_args = SentenceTransformerTrainingArguments(
            output_dir=trainer_out_dir,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            learning_rate=learning_rate,
            warmup_ratio=0.1,
            fp16=use_fp16,
            bf16=use_bf16,
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            gradient_checkpointing=(mode in ("qlora", "full")),
            save_strategy="no",
            logging_steps=50,
            report_to="none",
        )

        trainer = SentenceTransformerTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            loss=train_loss,
        )
        trainer.train()

    # Save the final search-ready merged model and invalidate any stale embedding cache
    save_merged_model(model, mode=mode, base_model_name=args.model, save_path=output_model_path)
    append_modernbert_citation(os.path.join(output_model_path, "README.md"))

    cache_file = os.path.join(output_model_path, "corpus_embeddings.pt")
    if os.path.exists(cache_file):
        os.remove(cache_file)

    print(f"Training complete! Search-ready model saved to {output_model_path}")


if __name__ == "__main__":
    main()
