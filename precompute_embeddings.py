"""
Precompute the text-encoder embeddings of every command in a dataset file.

Training and testing read these caches instead of running the text encoder. Each split
is stored in sharded np.memmap files under <embedding_folder>/embedding_cache/, keyed by
the SHA-256 of the file contents, the encoder, the token length and the pooling:

    <cache_dir>/<cond_key>_sharded/
        manifest.json
        _DONE
        shard_000000/
            pooled.bin      uint16  (S, pooled_D)       bf16 bits
            tokens.bin      uint16  (S, L, tokens_D)    bf16 bits
            mask.bin        uint8   (S, L)
            cond_idx.bin    int64   (S,)                global conditional row
            metadata.json
            _DONE
        ...

Finished splits and shards are skipped, so an interrupted run can be restarted. Several
GPUs are used under torchrun or srun (one process per GPU).

    python precompute_embeddings.py --embedding_folder EMB \
        --training_split data/pcond_tsp/tsp50/train.txt \
        --validation_split data/pcond_tsp/tsp50/val.txt --test_split data/pcond_tsp/tsp50/test.txt
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from drover.network.lang_encoder import LanguageEncoder
from drover.conditions.condition_type import ConditionType
from drover.utils.cache_keys import (
    get_cond_cache_key,
    get_uncond_cache_key,
)


POOLED_FILE = "pooled.bin"
TOKENS_FILE = "tokens.bin"
MASK_FILE = "mask.bin"
LENGTHS_FILE = "lengths.bin"
COND_IDX_FILE = "cond_idx.bin"
METADATA_FILE = "metadata.json"
MANIFEST_FILE = "manifest.json"
DONE_FILE = "_DONE"
SHARDED_SUFFIX = "_sharded"
STORAGE_SCHEME_VERSION = 2


def scan_token_lengths(encoder, texts: list[str], batch: int = 4096) -> np.ndarray:
    """Tokenizer-only pre-pass: true (unpadded, untruncated) tokens/row.

    Cheap and deterministic so every DDP rank derives an identical array
    and identical L_store from the same `texts`. Used both to size the
    storage (no truncation) and to write lengths.bin for length-bucketed
    batching at train time.
    """
    out = np.empty(len(texts), dtype=np.uint16)
    pos = 0
    for i in range(0, len(texts), batch):
        ids = encoder.tokenizer(
            texts[i:i + batch], padding=False, truncation=False,
        )["input_ids"]
        for seq in ids:
            out[pos] = min(len(seq), 65535)
            pos += 1
    return out


# ---------------------------------------------------------------------------
# Cache key helpers
# ---------------------------------------------------------------------------
# Both cache keys (cond file-contents+encoder, and the model-only uncond
# key) are imported from drover.utils.cache_keys so
# the precompute scripts and the training DataModules always agree on where
# embeddings live.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sharded memmap embedding precomputation")
    parser.add_argument("--training_split", type=str, default=None)
    parser.add_argument("--validation_split", type=str, default=None)
    parser.add_argument("--test_split", type=str, default=None)
    parser.add_argument("--storage_path", type=str, default="")
    parser.add_argument("--embedding_folder", type=str, default=None)
    parser.add_argument("--t5_model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--use_eos", action="store_true")
    parser.add_argument(
        "--rows_per_shard",
        type=int,
        default=2048,
        help="Conditional embedding rows per shard. Try 1024 or 2048 for flan-t5-xl at L=128.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete and rewrite an existing sharded split cache.",
    )
    return parser.parse_args()


def safe_barrier(is_distributed: bool) -> None:
    if is_distributed:
        dist.barrier()


_QWEN3_PREFIX = "Instruct: Represent this routing constraint\nQuery: "


def add_extra_str(line: str, model_name: str) -> str:
    if "qwen3-embedding" in model_name.lower():
        return _QWEN3_PREFIX + line
    return line


# ---------------------------------------------------------------------------
# Encoding / storage helpers
# ---------------------------------------------------------------------------
def _probe_encoder_dims(encoder: LanguageEncoder, device: torch.device, max_length: int) -> tuple[int, int, int]:
    with torch.no_grad():
        tok = encoder.tokenizer(
            [""],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length,
        ).to(device)
        pooled, hs, mask = encoder(tok)
    return int(pooled.shape[-1]), int(hs.shape[-1]), int(hs.shape[-2])


def _bf16_to_u16_np(t: torch.Tensor) -> np.ndarray:
    # numpy has no bfloat16 dtype. Store the exact bf16 bit pattern as uint16.
    return t.to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy()


def _allocate_file(path: Path, nbytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch()
    if path.stat().st_size != nbytes:
        os.truncate(path, nbytes)


def _allocate_shard(shard_dir: Path, rows: int, pooled_d: int, tokens_d: int, l: int) -> None:
    _allocate_file(shard_dir / POOLED_FILE, rows * pooled_d * 2)
    _allocate_file(shard_dir / TOKENS_FILE, rows * l * tokens_d * 2)
    _allocate_file(shard_dir / MASK_FILE, rows * l)
    _allocate_file(shard_dir / LENGTHS_FILE, rows * 2)
    _allocate_file(shard_dir / COND_IDX_FILE, rows * 8)


def _open_shard_memmaps(shard_dir: Path, rows: int, pooled_d: int, tokens_d: int, l: int, mode: str):
    pooled = np.memmap(shard_dir / POOLED_FILE, dtype=np.uint16, mode=mode, shape=(rows, pooled_d))
    tokens = np.memmap(shard_dir / TOKENS_FILE, dtype=np.uint16, mode=mode, shape=(rows, l, tokens_d))
    mask = np.memmap(shard_dir / MASK_FILE, dtype=np.uint8, mode=mode, shape=(rows, l))
    lengths = np.memmap(shard_dir / LENGTHS_FILE, dtype=np.uint16, mode=mode, shape=(rows,))
    cond_idx = np.memmap(shard_dir / COND_IDX_FILE, dtype=np.int64, mode=mode, shape=(rows,))
    return pooled, tokens, mask, lengths, cond_idx


def _write_batch(pooled_mm, tokens_mm, mask_mm, local_start: int, p: torch.Tensor, t: torch.Tensor, m: torch.Tensor) -> None:
    local_end = local_start + p.shape[0]
    pooled_mm[local_start:local_end] = _bf16_to_u16_np(p)
    tokens_mm[local_start:local_end] = _bf16_to_u16_np(t)
    mask_mm[local_start:local_end] = m.contiguous().cpu().numpy().astype(np.uint8, copy=False)


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------
def _parse_cond_texts(file_path: str, model_name: str) -> list[str]:
    """Extract conditional command texts in conditional-cache row order."""
    with open(file_path, "r") as f:
        lines = f.read().splitlines()

    texts: list[str] = []
    for line in lines:
        if "CondType" not in line:
            continue
        after = line.split("CondType")[1].strip()
        try:
            ct = int(after.split()[0])
        except (IndexError, ValueError):
            continue
        if ct == ConditionType.STANDARD.value:
            continue

        if " command " in line and " CondType " in line:
            text_cmd = line.split(" command ")[1].split(" CondType ")[0].strip()
        elif " command " in line:
            text_cmd = line.split(" command ")[1].strip()
        else:
            continue
        texts.append(add_extra_str(text_cmd, model_name))
    return texts


def _write_manifest(
    cache_path: Path,
    *,
    file_path: str,
    n: int,
    rows_per_shard: int,
    pooled_d: int,
    tokens_d: int,
    l: int,
    args: argparse.Namespace,
) -> None:
    num_shards = (n + rows_per_shard - 1) // rows_per_shard
    shards = []
    for sid in range(num_shards):
        start = sid * rows_per_shard
        end = min(start + rows_per_shard, n)
        shards.append(
            {
                "shard_id": sid,
                "name": f"shard_{sid:06d}",
                "global_start": start,
                "global_end": end,
                "num_rows": end - start,
            }
        )

    manifest = {
        "format": "tsp_sharded_memmap_v2",
        "storage_scheme_version": STORAGE_SCHEME_VERSION,
        "source_file": file_path,
        "num_samples": n,
        "num_shards": num_shards,
        "rows_per_shard": rows_per_shard,
        "pooled_hidden_size": pooled_d,
        "tokens_hidden_size": tokens_d,
        # Compatibility alias for models where pooled/tokens dims are equal.
        "hidden_size": tokens_d,
        # L now covers the true max token length (no truncation).
        "max_length": l,
        "encoder": args.t5_model,
        "use_eos": bool(args.use_eos),
        "logical_pooled_dtype": "bfloat16",
        "logical_tokens_dtype": "bfloat16",
        "logical_mask_dtype": "bool",
        "logical_lengths_dtype": "int32",
        "storage_pooled_dtype": "uint16",
        "storage_tokens_dtype": "uint16",
        "storage_mask_dtype": "uint8",
        "storage_lengths_dtype": "uint16",
        "storage_cond_idx_dtype": "int64",
        "files": {
            "pooled": POOLED_FILE,
            "tokens": TOKENS_FILE,
            "mask": MASK_FILE,
            "lengths": LENGTHS_FILE,
            "cond_idx": COND_IDX_FILE,
        },
        "shards": shards,
    }
    with open(cache_path / MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2)


def _write_shard_metadata(
    shard_dir: Path,
    *,
    shard_id: int,
    global_start: int,
    global_end: int,
    rows: int,
    pooled_d: int,
    tokens_d: int,
    l: int,
) -> None:
    meta = {
        "format": "tsp_sharded_memmap_shard_v2",
        "storage_scheme_version": STORAGE_SCHEME_VERSION,
        "shard_id": shard_id,
        "global_start": global_start,
        "global_end": global_end,
        "num_rows": rows,
        "pooled_hidden_size": pooled_d,
        "tokens_hidden_size": tokens_d,
        "hidden_size": tokens_d,
        "max_length": l,
        "pooled_shape": [rows, pooled_d],
        "tokens_shape": [rows, l, tokens_d],
        "mask_shape": [rows, l],
        "lengths_shape": [rows],
        "files": {
            "pooled": POOLED_FILE,
            "tokens": TOKENS_FILE,
            "mask": MASK_FILE,
            "lengths": LENGTHS_FILE,
            "cond_idx": COND_IDX_FILE,
        },
    }
    with open(shard_dir / METADATA_FILE, "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------------
# Per-split processing
# ---------------------------------------------------------------------------
def _write_legacy_compat_marker(cache_dir: Path, cond_key: str, sharded_path: Path) -> None:
    """Create the legacy <cache_dir>/<cond_key> directory expected by TSPDataStore.

    The sharded training DataModule still uses TSPDataStore to parse raw TSP
    rows and build cond_cache_idx, but the actual embedding payload lives in
    <cache_dir>/<cond_key>_sharded. This marker directory is intentionally tiny.
    """
    legacy_path = cache_dir / cond_key
    legacy_path.mkdir(parents=True, exist_ok=True)
    (legacy_path / "_SHARDED_COMPAT").write_text(f"payload={sharded_path}\n")


def process_split(
    file_path: str | None,
    args: argparse.Namespace,
    encoder: LanguageEncoder,
    device: torch.device,
    rank: int,
    world_size: int,
    is_distributed: bool,
    cache_dir: Path,
    pooled_d: int,
    tokens_d: int,
    l: int,
) -> None:
    if file_path is None or not os.path.exists(file_path):
        if rank == 0 and file_path is not None:
            print(f"Skipping {file_path} (does not exist).")
        return

    cond_key = get_cond_cache_key(file_path, args.t5_model, args.max_length, args.use_eos)
    cache_path = cache_dir / f"{cond_key}{SHARDED_SUFFIX}"

    if rank == 0:
        print(f"\n{'=' * 50}\nProcessing split: {file_path}\n{'=' * 50}")
        print(f"Sharded cache: {cache_path}")
        if args.force and cache_path.exists():
            import shutil

            shutil.rmtree(cache_path)
        cache_path.mkdir(parents=True, exist_ok=True)
        _write_legacy_compat_marker(cache_dir, cond_key, cache_path)
    safe_barrier(is_distributed)

    done_path = cache_path / DONE_FILE
    if done_path.exists() and not args.force:
        if rank == 0:
            print(f"Already done: {file_path}")
        return

    if rank == 0:
        print("Parsing conditional texts...")
    cond_texts = _parse_cond_texts(file_path, args.t5_model)
    n = len(cond_texts)
    rows_per_shard = int(args.rows_per_shard)
    if rows_per_shard <= 0:
        raise ValueError("--rows_per_shard must be positive")
    num_shards = (n + rows_per_shard - 1) // rows_per_shard

    # Tokenizer-only pre-pass -> true per-row lengths + storage L (no
    # truncation). Deterministic, so identical on every rank.
    if rank == 0:
        print("Scanning token lengths (no truncation)...")
    lengths_arr = scan_token_lengths(encoder, cond_texts) if n else np.empty(0, np.uint16)
    L = max(int(lengths_arr.max()), 1) if n else 1

    if rank == 0:
        gb = (n * (pooled_d + L * tokens_d) * 2 + n * L + n * 2 + n * 8) / (1024**3)
        mean_tok = float(lengths_arr.mean()) if n else 0.0
        print(
            f"{n} conditional examples, {num_shards} shards, rows_per_shard={rows_per_shard}, "
            f"pooled_D={pooled_d}, tokens_D={tokens_d}, L_store={L} "
            f"(was max_length={l}; mean tok={mean_tok:.1f}) --> {gb:.2f} GB on disk"
        )
        _write_manifest(
            cache_path,
            file_path=file_path,
            n=n,
            rows_per_shard=rows_per_shard,
            pooled_d=pooled_d,
            tokens_d=tokens_d,
            l=L,
            args=args,
        )
        if n == 0:
            done_path.write_text("empty\n")
    safe_barrier(is_distributed)
    if n == 0:
        return

    # Assign complete shards to ranks. This avoids two ranks writing most of the
    # same shard and produces naturally sequential writes.
    my_shards = [s for s in range(num_shards) if s % world_size == rank]
    my_total_rows = sum(
        min((s + 1) * rows_per_shard, n) - s * rows_per_shard for s in my_shards
    )

    # Rank 0 owns the only visible bar; other ranks advance a disabled bar so
    # the terminal isn't garbled by world_size interleaved writers. Round-robin
    # shard assignment keeps per-rank row counts near-equal, so rank 0's bar is
    # a faithful proxy for overall progress. Already-done shards count as
    # progress so the bar is honest across a resume.
    pbar = tqdm(
        total=my_total_rows,
        disable=(rank != 0),
        desc=f"Embedding {os.path.basename(file_path)} (rank 0 shards)",
        unit="row",
        smoothing=0.05,
    )

    for shard_id in my_shards:
        global_start = shard_id * rows_per_shard
        global_end = min(global_start + rows_per_shard, n)
        rows = global_end - global_start
        shard_dir = cache_path / f"shard_{shard_id:06d}"
        shard_done = shard_dir / DONE_FILE

        if shard_done.exists() and not args.force:
            pbar.update(rows)
            continue

        shard_dir.mkdir(parents=True, exist_ok=True)
        _allocate_shard(shard_dir, rows, pooled_d, tokens_d, L)
        _write_shard_metadata(
            shard_dir,
            shard_id=shard_id,
            global_start=global_start,
            global_end=global_end,
            rows=rows,
            pooled_d=pooled_d,
            tokens_d=tokens_d,
            l=L,
        )

        pooled_mm, tokens_mm, mask_mm, lengths_mm, cond_idx_mm = _open_shard_memmaps(
            shard_dir, rows, pooled_d, tokens_d, L, mode="r+"
        )
        cond_idx_mm[:] = np.arange(global_start, global_end, dtype=np.int64)
        lengths_mm[:] = lengths_arr[global_start:global_end]

        with torch.no_grad():
            local = 0
            first_batch = True
            while local < rows:
                local_end = min(local + args.batch_size, rows)
                batch_texts = cond_texts[global_start + local : global_start + local_end]
                tok = encoder.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=False,
                    max_length=L,
                ).to(device)
                pooled, hs, mask = encoder(tok)

                if first_batch:
                    got = (int(pooled.shape[-1]), int(hs.shape[-1]), int(hs.shape[-2]))
                    want = (pooled_d, tokens_d, L)
                    if got != want:
                        raise RuntimeError(
                            f"Encoder output shape mismatch in shard {shard_id}: got {got}, expected {want}."
                        )
                    first_batch = False

                _write_batch(pooled_mm, tokens_mm, mask_mm, local, pooled, hs, mask)
                pbar.update(local_end - local)
                local = local_end

        pooled_mm.flush()
        tokens_mm.flush()
        mask_mm.flush()
        lengths_mm.flush()
        cond_idx_mm.flush()
        del pooled_mm, tokens_mm, mask_mm, lengths_mm, cond_idx_mm
        shard_done.write_text("done\n")

    pbar.close()
    safe_barrier(is_distributed)

    if rank == 0:
        # Verify every shard has completed before marking the split complete.
        missing = []
        for shard_id in range(num_shards):
            if not (cache_path / f"shard_{shard_id:06d}" / DONE_FILE).exists():
                missing.append(shard_id)
        if missing:
            raise RuntimeError(f"Cannot finalise {file_path}; missing shard _DONE markers: {missing[:20]}")
        done_path.write_text("done\n")
        print(f"Finished sharded split: {file_path}")
    safe_barrier(is_distributed)


def _single_process_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _init_distributed():
    if "SLURM_PROCID" in os.environ:
        world_size = int(os.environ.get("SLURM_NTASKS", "1"))
        rank = int(os.environ["SLURM_PROCID"])
        local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
        # Single-task allocation: there is no peer to rendezvous with, so
        # initializing a process group only races for MASTER_PORT
        # (EADDRINUSE) with the training srun that reuses the same port.
        # Skip distributed entirely.
        if world_size <= 1:
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            return False, 0, 1, _single_process_device()
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(local_rank)
        # srun (unlike torchrun) sets no rendezvous address: use the first node of
        # the allocation, as Lightning does for training, on a port outside
        # Lightning's 15000-24999 range so a following training srun cannot clash.
        if "MASTER_ADDR" not in os.environ:
            from pytorch_lightning.plugins.environments import SLURMEnvironment
            nodelist = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST", "127.0.0.1")
            os.environ["MASTER_ADDR"] = SLURMEnvironment.resolve_root_node_address(nodelist)
        if "MASTER_PORT" not in os.environ:
            job_id = os.environ.get("SLURM_JOB_ID", "0")
            os.environ["MASTER_PORT"] = str(25000 + int(job_id[-4:]))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", device_id=device)
        return True, rank, world_size, device

    if "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ.get("RANK", local_rank))
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size <= 1:
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            return False, 0, 1, _single_process_device()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl")
        return True, rank, world_size, device

    return False, 0, 1, _single_process_device()


def main() -> None:
    args = parse_args()
    is_distributed, rank, world_size, device = _init_distributed()

    if rank == 0:
        mode = f"Distributed ({world_size} ranks)" if is_distributed else "Single process"
        print(f"Starting sharded memmap precomputation: {mode}")

    cache_root = Path(args.embedding_folder if args.embedding_folder is not None else args.storage_path)
    cache_dir = cache_root / "embedding_cache"
    if rank == 0:
        cache_dir.mkdir(parents=True, exist_ok=True)
    safe_barrier(is_distributed)

    # Rank 0 first avoids concurrent Hugging Face cache writes on fresh nodes.
    if rank == 0:
        print(f"Loading {args.t5_model}...")
        encoder = LanguageEncoder(name=args.t5_model, use_lora=False, use_eos=args.use_eos).to(device)
        encoder.eval()
    safe_barrier(is_distributed)
    if rank != 0:
        encoder = LanguageEncoder(name=args.t5_model, use_lora=False, use_eos=args.use_eos).to(device)
        encoder.eval()
    safe_barrier(is_distributed)

    storage_dtype = torch.bfloat16
    pooled_d, tokens_d, l_actual = _probe_encoder_dims(encoder, device, args.max_length)
    l = l_actual
    if rank == 0:
        print(f"Encoder dims: pooled_D={pooled_d}, tokens_D={tokens_d}, L={l}")

    # Empty-prompt embedding, used for unconditional rows.
    uncond_key = get_uncond_cache_key(args.t5_model, args.max_length, args.use_eos)
    uncond_cache_file = cache_dir / f"uncond_{uncond_key}.pt"

    if rank == 0 and not uncond_cache_file.exists():
        print("Computing unconditional embedding...")
        with torch.no_grad():
            tok = encoder.tokenizer(
                [""], return_tensors="pt", padding="max_length", truncation=True, max_length=args.max_length
            ).to(device)
            pooled, hs, mask = encoder(tok)
            torch.save(
                (
                    pooled.squeeze(0).cpu().to(storage_dtype),
                    hs.squeeze(0).cpu().to(storage_dtype),
                    mask.squeeze(0).cpu().bool(),
                ),
                uncond_cache_file,
            )
    safe_barrier(is_distributed)

    splits = [
        (args.training_split,   True),
        (args.validation_split, False),
        (args.test_split,       False),
    ]
    for split, is_training in splits:
        process_split(
            split, args, encoder, device, rank, world_size,
            is_distributed, cache_dir, pooled_d, tokens_d, l,
        )

    if rank == 0:
        print("\nAll sharded memmap caches finalised.")
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
