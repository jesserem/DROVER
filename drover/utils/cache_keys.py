"""Single source of truth for the embedding cache keys.

Covers the conditional (split-file) key and the model-only uncond key. All use SHA-256.


The cache directory that holds precomputed conditional embeddings is named
by this key. It must be *byte-identical* between the precompute scripts
(``precompute_embeddings_memmap.py`` / ``precompute_embeddings_sharded.py``)
and every training-time DataModule, or training silently fails to locate the
embeddings that were already computed. Previously each module carried its own
copy of the logic; this module exists so those copies cannot drift.

What changed and why
--------------------
The legacy key hashed ``os.path.basename(data_file)``. Two different splits
that happen to share a basename (e.g. ``train.txt`` under different dataset
directories) produced the *same* hash and silently reused/overwrote the wrong
embedding cache. The key now hashes the split file's *contents* together with
the language-encoder model name, so distinct datasets always get distinct
cache directories and a cache is only reused when the data really is the same.

``max_length`` and the pooling flag (``use_eos``) are folded in as well: they
change the embeddings the encoder produces, so an ``eos`` cache must never
collide with a ``mean_pool`` one for the same file/model.

Hashing always uses SHA-256.
"""

import hashlib

# Stream the split file in 1 MiB chunks: combined datasets can be large and
# we don't want to materialise the whole file just to hash it.
_FILE_CHUNK_BYTES = 1 << 20


def _update_with_file_contents(hasher: "hashlib._Hash", data_file: str) -> None:
    with open(data_file, "rb") as f:
        for chunk in iter(lambda: f.read(_FILE_CHUNK_BYTES), b""):
            hasher.update(chunk)


def get_cond_cache_key(
    data_file: str,
    encoder_name: str,
    max_length: int,
    use_eos: bool,
) -> str:
    """SHA-256 over (split file contents, encoder name, max_length, pooling).

    `data_file` must exist and be readable — the hash is over its bytes, not
    its name. Callers already guard split existence before reaching here.
    """
    eos_flag = "eos" if use_eos else "mean_pool"
    h = hashlib.sha256()
    _update_with_file_contents(h, data_file)
    # Delimited so the model name can't run into max_length ambiguously.
    h.update(f"|{encoder_name}|{max_length}|{eos_flag}".encode())
    return h.hexdigest()


def _model_cache_key(encoder_name: str, max_length: int, use_eos: bool) -> str:
    """SHA-256 over (encoder name, max_length, pooling) only.

    Used for the model-specific embeddings that don't depend on any split
    file: the unconditional (empty-string) ``.pt`` cache.
    There is no file-name collision risk here, but it shares the same SHA-256
    scheme and lives here so all cache keys have one home.
    """
    eos_flag = "eos" if use_eos else "mean_pool"
    return hashlib.sha256(
        f"{encoder_name}_{max_length}_{eos_flag}".encode()
    ).hexdigest()


def get_uncond_cache_key(encoder_name: str, max_length: int, use_eos: bool) -> str:
    """Key for the unconditional (empty-string) embedding ``.pt`` file."""
    return _model_cache_key(encoder_name, max_length, use_eos)
