#!/usr/bin/env python3
"""Export HuggingFace Qwen2/Molmo3 tokenizer.json to zero-libc mmap-able .m3t binary format.
Uses Python stdlib ONLY (zero external dependencies).
"""
import json
import struct
import sys
from pathlib import Path

M3T_MAGIC = 0x3154334D
M3T_VERSION = 1


def build_gpt2_byte_decoder():
    """Exact inverse of GPT-2 / Qwen2 ByteLevel unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def fnv_mix64(x: int) -> int:
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    return x


def export_m3t(tok_json_path: str, out_path: str):
    with open(tok_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    byte_dec = build_gpt2_byte_decoder()
    model = data["model"]
    vocab = model["vocab"]
    added = data.get("added_tokens", [])
    merges = model["merges"]

    max_id = max(vocab.values())
    for a in added:
        if a["id"] > max_id:
            max_id = a["id"]
    vocab_size = max_id + 1

    # Decode every vocab token to raw bytes so Kyogre never touches GPT-2 Unicode remapping!
    tok_bytes = [b""] * vocab_size
    tok_flags = [0] * vocab_size
    for s, tid in vocab.items():
        tok_bytes[tid] = bytes(byte_dec[ch] for ch in s)

    specials = []
    for a in added:
        tid = a["id"]
        raw = a["content"].encode("utf-8")
        tok_bytes[tid] = raw
        tok_flags[tid] = 1
        specials.append((raw, tid))

    # Build byte -> base token ID lookup (256 entries)
    byte_to_id = [0] * 256
    for b in range(256):
        key_bytes = bytes([b])
        # Find exact single-byte base token in vocab
        found = None
        for s, tid in vocab.items():
            if len(tok_bytes[tid]) == 1 and tok_bytes[tid][0] == b:
                found = tid
                break
        if found is None:
            raise RuntimeError(f"Missing single-byte token for 0x{b:02x}")
        byte_to_id[b] = found

    # Build flat vocab blob + entries
    blob = bytearray()
    vocab_entries = []
    for tid in range(vocab_size):
        raw = tok_bytes[tid]
        off = len(blob)
        blob.extend(raw)
        vocab_entries.append((off, len(raw), tok_flags[tid]))

    # Sort special tokens descending by byte length for longest-first greedy matching
    specials.sort(key=lambda x: (-len(x[0]), x[1]))
    special_entries = []
    for raw, tid in specials:
        off, ln, _ = vocab_entries[tid]
        special_entries.append((off, ln, tid))

    # Build open-addressed power-of-2 BPE merge hash table (load factor <= 0.5)
    n_merges = len(merges)
    table_cap = 1
    while table_cap < n_merges * 2:
        table_cap <<= 1
    merge_mask = table_cap - 1
    slots = [(0, 0xFFFFFFFF, 0)] * table_cap

    for rank, m in enumerate(merges):
        if isinstance(m, list):
            left_s, right_s = m[0], m[1]
        else:
            left_s, right_s = m.split(" ", 1)
        lid = vocab[left_s]
        rid = vocab[right_s]
        mid = vocab[left_s + right_s]
        pair_key = (lid << 32) | rid
        idx = fnv_mix64(pair_key) & merge_mask
        while slots[idx][1] != 0xFFFFFFFF:
            idx = (idx + 1) & merge_mask
        slots[idx] = (pair_key, rank, mid)

    # Assemble binary sections (4-byte / 16-byte aligned)
    header_size = 64
    byte_ids_off = header_size
    byte_ids_bin = struct.pack("<256I", *byte_to_id)

    vocab_entries_off = byte_ids_off + len(byte_ids_bin)
    vocab_entries_bin = b"".join(struct.pack("<IHH", o, l, fl) for o, l, fl in vocab_entries)

    special_entries_off = vocab_entries_off + len(vocab_entries_bin)
    special_entries_bin = b"".join(struct.pack("<IHHI", o, l, 0, tid) for o, l, tid in special_entries)

    vocab_blob_off = special_entries_off + len(special_entries_bin)
    pad_len = (16 - ((vocab_blob_off + len(blob)) % 16)) % 16
    vocab_blob_bin = bytes(blob) + b"\x00" * pad_len

    merge_table_off = vocab_blob_off + len(vocab_blob_bin)
    merge_table_bin = b"".join(struct.pack("<QII", k, r, mid) for k, r, mid in slots)

    total_bytes = merge_table_off + len(merge_table_bin)
    hdr = struct.pack(
        "<10IQ16x",
        M3T_MAGIC,
        M3T_VERSION,
        vocab_size,
        len(special_entries),
        merge_mask,
        byte_ids_off,
        vocab_entries_off,
        vocab_blob_off,
        special_entries_off,
        merge_table_off,
        total_bytes,
    )
    assert len(hdr) == 64

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(byte_ids_bin)
        f.write(vocab_entries_bin)
        f.write(special_entries_bin)
        f.write(vocab_blob_bin)
        f.write(merge_table_bin)

    print(
        f"Exported {out_path}: vocab={vocab_size}, specials={len(special_entries)}, "
        f"merges={n_merges} (cap={table_cap}), size={total_bytes / (1024*1024):.2f} MiB"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <tokenizer.json> <out.m3t>", file=sys.stderr)
        sys.exit(1)
    export_m3t(sys.argv[1], sys.argv[2])
