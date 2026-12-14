"""Pinned HF snapshot and structural text-only SFT audit, no GPU required."""

import argparse
import hashlib
import json
import os
import shutil
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_CONTEXT = 8320
LITERAL_KEY = "_glm_literal_assistant_v1"

LOCK = json.loads(Path(__file__).with_name("snapshot.json").read_text())
REPO, REV, FILES = LOCK["repo"], LOCK["sha"], LOCK["files"]
META = [n for n in FILES if not n.endswith(".safetensors")]
BASE = Path(os.environ.get("MODEL_DIR", "/workspace/glm-base"))
WORK = Path(os.environ.get("WORK", "/workspace/glm-work"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def fetch(weights=False, verify=False):
    from huggingface_hub import hf_hub_download

    BASE.mkdir(parents=True, exist_ok=True)
    names = list(FILES) if weights else META
    missing = [n for n in names if not (BASE / n).exists()]
    needed = sum(FILES[n][0] for n in missing)
    print(f"Snapshot {REV} | download {needed / 1e9:.2f} GB", flush=True)
    if needed and shutil.disk_usage(BASE).free < needed + (
        30_000_000_000 if weights else 50_000_000
    ):
        raise RuntimeError(
            "Insufficient free space on MODEL_DIR (keep 30 GB extra for full snapshot)"
        )

    def one(n):
        p = BASE / n
        if not p.exists():
            hf_hub_download(repo_id=REPO, filename=n, revision=REV, local_dir=BASE)
        size, digest = FILES[n]
        if p.stat().st_size != size or ((verify or n in META) and sha(p) != digest):
            raise RuntimeError(
                f"Snapshot mismatch: {n}. Move the bad file aside, then retry."
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(one, names), 1):
            if i % 10 == 0:
                print(f"Checked {i}/{len(names)} files", flush=True)


class Rejected(ValueError):
    """All diagnostics are safe to print without exposing message bodies."""


def normalize(obj, reserved, literals=None):
    if (
        not isinstance(obj, dict)
        or ("messages" in obj) == ("conversations" in obj)
        or obj.get("tools")
    ):
        raise ValueError("expected messages or conversations, text only")
    key, role, content = (
        ("messages", "role", "content")
        if "messages" in obj
        else ("conversations", "from", "value")
    )
    if not isinstance(obj[key], list):
        raise ValueError("dialogue must be a list")  # noqa: TRY004 (audit diagnostic)
    out = []
    for number, msg in enumerate(obj[key], 1):
        if not isinstance(msg, dict) or any(
            msg.get(k)
            for k in ("tool_calls", "reasoning_content", "thinking", "reasoning")
        ):
            raise ValueError("tool/reasoning or malformed message")
        r, val = msg.get(role), msg.get(content)
        r = {
            "human": "user",
            "gpt": "assistant",
            "model": "assistant",
            "developer": "system",
        }.get(r, r)
        want = "assistant" if out and out[-1]["role"] == "user" else "user"
        if r != want and not (not out and r == "system"):
            raise ValueError("expected optional system then alternating user/assistant")
        where = f"{key}[{number - 1}].{content} (message {number}, {r})"
        if content not in msg:
            raise ValueError(f"{where}: missing field")
        if not isinstance(val, str):
            kind = "null" if val is None else type(val).__name__
            raise ValueError(f"{where}: expected string, got {kind}")  # noqa: TRY004
        if not val.strip():
            raise ValueError(f"{where}: empty or whitespace-only text")
        hits = [(val.find(marker), marker) for marker in reserved if marker in val]
        if hits and literals is not None and r == "assistant":
            literals.append(
                {
                    "message": number,
                    "markers": {
                        marker: val.count(marker) for _, marker in sorted(hits)
                    },
                }
            )
        elif hits:
            pos, marker = min(hits)
            raise ValueError(
                f"{where}: GLM control token {marker!r} at character {pos + 1}"
            )
        out.append({"role": r, "content": val})
    if not out or out[-1]["role"] != "assistant":
        raise ValueError("missing final assistant")
    return out


class Encoder:
    def __init__(self, base):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.t.no_padding()
        self.t.no_truncation()
        self.plain = None
        self.added_ids = set(self.t.get_added_tokens_decoder())
        self.reserved = tuple(
            t.content for t in self.t.get_added_tokens_decoder().values()
        )
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        self.template = env.from_string((base / "chat_template.jinja").read_text())
        self.eos = self.t.token_to_id("<|endoftext|>")
        if self.eos != 154820:
            raise RuntimeError("unexpected tokenizer")

    def literal_ids(self, body):
        # Only the in-memory copy loses the added vocabulary. The GLM BPE,
        # pretokenizer and decoder stay intact, including byte fallbacks.
        if self.plain is None:
            from tokenizers import Tokenizer

            spec = json.loads(self.t.to_str())
            spec["added_tokens"] = []
            self.plain = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        ids = self.plain.encode(body, add_special_tokens=False).ids
        if not ids or self.added_ids.intersection(ids):
            raise ValueError("unexpected added ID in literal text")
        if self.t.decode(ids, skip_special_tokens=False) != body:
            raise ValueError("literal text does not round-trip")
        return ids

    def encode(self, obj):
        self.literals = []
        marked = isinstance(obj, dict) and LITERAL_KEY in obj
        if marked and obj[LITERAL_KEY] is not True:
            raise ValueError(f"{LITERAL_KEY} must be true or absent")
        msgs = normalize(obj, self.reserved, self.literals if marked else None)
        if marked and not self.literals:
            raise ValueError(
                "marked dialogue has no assistant marker; check line numbers"
            )
        # Independently reconstruct the exact text-only template, keeping char boundaries.
        s = "[gMASK]<sop><|system|>Reasoning Effort: Max"
        spans = []
        for m in msgs:
            role, body = m["role"], m["content"]
            s += "<|" + role + "|>"
            if role == "assistant":
                s += "<think></think>"
                start = len(s)
                s += body.strip()
                spans.append((start, len(s)))
            else:
                s += body
        if s != self.template.render(messages=msgs, add_generation_prompt=False):
            raise ValueError("unexpected template rendering")
        enc = self.t.encode(s, add_special_tokens=False)
        ids = enc.ids
        labels = [-100] * len(ids)
        # Independently verify the target tokens and their offsets, including byte fallbacks.
        j = 0
        offsets = enc.offsets
        replacements = []
        for a, b in spans:
            while j < len(ids) and offsets[j][1] <= a:
                j += 1
            first = j
            while j < len(ids) and offsets[j][0] < b:
                lo, hi = offsets[j]
                if not a <= lo < hi <= b:
                    raise ValueError("token crosses response boundary")
                labels[j] = ids[j]
                j += 1
            if (
                first == j
                or ids[first:j] != self.t.encode(s[a:b], add_special_tokens=False).ids
            ):
                raise ValueError("assistant span mismatch")
            if self.added_ids.intersection(ids[first:j]):
                if not marked:
                    raise ValueError("unexpected added ID in assistant body")
                replacements.append((first, j, self.literal_ids(s[a:b])))
        if marked:
            if len(replacements) != len(self.literals):
                raise ValueError("literal assistant span count mismatch")
            for first, end, pieces in reversed(replacements):
                ids[first:end] = pieces
                labels[first:end] = pieces
            if self.t.decode(ids, skip_special_tokens=False) != s:
                raise ValueError("literal dialogue does not round-trip")
            if self.added_ids.intersection(labels) or self.eos in ids:
                raise ValueError("control ID leaked into literal training data")
        # No padding or packing. EOS is appended only at the end of the complete dialogue.
        ids.append(self.eos)
        labels.append(self.eos)
        active = [x != -100 for x in labels]
        runs = sum(v and (i == 0 or not active[i - 1]) for i, v in enumerate(active))
        if runs != len(spans) or not runs or active[0] or not active[-2]:
            raise ValueError("label audit failed")
        return array("i", ids), array("i", labels), runs


def check_limit(limit):
    maximum = json.loads((BASE / "config.json").read_text())["text_config"][
        "max_position_embeddings"
    ]
    if not 32 <= limit <= maximum:
        raise ValueError(f"context must be 32..{maximum}")


def explain(ex):
    if isinstance(ex, json.JSONDecodeError):
        return f"JSON syntax at column {ex.colno}"
    return str(ex) if type(ex) is ValueError else type(ex).__name__


def recheck(path, limit, report):
    """Verify the input digest and inspect flagged lines without changing the report."""
    check_limit(limit)
    old = json.loads(report.read_text())
    if old["revision"] != REV:
        raise Rejected("Tokenizer revision changed. Run a full audit.")
    wanted = {n for k in ("errors", "dropped_lines_lengths") for n, _ in old[k]}
    chosen = {}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for n, raw in enumerate(stream, 1):
            digest.update(raw)
            if n in wanted:
                chosen[n] = raw
    if digest.hexdigest() != old["sha256"] or set(chosen) != wanted:
        raise Rejected("Dataset differs from audit.json. Run a full audit.")
    enc = Encoder(BASE)
    bad = 0
    for n, raw in chosen.items():
        try:
            ids, _, _ = enc.encode(json.loads(raw))
            flag = "OK" if len(ids) <= limit else "OVERLENGTH"
            print(f"line {n}: {flag} {len(ids)} tokens (limit {limit})")
        except (ValueError, TypeError, UnicodeError) as ex:
            print(f"line {n}: {explain(ex)}")
            bad += 1
    print(
        f"Rechecked {len(chosen)} flagged rows. Invalid: {bad}. Original report unchanged."
    )
    if bad:
        raise Rejected("Correct the flagged rows before training, then run audit.")


def export_rows(path, dest, rejected, digest):
    """Write only unchanged valid rows. Refuse to replace any file."""
    import tempfile

    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise Rejected(f"Export path already exists: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        draft = Path(tmp) / "rows"
        h = hashlib.sha256()
        with open(path, "rb") as src, draft.open("xb") as out:
            for n, raw in enumerate(src, 1):
                h.update(raw)
                if n not in rejected and raw.strip():
                    out.write(raw)
        if h.hexdigest() != digest:
            raise Rejected("Dataset changed while exporting")
        os.link(draft, dest)
    print(f"Exported unchanged valid rows to {dest}. Run audit again on that file.")


def export_literals(path, dest, selected, limit):
    """Mark explicitly chosen dialogues in a separate file, preserving all text."""
    import tempfile

    if (
        dest.exists()
        or dest.is_symlink()
        or dest.resolve() == (WORK / "audit.json").resolve()
    ):
        raise Rejected(f"Choose a new JSONL path: {dest}")
    missing = set(selected)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        draft = Path(tmp) / "candidate.jsonl"
        with path.open("rb") as src, draft.open("xb") as out:
            for n, raw in enumerate(src, 1):
                if n in missing:
                    try:
                        row = json.loads(raw)
                    except (ValueError, UnicodeError) as exc:
                        raise Rejected(f"line {n}: {explain(exc)}") from None
                    if not isinstance(row, dict) or LITERAL_KEY in row:
                        raise Rejected(f"line {n}: expected an unmarked JSON object")
                    # Preserve all source bytes, including escaped strings, whitespace and CRLF.
                    if not raw.lstrip().startswith(b"{"):
                        raise Rejected(f"line {n}: expected a UTF-8 JSON object")
                    prefix = ('{"' + LITERAL_KEY + '":true,').encode("ascii")
                    raw = raw.replace(b"{", prefix, 1)
                    missing.remove(n)
                out.write(raw)
        if missing:
            raise Rejected(f"No such lines: {sorted(missing)}")
        _, stats = audit(draft, limit)
        if stats["overlength"]:
            raise Rejected("Candidate contains overlength rows. No export created.")
        os.link(draft, dest)
    print(f"Audited and saved all dialogues to {dest}. Use that file for training.")


def audit(path, limit=DEFAULT_CONTEXT, export_clean=None):
    check_limit(limit)
    enc = Encoder(BASE)
    rows, dropped, errors = [], [], []
    literal_rows = []
    counts = {"assistant_spans": 0, "tokens": 0, "targets_including_eos": 0}
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for n, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                ids, labels, runs = enc.encode(json.loads(raw))
            except (ValueError, TypeError, UnicodeError) as ex:
                errors.append([n, explain(ex)])
                continue
            if len(ids) > limit:
                dropped.append([n, len(ids)])
                continue
            rows.append((ids, labels))
            if enc.literals:
                literal_rows.append(
                    {"line": n, "length": len(ids), "messages": enc.literals}
                )
                print(
                    f"line {n}: literal text verified, {len(ids)} tokens, {enc.literals}"
                )
            counts["assistant_spans"] += runs
            counts["tokens"] += len(ids)
            counts["targets_including_eos"] += len(labels) - labels.count(-100)
            if n % 1000 == 0:
                print(f"Audited {n} lines", flush=True)
    stats = dict(
        **counts,
        revision=REV,
        sha256=digest.hexdigest(),
        context=limit,
        kept=len(rows),
        max_length=max((len(x) for x, _ in rows), default=0),
        overlength=len(dropped),
        invalid=len(errors),
        literal_dialogues=len(literal_rows),
    )
    WORK.mkdir(parents=True, exist_ok=True)
    atomic(
        WORK / "audit.json",
        dict(
            **stats,
            dropped_lines_lengths=dropped,
            errors=errors,
            literal_rows=literal_rows,
        ),
    )
    print(json.dumps(stats), flush=True)
    for n, reason in errors[:30]:
        print(f"line {n}: {reason}")
    for n, length in dropped[:30]:
        print(f"line {n}: {length} tokens, over by {length - limit}")
    if export_clean is not None and rows:
        export_rows(
            path, export_clean, {n for n, _ in errors + dropped}, digest.hexdigest()
        )
    elif errors or not rows:
        raise Rejected(f"Dataset rejected. See {WORK / 'audit.json'}")
    return rows, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "prefetch", "verify"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--recheck", type=Path, metavar="PREVIOUS_AUDIT_JSON")
    options.add_argument("--export-clean", type=Path, metavar="NEW_JSONL")
    options.add_argument(
        "--export-literals",
        type=Path,
        metavar="NEW_JSONL",
        help="keep all dialogues and mark selected assistant text as literal",
    )
    p.add_argument(
        "--literal-lines",
        metavar="N,N,...",
        help="1-based physical JSONL lines for --export-literals",
    )
    a = p.parse_args()
    if a.mode != "audit" and (a.recheck or a.export_clean or a.export_literals):
        p.error("recheck and exports only supported by audit")
    if (a.literal_lines is None) != (a.export_literals is None):
        p.error("use --literal-lines together with --export-literals")
    if a.export_literals:
        try:
            selected = [int(n) for n in a.literal_lines.split(",")]
        except ValueError:
            p.error("expected positive integer line numbers separated by commas")
        if min(selected) < 1 or len(selected) != len(set(selected)):
            p.error("line numbers must be positive and unique")
    fetch()
    try:
        if a.export_literals:
            export_literals(a.data, a.export_literals, selected, a.context)
        elif a.recheck:
            recheck(a.data, a.context, a.recheck)
        else:
            audit(a.data, a.context, a.export_clean)
            if a.mode != "audit":
                fetch(True, a.mode == "verify")
    except Rejected as ex:
        p.exit(2, f"{ex}\n")
