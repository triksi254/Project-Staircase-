"""Review staged FAQ candidates and merge accepted ones into data/faq_corpus.json.

Human-in-the-loop by design: a wrong fact told to a real student is a real
harm (unlike in the dissertation-evaluation context), so nothing here ever
auto-merges a draft produced by ``faq.faq_candidate_generator``.

Append-only: ``data/faq_corpus.json`` is positionally indexed --
``evaluation/gold_queries.json`` / ``gold_queries_b.json`` reference entries
by list position (``gold_id``) -- so existing entries are never reordered or
edited; accepted candidates are always appended at the end, in order.

Usage:
    python scripts/review_faq_candidates.py --candidates data/faq_candidates/bcu_20260101.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "data" / "faq_corpus.json"
DEFAULT_MANIFEST = ROOT / "data" / "faq_candidates" / ".processed_hashes.json"

#: The fields that actually belong in data/faq_corpus.json. Everything else
#: on a candidate (source_url, source_field, source_hash, scraped_at, status)
#: is staging/provenance metadata, recorded in the manifest instead -- never
#: written into the corpus, so its schema stays exactly what the retriever
#: and classifier already expect.
CORPUS_FIELDS = ("question", "answer", "keywords", "category", "institution")


def load_candidates(path: Path) -> List[Dict[str, Any]]:
    """A candidates file: a bare list, or ``{"candidates": [...]}``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw.get("candidates", raw) if isinstance(raw, dict) else raw


def load_processed_hashes(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    """``{source_hash: {institution, source_field, source_url, merged_at,
    corpus_index}}`` for every candidate already merged, or ``{}`` if the
    manifest doesn't exist yet (first run)."""
    path = Path(manifest_path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def filter_new(candidates: List[Dict[str, Any]],
               processed: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Candidates whose ``source_hash`` isn't already in *processed*.

    This is the re-scrape dedup step: an unchanged page produces the same
    ``source_hash`` (see ``faq.faq_candidate_generator.source_hash``) and is
    skipped here before a human ever has to look at it again.
    """
    return [c for c in candidates if c.get("source_hash") not in processed]


def review(
    candidates: List[Dict[str, Any]],
    *,
    decide: Callable[[Dict[str, Any]], str],
    edit: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply one accept/reject/edit decision per candidate.

    *decide* returns ``"a"`` (accept), ``"r"`` (reject), or ``"e"`` (edit then
    accept, via *edit*). Pure except for calling the supplied callbacks --
    the interactive ``main()`` below is the only thing that uses real input.
    """
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for candidate in candidates:
        choice = decide(candidate).strip().lower()
        if choice == "a":
            accepted.append(candidate)
        elif choice == "e" and edit is not None:
            accepted.append(edit(candidate))
        else:
            rejected.append(candidate)
    return accepted, rejected


def append_to_corpus(corpus_path: Path, accepted: List[Dict[str, Any]]) -> int:
    """Append *accepted* candidates (corpus fields only) to the corpus.

    Existing entries are read and re-written byte-for-byte unchanged apart
    from the new entries landing after them -- never reordered, never
    mutated. Returns the number of entries appended (0 is a valid no-op).
    """
    if not accepted:
        return 0
    path = Path(corpus_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for candidate in accepted:
        data["faqs"].append({k: candidate[k] for k in CORPUS_FIELDS})
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(accepted)


def record_processed(manifest_path: Path, accepted: List[Dict[str, Any]],
                     rejected: List[Dict[str, Any]] = (),
                     *, corpus_index_start: int) -> None:
    """Record every reviewed candidate's outcome, keyed by its source_hash.

    Rejected candidates are recorded too (status ``"rejected"``, no
    ``corpus_index``) -- otherwise an unchanged page would re-show an
    already-rejected draft on every re-scrape, which is exactly the
    redundant-review cost this manifest exists to avoid.
    """
    path = Path(manifest_path)
    manifest = load_processed_hashes(path)
    now = datetime.now(timezone.utc).isoformat()
    for offset, candidate in enumerate(accepted):
        manifest[candidate["source_hash"]] = {
            "institution": candidate.get("institution"),
            "source_field": candidate.get("source_field"),
            "source_url": candidate.get("source_url"),
            "status": "merged",
            "merged_at": now,
            "corpus_index": corpus_index_start + offset,
        }
    for candidate in rejected:
        manifest[candidate["source_hash"]] = {
            "institution": candidate.get("institution"),
            "source_field": candidate.get("source_field"),
            "source_url": candidate.get("source_url"),
            "status": "rejected",
            "merged_at": now,
            "corpus_index": None,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _print_candidate(c: Dict[str, Any]) -> None:
    print("-" * 70)
    print("institution:", c.get("institution"), " category:", c.get("category"))
    print("source:", c.get("source_url"))
    print("Q:", c.get("question"))
    print("A:", c.get("answer"))


def _interactive_decide(c: Dict[str, Any]) -> str:
    _print_candidate(c)
    return input("[a]ccept / [r]eject / [e]dit answer? ")


def _interactive_edit(c: Dict[str, Any]) -> Dict[str, Any]:
    new_answer = input("Corrected answer: ")
    return {**c, "answer": new_answer}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args(argv)

    candidates = load_candidates(args.candidates)
    processed = load_processed_hashes(args.manifest)
    fresh = filter_new(candidates, processed)
    print("%d candidate(s), %d already processed, %d to review" % (
        len(candidates), len(candidates) - len(fresh), len(fresh)))
    if not fresh:
        return 0

    accepted, rejected = review(fresh, decide=_interactive_decide, edit=_interactive_edit)
    corpus_before = json.loads(args.corpus.read_text(encoding="utf-8"))
    start_index = len(corpus_before["faqs"])
    n = append_to_corpus(args.corpus, accepted)
    record_processed(args.manifest, accepted, rejected, corpus_index_start=start_index)
    print("Appended %d, rejected %d (both recorded; neither is re-shown "
          "unless the source page's text actually changes)." % (n, len(rejected)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
