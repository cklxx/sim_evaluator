"""Isolated adapter layer for `lixinqi/rp_expr` joint sequence folding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from .types import ElementT, MultiSetFeature, SeqFeature, is_valid_element


class RpExprUnavailableError(RuntimeError):
    """Raised when `lixinqi/rp_expr` is required but not installed."""


class RpExprAdapter(Protocol):
    """Protocol converting N ordered sequences into N per-body MultiSetFeatures."""

    def sequences_to_multisets(
        self,
        sequences: Sequence[SeqFeature],
    ) -> list[MultiSetFeature[int]]:
        """Jointly parse sequences and extract per-body token occurrence dicts."""
        ...


class LixinqiRpExprAdapter:
    """Adapter delegating to `lixinqi/rp_expr` (`2433e655+`).

    Enforces the formal-spec contract (`docs/general-metrics-evaluator.md`):
      - Unified Primitive ID vocabulary across all sequences in a call.
      - Joint parsing with ``window_size=8`` and ``fold_policy="default"``.
      - Calls ``get_unique_symbols_in_lets(expr)`` ONCE on the joint expression,
        obtaining ``list[dict[TokenId, int]]`` (per-body non-root reachable TokenId
        occurrence counts, not aggregated across bodies).
      - Wraps each dictionary directly into ``MultiSetFeature(elem2counts=...)``
        in original sequence order without per-body expression reconstruction.
      - Preserves empty sequences at their original indices as empty
        ``MultiSetFeature(elem2counts={})`` (guarding against ``RpExprParser``'s
        assertion error when mixing empty and non-empty bodies).
    """

    def __init__(
        self,
        *,
        window_size: int = 8,
        fold_policy: str = "default",
    ) -> None:
        self.window_size = window_size
        self.fold_policy = fold_policy

    def sequences_to_multisets(
        self,
        sequences: Sequence[SeqFeature],
    ) -> list[MultiSetFeature[int]]:
        try:
            from rp_expr import RpExprParser, get_unique_symbols_in_lets
        except ImportError as exc:
            raise RpExprUnavailableError(
                "StructuralDiff requires `lixinqi/rp_expr` "
                "(install optional extra `rp-expr`: "
                "`pip install 'rp-expr @ git+https://github.com/lixinqi/rp_expr.git'`)"
            ) from exc

        encoded_all = _encode_with_shared_vocab(sequences)
        non_empty_indices = [idx for idx, seq in enumerate(encoded_all) if len(seq) > 0]
        if not non_empty_indices:
            return [MultiSetFeature(elem2counts={}) for _ in sequences]

        non_empty_seqs = [encoded_all[idx] for idx in non_empty_indices]
        parser = RpExprParser(window_size=self.window_size, fold_policy=self.fold_policy)
        expr, _token_id2primitive_id = parser(non_empty_seqs)
        per_body_dicts = get_unique_symbols_in_lets(expr)

        if not isinstance(per_body_dicts, list) or not all(
            isinstance(item, Mapping) for item in per_body_dicts
        ):
            raise RuntimeError(
                "Incompatible `rp_expr.get_unique_symbols_in_lets` return type: expected "
                "list[dict[TokenId, int]] (lixinqi/rp_expr >= 2433e655), "
                f"got {type(per_body_dicts).__name__}"
            )
        if len(per_body_dicts) != len(non_empty_seqs):
            raise RuntimeError(
                f"rp_expr returned mismatched body count: expected {len(non_empty_seqs)}, "
                f"got {len(per_body_dicts)}"
            )

        result: list[MultiSetFeature[int]] = [
            MultiSetFeature(elem2counts={}) for _ in sequences
        ]
        for body_pos, orig_idx in enumerate(non_empty_indices):
            raw_counts = per_body_dicts[body_pos]
            clean_counts = {int(tok): int(cnt) for tok, cnt in raw_counts.items()}
            result[orig_idx] = MultiSetFeature(elem2counts=clean_counts)

        return result


def _encode_with_shared_vocab(sequences: Sequence[Sequence[ElementT]]) -> list[list[int]]:
    """Map elements from all sequences into a unified Primitive ID vocabulary."""
    vocab: dict[tuple[type, ElementT], int] = {}
    encoded: list[list[int]] = []
    for seq_idx, seq in enumerate(sequences):
        ids: list[int] = []
        for elem_idx, elem in enumerate(seq):
            if not is_valid_element(elem):
                raise TypeError(
                    f"Sequence {seq_idx} element {elem_idx} must be str or int (not bool), "
                    f"got {type(elem).__name__}"
                )
            key = (type(elem), elem)
            prim_id = vocab.get(key)
            if prim_id is None:
                prim_id = len(vocab)
                vocab[key] = prim_id
            ids.append(prim_id)
        encoded.append(ids)
    return encoded


def is_rp_expr_available() -> bool:
    """Return True if `lixinqi/rp_expr` is importable in the current environment."""
    try:
        import rp_expr  # noqa: F401
    except ImportError:
        return False
    return True
