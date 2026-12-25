"""Load Loyal Puli packed weights via the loader shipped in the model repo.

Loyal Puli 1.5 uses the ``glimmer-ternary-v1`` format of
``LoyalAI/Loyal-Puli-1.5-30B``; the older ``glimmer-ternary-v2`` format of
``LoyalAI/Loyal-Puli-30B`` is still accepted.  Only the scripts in the model
repository can read those formats, so we reuse them directly: the
repository's ``puli_mlx.py`` is imported from the model directory and provides
the ``Puli`` model class and ``generate`` generator.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

STRENGTHS = ("low", "medium", "high", "xhigh")
DEFAULT_MODEL_DIR = "puli"
MODEL_REPO = "LoyalAI/Loyal-Puli-1.5-30B"
LEGACY_MODEL_REPO = "LoyalAI/Loyal-Puli-30B"
MAX_CONTEXT = 131072  # Puli 1.5 config declares 1M positions but is trained/served at 131K
DRAFT_REPO = "z-lab/Muse-Glimmer-30B-DFlash2"
DEFAULT_DRAFT_DIR = "puli-dflash"

# Reply format of the Muse Glimmer ATEM template used by Puli:
#   <|start|>assistant to=self<|message|> ...thinking... <|eom|> to=user<|message|> ...answer... <|eot|>
ANSWER_MARK = " to=user<|message|>"
END_MARKERS = ("<|eot|>", "<|eom|>")
SPECIAL_RE = re.compile(r"<\|[^|<>\n]+\|>")
ROLE_PREFIX_RE = re.compile(r"^\s*(?:assistant\s+)?to=self\s*")
CHANNEL_START = "<|start|>"


class PuliError(RuntimeError):
    """Raised for model loading / usage problems."""


def is_draft_dir(path: Path) -> bool:
    """True if ``path`` looks like a downloaded DFlash 2 draft model folder."""
    if not (path / "config.json").is_file():
        return False
    return any(path.glob("*.safetensors"))


def resolve_draft_ref(draft: str, model_dir: Path) -> str:
    """Use a local ``puli-dflash`` folder when ``--draft`` is given without a path.

    If ``draft`` is the default repo id and a downloaded ``puli-dflash`` folder
    sits next to the model directory (or in the current directory), use it so
    no network access is needed at startup.
    """
    if draft != DRAFT_REPO:
        return draft
    candidates = [Path.cwd() / DEFAULT_DRAFT_DIR, model_dir.parent / DEFAULT_DRAFT_DIR]
    for cand in candidates:
        if is_draft_dir(cand):
            return str(cand)
    return draft


def _load_runtime_module(model_dir: Path) -> ModuleType:
    script = model_dir / "puli_mlx.py"
    if not script.is_file():
        raise PuliError(
            f"{script} not found.\n"
            f"Download the model first, e.g.:\n"
            f"  puli download --local-dir {model_dir}\n"
            f"(add --mirror https://hf-mirror.com if huggingface.co is unreachable)"
        )
    # puli_mlx.py (and, for legacy Loyal-Puli-30B, the optional dflash_mlx.py)
    # resolve imports relative to the model directory, so put it on sys.path.
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    spec = importlib.util.spec_from_file_location("puli_model_runtime", script)
    if spec is None or spec.loader is None:
        raise PuliError(f"cannot import {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["puli_model_runtime"] = module
    spec.loader.exec_module(module)
    return module


PARTIAL_SPECIAL_RE = re.compile(r"<\|[^|<>\n]*$")


def _clean(text: str) -> str:
    text = SPECIAL_RE.sub("", text)
    # a special token split across tokens is not decoded yet: drop the
    # incomplete trailing "<|..." until the next token completes it
    text = PARTIAL_SPECIAL_RE.sub("", text)
    return text


def _strip_marker_prefix(text: str) -> str:
    """Drop a trailing partial `` to=user<|message|>`` marker from reasoning."""
    for k in range(min(len(ANSWER_MARK) - 1, len(text)), 0, -1):
        if ANSWER_MARK.startswith(text[-k:]):
            return text[:-k]
    return text


def _reasoning_text(raw_head: str) -> str:
    """Clean the raw reasoning channel.

    Real Puli output looks like::

         to=self<|message|>...thinking...<|eom|><|start|>assistant to=user<|message|>...answer...<|eot|>

    so everything from the last ``<|start|>`` on belongs to the next channel
    (the answer), not to reasoning.
    """
    if CHANNEL_START in raw_head:
        before, after = raw_head.rsplit(CHANNEL_START, 1)
        tail = after.lstrip()
        # "<|start|>assistant to=user...", "<|start|>assistant" or a tool call:
        # this "<|start|>" opens the next channel, not reasoning.
        # ("<|start|>assistant to=self<|message|>" would still be reasoning.)
        if "to=self" not in tail and (tail == "" or tail.startswith("assistant") or tail.startswith("to=")):
            raw_head = before
    cleaned = _strip_marker_prefix(_clean(raw_head))
    m = ROLE_PREFIX_RE.match(cleaned)
    if m:
        return cleaned[m.end() :]
    if cleaned.lstrip().startswith("assistant"):
        # the channel prefix ("assistant to=self") is still being decoded
        return ""
    return cleaned


class AnswerExtractor:
    """Split decoded output into ``reasoning`` and final ``content`` deltas.

    Puli emits its thinking on the ``to=self`` channel and the answer on the
    ``to=user`` channel.  This mirrors what the official ``puli_mlx.py`` does
    (print everything after `` to=user<|message|>``) but keeps the thinking
    channel available for OpenAI-style ``reasoning_content``.
    """

    def __init__(self) -> None:
        self._sent_reasoning = 0
        self._sent_content = 0
        self._mark_seen = False

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Return a list of ``(channel, delta)`` events for the text so far."""
        events: list[tuple[str, str]] = []
        if ANSWER_MARK in text:
            self._mark_seen = True
            head, tail = text.split(ANSWER_MARK, 1)
            reasoning = _reasoning_text(head)
            for marker in END_MARKERS:
                idx = tail.find(marker)
                if idx != -1:
                    tail = tail[:idx]
            content = _clean(tail)
        else:
            # withhold any trailing text that could still become the answer marker
            reasoning = _reasoning_text(text)
            content = ""
        if len(reasoning) > self._sent_reasoning:
            events.append(("reasoning", reasoning[self._sent_reasoning :]))
            self._sent_reasoning = len(reasoning)
        if len(content) > self._sent_content:
            events.append(("content", content[self._sent_content :]))
            self._sent_content = len(content)
        return events

    def finish(self, text: str) -> list[tuple[str, str]]:
        """Flush any held-back text once generation has stopped."""
        events: list[tuple[str, str]] = []
        if self._mark_seen:
            return events
        # No answer channel was emitted (e.g. truncated before the model moved
        # to "to=user"): surface the remaining cleaned text as reasoning only.
        reasoning = _reasoning_text(text)
        if len(reasoning) > self._sent_reasoning:
            events.append(("reasoning", reasoning[self._sent_reasoning :]))
            self._sent_reasoning = len(reasoning)
        return events


class PuliRuntime:
    """Loaded Puli model + tokenizer, ready to generate."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, draft: str | None = None):
        model_dir = Path(model_dir).expanduser().resolve()
        if not model_dir.is_dir():
            raise PuliError(f"model directory not found: {model_dir}")
        self.model_dir = model_dir
        self.module = _load_runtime_module(model_dir)

        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        # Puli 1.5's template expects reasoning_effort; the older Puli 30B
        # template expects reasoning_strength. Detect from the template itself.
        template = getattr(self.tokenizer, "chat_template", None) or ""
        if isinstance(template, dict):
            template = " ".join(str(v) for v in template.values())
        self.strength_kwarg = (
            "reasoning_effort" if "reasoning_effort" in template else "reasoning_strength"
        )

        self.drafter = None
        if draft:
            loader = getattr(self.module, "load_drafter", None)
            if loader is None:
                raise PuliError(
                    "the DFlash 2 draft model is not available for this model "
                    "(Puli 1.5 ships without dflash_mlx.py; DFlash is only for "
                    f"{LEGACY_MODEL_REPO}). Run without --draft."
                )
            draft_ref = resolve_draft_ref(draft, model_dir)
            try:
                self.drafter = loader(draft_ref)
            except Exception as exc:  # noqa: BLE001
                raise PuliError(
                    f"could not load the DFlash 2 draft model {draft!r}: {exc}\n"
                    f"Download it first:\n"
                    f"  puli download --draft-only --mirror https://hf-mirror.com\n"
                    f"(or pass an existing folder: --draft path/to/{DEFAULT_DRAFT_DIR})"
                ) from exc
        self.model = self.module.Puli(model_dir)
        self.max_context = min(int(self.model.c["max_position_embeddings"]), MAX_CONTEXT)
        self.guesses = int(getattr(self.module, "GUESSES", 0))

    def encode(
        self,
        messages: list[dict],
        strength: str = "low",
        add_generation_prompt: bool = True,
    ) -> list[int]:
        if strength not in STRENGTHS:
            raise ValueError(f"strength must be one of {STRENGTHS}, got {strength!r}")
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=add_generation_prompt,
            **{self.strength_kwarg: strength},
        )
        if isinstance(ids, dict):  # defensive: tokenize=True, return_dict=False
            ids = ids["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(i) for i in ids]

    def stream(
        self,
        ids: list[int],
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ):
        """Yield lists of new token ids (thin wrapper over the repo's generate).

        The Puli 1.5 ``generate`` yields one int token at a time; the older
        Puli 30B one yields (possibly multi-token) lists. Normalize to lists.
        """
        room = self.max_context - len(ids) - self.guesses
        if room <= 0:
            raise PuliError(
                f"prompt fills the context window ({len(ids)} tokens, max {self.max_context})"
            )
        limit = max(1, min(int(max_tokens), room))
        kwargs = {}
        if self.drafter is not None:
            kwargs["drafter"] = self.drafter
        for new in self.module.generate(
            self.model,
            ids,
            limit,
            float(temperature),
            **kwargs,
        ):
            if isinstance(new, int):
                yield [new]
            else:
                yield list(new)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)
