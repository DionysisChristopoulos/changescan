"""Prompts and instructions of the MLLM baselines (Table 2), verbatim as in our runs.

Pair embedding: WeMM-Embedding embeds an image pair with PAIR_INSTRUCTION and a query wording with QUERY_INSTRUCTION.
Pair reranker: Qwen3-VL-Reranker judges (query, pair) with RERANK_INSTRUCTION; the document is the two images followed
by RERANK_CHRONOLOGY (the reranker's own system prompt and template are in its vendored code).
Captions: Qwen3-VL captions a pair with CAPTION_PROMPT (its internal whitespace is part of the prompt).
Temporal choice: Qwen3-VL sees every image of a location, each after its frame caption (CHOICE_FRAME), then the text of
`choice_prompt`.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------- pair embedding (WeMM-Embedding)
PAIR_INSTRUCTION = (
    "Represent the visual and semantic changes between these two satellite images. "
    "The first image is earlier and the second image is later."
)
QUERY_INSTRUCTION = "Retrieve ordered satellite-image pairs that exhibit the described change."

# ---------------------------------------------------------------------------- pair reranker (Qwen3-VL-Reranker)
RERANK_INSTRUCTION = (
    "Given a textual change query and two satellite images in chronological order, "
    "estimate whether the change described by the query occurs from the first image "
    "to the second image. Use visual evidence and respect the direction of change."
)
RERANK_CHRONOLOGY = "Image 1 is the earlier observation. Image 2 is the later observation."

# ---------------------------------------------------------------------------- captions (Qwen3-VL Instruct)
CAPTION_PROMPT = """You are a remote sensing change detection analyst.
    Compare the two satellite images captured at different times and describe the observed differences.
    Do not describe each image separately, only describe the changes between them.
    If the images appear identical or differ only in illumination, color tone, or other radiometric variations, state "No significant change observed."
    If changes exist, output answer in a news style with one sentence using precise phrases separated by commas."""

# ---------------------------------------------------------------------------- temporal choice (Qwen3-VL Instruct)
CHOICE_INSTRUCTION = (
    "These frames show the same satellite site from earliest to latest. Dates identify "
    "observations, not the exact time of a change. Select exactly one listed "
    "earlier-to-later pair, even when the queried change is unclear or absent. "
    "Reply with only its option label."
)
CHOICE_TASKS = {
    "representative_pair": (
        "Which pair gives the clearest before-versus-after visual evidence for the "
        "queried change? The frames need not be adjacent."
    ),
    "adjacent": (
        "Which adjacent pair best marks the first observed appearance or reduction "
        "of the queried feature? If none is clear, choose the most plausible adjacent boundary."
    ),
    "transition": (
        "Which pair has the latest clear source-state observation before the first clear "
        "target-state observation? If unclear, choose the most plausible source-to-target boundary."
    ),
}
CHOICE_FRAME = "Frame {i}, acquired {date}:"          # the text before image i


def choice_prompt(dates: list[str], query_text: str, task: str, options: list[tuple[str, int, int]]) -> str:
    """The text after the images: instruction, dates, query, task, and the options (label, t_b, t_a)."""
    lines = "\n".join(f"Frame {i}: acquired {d}" for i, d in enumerate(dates))
    opts = "\n".join(f"{label}: Frame {b} before Frame {a}" for label, b, a in options)
    return (f"{CHOICE_INSTRUCTION}\n{lines}\nChange query: {query_text}\n"
            f"{task}\nOptions:\n{opts}\nAnswer with only one option label.")
