"""Prompts and instructions (supplementary material, "Prompts and Settings").

ChangeScan embeds every state with the ten templates below. The two MLLM embedders (WeMM-Embedding, Qwen3-VL-Embedding)
also receive an instruction, one for images and one for texts. The pair and query instructions are used only by the
pair-embedding baseline.
"""

TEMPLATES = (
    "an aerial photo of a {}.",
    "a satellite image of a {}.",
    "aerial view of the {}.",
    "an overhead photo of a {}.",
    "a top-down image showing a {}.",
    "a high-resolution satellite photo of a {}.",
    "an orthophoto depicting a {}.",
    "aerial landscape of the {}.",
    "a vertical aerial view of the {}.",
    "an image captured from above showing a {}.",
)

IMAGE_INSTRUCTION = (
    "Represent the visible land cover, objects, and infrastructure in this "
    "satellite image for text-to-image retrieval."
)
TEXT_INSTRUCTION = (
    "Retrieve satellite images depicting the described visible land cover, "
    "object, or infrastructure."
)

# Baselines only.
PAIR_INSTRUCTION = (
    "Represent the visual and semantic changes between these two satellite images. "
    "The first image is earlier and the second image is later."
)
QUERY_INSTRUCTION = "Retrieve ordered satellite-image pairs that exhibit the described change."
