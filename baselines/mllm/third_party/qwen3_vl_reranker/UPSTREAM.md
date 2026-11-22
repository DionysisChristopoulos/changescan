# Upstream provenance

`qwen3_vl_reranker.py` is vendored unchanged (used for Qwen3-VL-Reranker) from
<https://github.com/QwenLM/Qwen3-VL-Embedding/blob/393e2978d27852b0d0230d6994f37f9c15bed73c/src/models/qwen3_vl_reranker.py>
at commit `393e2978d27852b0d0230d6994f37f9c15bed73c`.

The upstream project is licensed under Apache License 2.0; its license is in this directory.

`baselines/mllm/reranker.py` uses the official query/document template and yes/no head of this file, reads the raw
margin `logit_yes - logit_no` instead of its sigmoid, and checks that both images survive preprocessing (the upstream
`tokenize` may replace a failed vision preprocessing with a `NULL` text conversation).
