"""
ace — The inner ACE loop of EvoACE (docs/innovations/EVOAGENT_ACE_COMBINED.md).

Modules:
    text        Vietnamese tokenisation, rule triggers, overlap measures
    clusters    question clusters (clusters_vi.json), training only
    diagnosis   rule-based diagnosis of an EA failure
    playbook    the playbook (sections, bullets, metadata, I/O)
    retrieval   bullet scoring and tiers (BM25 + embeddings + value + freshness)
    gate        static quality gate for candidate rules
    runner      batched generation + scoring with a prompt-hash cache
    reflector   inner reflector (local Qwen or an OpenAI-compatible API)
    curator     quarantine, quota, gate, A/B, dedup, insert
    loop        the inner pass, maintenance, checkpoints, resume
    evoace      the outer EvoAgent loop around the inner pass (variants A and B)

Imports are kept lazy so `import src.ace` does not load the GPU stack.
"""
