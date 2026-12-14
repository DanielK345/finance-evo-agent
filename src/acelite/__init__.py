"""
ACE-lite: one ACE loop (generator -> executor -> reflector -> verify -> curator)
on a fixed, strong generator (ViNumQA's Vietnamese prompt, kNN train examples,
one repair attempt). No outer prompt search.

    python -m src.acelite train --config configs/acelite_fake.yaml --out runs/acelite/fake
    modal run run_acelite.py::train --run-id lite_v1
"""
