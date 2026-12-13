import json

src = open("mass_top8_cell.min.py", encoding="utf-8").read()
gate = "if 'ROOT' in globals() and 'COMP' in globals():"
checks = {
    "ROOT/COMP globals gate": gate in src,
    "uses test.parquet": "test.parquet" in src,
    "uses frozen_candidate_evidence": "frozen_candidate_evidence" in src,
    "writes backup pre_mass_top8": "submission_pre_mass_top8" in src,
    "fail-closed path": "failed closed" in src,
    "atomic os.replace": "os.replace" in src,
    "budget guard": "budget exhausted" in src,
    "audit json written": "mass_top8_audit.json" in src,
}
print(json.dumps(checks, indent=1))
