# Dependency independence report

- Notebook: `D:\term 7\NLP\Final project\submission-consolidated-20261220-outputs-cleared-37cf6348\clean_submission_20261220T124916Z\Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb`
- SHA-256: `2f3521290fdd3588a8526d64750e379679f69eb4288f70c6f6f1e1629cdbfdee`
- AST was applied to notebook code-cell `source` only; saved output values were not inspected.

## Active notebook independence

- No direct or relative import resolves to any of the 47 project `.py` modules.
- No relative imports; no `__import__`, `runpy`, built-in `exec`/`eval`, `spec_from_file_location`, `SourceFileLoader`, or `load_module` calls found in notebook code source. `.eval()` calls are model methods, not Python built-ins.
- `importlib.metadata` and `importlib.util.find_spec` are used for package version/availability reporting, not project-module loading.
- No `sys.path` mutation, subprocess import/call, or file-based Python module loader found.
- No source file was deleted, so no active notebook reference to a deleted `.py` file exists. Source comments/docstrings mention prior filenames as migration provenance.
- Direct notebook imports: IPython.display, __future__, av, builtins, collections, collections.abc, concurrent.futures, contextlib, contextvars, copy, csv, ctranslate2, ctypes, dataclasses, datetime, ddgs, ddgs.exceptions, enum, faster_whisper, functools, gc, hashlib, html, importlib.metadata, importlib.util, inspect, io, itertools, json, math, matplotlib.pyplot, numpy, numpy.typing, os, pandas, pathlib, platform, psutil, random, re, requests, scipy, sklearn, sklearn.feature_extraction.text, sklearn.linear_model, sklearn.metrics, statistics, sys, tempfile, time, torch, trafilatura, transformers, types, typing, unicodedata, urllib.parse, uuid, warnings.
- External top-level package imports (not installed or altered): IPython, av, ctranslate2, ddgs, faster_whisper, matplotlib, numpy, pandas, psutil, requests, scipy, sklearn, torch, trafilatura, transformers.

## Non-notebook dependency graph retained

- Static project-local import edges across `.py` sources: **45**. These include preserved tests and support tools, not active notebook dependencies.
- `eval_arafacts.py` imports local module(s): `safety_policy`, `verdict_layer`.
- `haneen_evidence_retrieval.py` imports local module(s): `haneen_phase1_extension`, `haneen_phase1_validation`, `multi_agent_contracts`, `safety_policy`.
- `haneen_phase1_extension.py` imports local module(s): `safety_policy`.
- `haneen_phase1_validation.py` imports local module(s): `haneen_phase1_extension`, `notebook_source`, `safety_policy`.
- `haneen_recover_arafacts.py` imports local module(s): `haneen_phase1_extension`.
- `results/central_safety_closure_20261220T001349Z/integrate_safety.py` imports local module(s): `notebook_source`.
- `results/phase_d_pre_experiment_verification_20261220T005654Z/phase_d_data_audit.py` imports local module(s): `generate_policy`, `safety_policy`.
- `results/phase_d_pre_experiment_verification_20261220T005654Z/phase_d_entrypoint_inventory.py` imports local module(s): `notebook_source`.
- `results/phase_d_pre_experiment_verification_20261220T005654Z/phase_d_synthetic_checks.py` imports local module(s): `notebook_source`, `safety_policy`, `test_safety_policy`.
- `results/phase_e_automated_remediation_20261220T013243Z/apply_notebook_source_updates.py` imports local module(s): `notebook_source`.
- `results/phase_e_automated_remediation_20261220T013243Z/phase_e_access_and_augmentation_audit.py` imports local module(s): `notebook_source`.
- `results/phase_e_automated_remediation_20261220T013243Z/phase_e_authorization_report.py` imports local module(s): `safety_policy`.
- `results/phase_e_automated_remediation_20261220T013243Z/phase_e_near_duplicate_policy.py` imports local module(s): `safety_policy`.
- `tests/notebook_test_support.py` imports local module(s): `notebook_source`.
- `tests/test_arastance_modeling_consolidation.py` imports local module(s): `notebook_test_support`.
- `tests/test_e5_adapter_and_report.py` imports local module(s): `e5_adapter`, `user_report`.
- `tests/test_eval_arafacts.py` imports local module(s): `eval_arafacts`.
- `tests/test_haneen_evidence_retrieval.py` imports local module(s): `haneen_phase1_extension`, `notebook_test_support`, `safety_policy`.
- `tests/test_haneen_phase1_extension.py` imports local module(s): `haneen_phase1_extension`.
- `tests/test_haneen_phase1_validation.py` imports local module(s): `haneen_phase1_validation`.
- `tests/test_haneen_retrieval_evaluation.py` imports local module(s): `test_haneen_evidence_retrieval`.
- `tests/test_notebook_refactor.py` imports local module(s): `notebook_test_support`.
- `tests/test_notebook_runtime_integration.py` imports local module(s): `notebook_test_support`.
- `tests/test_notebook_source.py` imports local module(s): `notebook_source`.
- `tests/test_overnight_augmentation_safety.py` imports local module(s): `notebook_source`, `safety_policy`.
- `tests/test_passage_input.py` imports local module(s): `passage_input`.
- `tests/test_safety_policy.py` imports local module(s): `safety_policy`.
- `tests/test_shaza_asr_security.py` imports local module(s): `notebook_source`, `safety_policy`.
- `tests/test_verdict_layer.py` imports local module(s): `verdict_layer`.
- `verdict_layer.py` imports local module(s): `multi_agent_contracts`.
- `verify_notebook_flags.py` imports local module(s): `notebook_source`.

## Static scan caveat

Static import independence does not prevent arbitrary Python execution/introspection in the notebook process. No runtime import tracing was performed.


**Final K/L static-pass update:** the current authoritative notebook contains 230 cells (92 code), SHA-256 `2f3521290fdd3588a8526d64750e379679f69eb4288f70c6f6f1e1629cdbfdee`. The static scan found no notebook-local project imports; broader project-wide notebook-only migration remains partial because nine implementation/security `.py` modules remain.
