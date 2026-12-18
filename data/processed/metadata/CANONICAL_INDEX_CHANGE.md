# Change to the expected fingerprint of `canonical_record_index.jsonl`

Date: 2026-12-18

## What changed

In `modeling_handoff_manifest.json`, the entry
`exports["data/processed/canonical_record_index.jsonl"]` was updated:

| Field | Before | After |
|---|---|---|
| `sha256` | `b765f4357405a79ecce1292c28ae6d911697e9e87d9c69512aea32370b699ac0` | `43fb863937fa266057c9e48a32cd0e843a808f0aaedabef5e8d2d53a9d61d84f` |
| `schema` | included `weak_factual_label` | `weak_factual_label` removed |
| `rows` | 10285 | 10285 (unchanged) |

Nothing else in the manifest changed.

## Why

The index is Git-ignored private data and must be shared outside GitHub. The
copy the team has (received through Telegram) does not match the fingerprint
recorded on 2026-12-08, and nobody could supply the original. The team chose
to accept this copy so the evidence corpus can be built.

Checks made before accepting it:

- 10,285 records (4,063 AraStance + 6,222 AraFacts), no malformed lines.
- All 2,258 records in `data/processed/splits/document_relevance_*.jsonl`
  are present with identical original claim, original document, group and
  project split.
- Differences from the recorded version: no record contains
  `weak_factual_label`, and lines end with CRLF instead of LF.
- No notebook cell or project script reads `weak_factual_label` from this
  file; the manifest's `schema` list is not checked by code.
- No other copy existed on the machine, in Git history, or on either GitHub
  branch (`main`, `Haneenabdelghany-patch-1`), all of which record the old
  fingerprint.

## Consequences

- Anyone who has the original file (`b765f435…`) will now fail the
  fingerprint check if this manifest change is shared with them. Share the
  manifest change only together with this copy of the file, or revert it.
- `reports/haneen_data_readiness_report.json` still lists the old fingerprint.
  It is a historical report and was not edited.
- Results that use the evidence corpus are produced from this copy, not from
  the file recorded on 2026-12-08.

## How to undo

```powershell
git checkout -- data/processed/metadata/modeling_handoff_manifest.json
```
