# Agent Supervisor E5 Wiring

The intended source path is:

`User Input → Input Validation → ASR/Audio Routing → Preprocessing → Haneen Analysis → E5 Retrieval → Verdict → Supervisor → Report`

## Source status

- Shaza input handoff remains the input boundary.
- Jana remains responsible for retrieval and provenance.
- Haneen analysis remains separate from E5 representation.
- The verdict layer preserves `SUPPORTED`, `REFUTED`, `MISLEADING_CONTEXT`, and `INSUFFICIENT_EVIDENCE`.
- The Supervisor currently routes the runtime default through TF-IDF. E5 is not silently substituted.
- Component failures must produce failed/unavailable status. This implementation does not synthesize successful evidence.

## Real runtime condition

Full E5 wiring requires a separate authorization grant, a pinned model revision, resolved weights, and permitted runtime data. None is present.
