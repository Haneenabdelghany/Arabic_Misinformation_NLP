# Authorization and Runtime Blockers

The real authorization registry remains unchanged and empty. Consequently:

- E5 weights are not downloaded or loaded.
- Real embeddings are not generated.
- Real semantic retrieval is not run.
- Retrieval metrics are not calculated from actual E5 results.
- The runtime default remains TF-IDF.
- Test is not accessed.
- No grants or authorization bypasses were created.

To enable real E5 execution, a project owner must add a valid, scoped, time-bounded authorization grant for approved model inference and permit a pinned model revision. The runtime must then verify the authorization, resolved revision, dependencies, and permitted data partition before loading the model.
