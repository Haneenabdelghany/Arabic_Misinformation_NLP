# E5 Dual-Track Architecture

```text
Claim
  -> input/preprocessing/analysis
  -> explicit retrieval track
       frozen_e5_baseline
       finetuned_e5_improvement
  -> identical E5 retrieval interface
  -> ranked passage with provenance
  -> context-aware verdict
  -> Supervisor
  -> report with model track metadata
```

## Track contracts

The frozen track uses the pretrained E5 initialization with frozen parameters. The fine-tuned track, if authorized and available, uses a separately identified checkpoint initialized from the same pretrained model. Both share query/passage prefixes and ranking contracts.

TF-IDF remains a legitimate separate lexical baseline and is not described as E5.
