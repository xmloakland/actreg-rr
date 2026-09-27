# ActReg — Registered Report (Stage 1)

Follow-on study to the exploratory ActReg paper. Where that paper asked *whether*
the two control surfaces combine and *whether* the activation regularizer acts as
a correctness anchor, this one is the pre-registered confirmatory test of the
claims that came out of it underpowered or model-conditional.

**Status:** Stage-1 protocol. No confirmatory data collected.
**Target venue:** Empirical Software Engineering (EMSE), Registered Reports track.
**Fallback:** IEEE TSE, as a pre-registered study without the two-stage mechanics
(the protocol sections are venue-portable).

## Layout

```
paper/      main.tex, refs.bib, main.pdf   the Stage-1 report (13 pp.)
protocol/   PREREG_CONFIRMATORY.md          frozen pre-registration: H1-H5,
                                            statistics, exclusion and deviation rules
            AMENDMENT_A1.md                 formal amendment to the above
            PROTOCOL_P3_activation_regularized_ft.md   the experimental protocol
```

The harness, corpora and exploratory results live in the companion repository for
paper 1; this repository holds the protocol and the report. The confirmatory
harness will be added here as the study runs.

## What this study tests

The exploratory paper left six threats on the table. The ones that drive this
design:

1. **The decisive contrast was underpowered.** ActReg + directive prompt against
   the directive prompt alone. On eight independent training runs it now reaches
   +0.12 joint-win (p=.004), but that was established after the exploratory phase
   and on the study model only; the confirmatory test fixes the sample size in
   advance.
2. **The anchor is model-conditional.** It is strong on Qwen, attenuated on
   StarCoder2, absent on Granite - and the exploratory design cannot separate
   architecture, base-model headroom, and untuned transplanted hyperparameters.
   Per-model calibration is part of this protocol.
3. **The construct is one metric deep.** LCOM4 alone, with a demonstrated gaming
   surface.
4. **The agentic baselines are weak**, and the trajectory harness is a minimal
   reviewer loop rather than an agent stack.

## Note for the next editing pass

The report's abstract still quotes the exploratory paper's three-run figures
(pass 0.80 / 0.08 / 0.40). Those cells are now 0.73 / 0.23 / 0.47 on eight runs.
The numbers must be reconciled before submission, and the accompanying sentence
about significance reworded, since the prompt-only contrast is no longer
non-significant.
