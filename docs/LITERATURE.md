# Literature check and scoped novelty

Search performed 13 December 2026, emphasizing primary papers; this is a targeted check, not an exhaustive systematic review. Verify publication dates, applicability and additional recent work before submission.

- [Large language models as uncertainty-calibrated optimizers for experimental discovery](https://www.nature.com/articles/s42256-026-01283-z) integrates a language encoder with a Gaussian process and evaluates chemical/material optimization. It directly narrows claims of novelty for combining LLMs, calibration and BO.
- [Can we automate scientific reasoning in closed-loop experiments using large language models?](https://pubs.rsc.org/en/content/articlehtml/2026/dd/d5dd00520e) studies BORA, combining LLM reasoning with BO in closed-loop experiments.
- [Distilling and exploiting quantitative insights from large language models for enhanced Bayesian optimization of chemical reactions](https://pubs.rsc.org/en/content/articlehtml/2026/dd/d6dd00052e) uses LLM-derived preferences in chemical BO and discusses uncertain LLM responses.
- [An automatic end-to-end chemical synthesis development platform powered by large language models](https://www.nature.com/articles/s41467-024-54457-x) demonstrates a chemical hardware workflow with BO and LLM assistance; software simulation here is far less autonomous.
- [Optimization of reaction parameters for the synthesis of natural aroma esters by factorial design](https://pubs.rsc.org/en/content/articlehtml/2024/re/d4re00265b) provides an enzymatic esterification context involving immobilized lipase; it is not the chemical synthetic simulator or a dataset used here.

A defensible *candidate contribution* is the measured effect of this explicit task-calibrated prediction-width and training-distance gate with fallback to matched-budget BO, compared with its ungated SFT counterpart, on independently grouped esterification tasks. Existing work may overlap even with this combination; establishing publishable novelty requires a broader systematic review and actual evidence on suitable independent data. It is also possible that the gate has no benefit.
