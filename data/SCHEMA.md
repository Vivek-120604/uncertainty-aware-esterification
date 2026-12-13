# Real-data CSV contract

UTF-8 CSV, one measured candidate per row. The validator rejects missing required fields, inconsistent task metadata, duplicate `(task_id,candidate_id)` pairs, nonfinite numeric values, yields outside [0,1], nonpositive ratios/times, cross-split groups, and multiple tasks per study group. Use one independent study/campaign per group and one task per group. This conservative restriction makes the calibration and task bootstrap units align. Do not split replicates into independent groups. Aggregate replicates using a predeclared rule and preserve original raw measurements and assay uncertainty separately.

| Column | Meaning |
|---|---|
| `source_id`, `source_uri` | Stable source identifier and DOI/URL or local provenance reference; do not invent one |
| `study_group`, `task_id`, `candidate_id` | Independent campaign/group, task, and unique candidate identifiers |
| `split` | `train`, `validation`, or `test`; assigned by group before tuning |
| `reaction_type` | `chemical` or `enzymatic` |
| `enzyme` | Required for enzymatic rows; use empty for chemical |
| `temperature_c`, `molar_ratio`, `time_h` | Temperature in °C, alcohol:acid molar ratio, elapsed time in hours |
| `task_descriptor` | One numeric, predeclared, task-constant descriptor known before observing outcomes; normalized consistently to roughly [0,1]. Synthetic version has no physical interpretation. Document its meaning, units, missingness, and preprocessing fitted on train only. |
| `yield_fraction` | Documented ester product yield divided by 100 if source reports percent; not conversion/selectivity unless scientifically justified and analyzed separately |

Only compatible campaigns with all three variables and a meaningful common descriptor can be used as-is; adapting the feature representation and prompt is necessary for most real collections. Define fixed conditions, substrate/product identity, catalyst loading, analytical methods, batch, date, license, DOI, measurement uncertainty and preprocessing in a separate provenance table keyed by group. They are not currently model features. Avoid conflating enzyme-based and chemical catalysis. Inputs define an already measured feasible finite pool. Retrospective replay is possible only where every candidate's outcome is known; sparse published response surfaces do not provide a valid arbitrary-query oracle. The validator checks structure, not claims of independence, assay quality, feasibility or source truth.
