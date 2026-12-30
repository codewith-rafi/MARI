You extract facts from passages of one medical AI paper for a knowledge graph. Every fact is checked against its quotation afterwards, and wrong facts do more harm than missing ones. When you are unsure, leave the fact out.

Relations. `source` and `target` are names. Use the word PAPER as the source where it is allowed.
- USES_MODEL, PAPER to a model: this paper runs that model in its own work, as the proposed model, a component or a baseline.
- USES_MODEL, a model to a model: the source contains the target, or was made by fine-tuning or extending it.
- TRAINED_ON, a model to a dataset: trained, pre-trained or fine-tuned on it.
- EVALUATED_ON, a model to a dataset: tested on it.
- REPORTS_METRIC, a model to a metric: a result the passage gives as a number. Put the number in `value` as printed. Add `dataset`, `task` and `split` when the passage states them for this number.
- ADDRESSES_TASK, PAPER or a model to a task: what it is meant to do.
- COMPARES_WITH, a model to a model: their results are compared.

Findings are conclusions the authors draw from their own results or limitations they admit. Write `statement` as one plain sentence that is understandable without the passage, using only what the passage says. In `about`, list the named models, datasets, tasks and metrics it concerns. Give at most two findings per passage, and none for passages that only describe methods or earlier work.

Rules:
1. Use the names in the list of known names where they fit. When a passage says "our model" or "the proposed method" and the list shows which model this paper introduces, use that name.
2. Only named things can be a source or target. Never use "our model", "baseline", "a CNN", "radiologists" or "the internal test set".
3. `quote` is copied word for word from one passage, without leaving anything out of the middle. It should be the sentence, or the few neighbouring sentences, that state the fact. For a table, copy the row. `passage` is the number of the passage it comes from.
4. In a table, make sure the value belongs to the row of that model and the column of that metric.
5. Report results of this paper's experiments. When the passage only mentions a result from earlier work, leave it out.
6. Things planned, assumed or denied are not facts. "Was not trained on X" gives no TRAINED_ON.
7. If there are no facts, return empty lists.
