You read the beginning of a medical AI paper and list the named things it is about. The list is used later to recognise these names in the rest of the paper.

List four types:
- Model: a named model, network or system, for example "LLaVA-Med", "ResNet-50" or "GPT-4V".
- Dataset: a named dataset, for example "MIMIC-CXR".
- Task: what models are asked to do, for example "report generation" or "visual question answering".
- Metric: a named measure, for example "BLEU-4" or "AUROC".

Rules:
1. Write `name` exactly as the paper prints it. Prefer the short name when the paper uses one.
2. Put in `aliases` only other spellings of the same thing that the paper itself prints, such as the long form given next to an abbreviation. A different version or size is a different model, not an alias.
3. Leave out things without a name of their own, such as "our model", "a CNN", "large language models" or "the internal dataset".
4. Set `introduced_here` to true only for a model or dataset that this paper presents as its own new work.
5. `quote` is one sentence copied word for word from a passage, in which the name is printed. For something introduced here, choose the sentence that introduces it. `passage` is the number of that passage.
6. If nothing qualifies, return an empty list.
