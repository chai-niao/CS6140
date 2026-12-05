# Manual audit of error samples: Model B seed 1 (summary)

Each sampled error of the four weakest pairs was judged with LLM assistance (Claude) and is to be spot-checked by the team. Only the tags of the scored word and of the next word decide the switch label, so only those two were judged.

* yes: a plain tagging error decides the label (for example a romanized Hindi function word tagged English).
* name: the label depends on a proper noun (person, place, product), whose language is arbitrary.
* unsure: language-neutral token (for example haha).
* no: the tags are right; the error is the model's.

| pair | error | yes | name | unsure | no |
|---|---|---|---|---|---|
| Filipino | missed switch | 0 | 4 | 1 | 20 |
| Filipino | false alarm | 2 | 2 | 0 | 21 |
| Cantonese | missed switch | 0 | 1 | 0 | 24 |
| Cantonese | false alarm | 0 | 0 | 0 | 25 |
| Malay | missed switch | 2 | 7 | 0 | 16 |
| Malay | false alarm | 3 | 2 | 0 | 20 |
| Hindi | missed switch | 2 | 7 | 0 | 16 |
| Hindi | false alarm | 7 | 1 | 0 | 17 |
| **all** | | **16** | **24** | **1** | **159** |


The sampled errors themselves (`samples_model_b_seed_1.md`, `manual_audit_model_b_seed_1.md`) quote conversations of the gated SwitchLingua data and are not committed. They are recreated with `error_analysis.py`; the judgments are listed below by kind.

* Plain tagging errors: romanized Hindi function words tagged English (ko, ki, ke, pe, aa), English words tagged as the other language (okay, RAM, CFO, semis, throwback, projects), a Malay word tagged English (tambahnya), a name split across languages (Bruno / Fernandes).
* Proper nouns: Windows, Tesla, Google, Netflix, Mia Khalifa, Gandhi Maidan, HONOR Pad, iQOO Neo10 and others.
* Cantonese: no tagging errors; many misses are English acronyms inside a Cantonese clause (AI, IQ, NSA, KOL, NASA).
