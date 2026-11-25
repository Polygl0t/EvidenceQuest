# Task Hardness Rules

Twelve rules for weaving tasks that a model **cannot** answer from memory.

These rules lower the odds of a leak; they cannot rule it out. Why that is, and the measure-remove-rebuild loop we rely on instead, is documented in both[`parametric-knowledge-and-task-hardness.md`](parametric-knowledge-and-task-hardness.md) and [`closed-book-analysis.md`](closed-book-analysis.md).

---

## 1. Assume the headline fact is already in the weights

Anything a person could pick up from a documentary, a school textbook or the first paragraph of Wikipedia is parametric knowledge. The hinge of the task must live in a table, a footnote, an annex or an administrative act.

> ✗ `Quantos anos separam a fundação do Banco do Brasil da criação da Petrobras?` → both years are free recall.

## 2. Never state a value the answer depends on

A number written in the prompt must be decorative. If the model can read one operand, only one hop is left.

> ✗ `…a fundação da Natura, criada em 1969 em São Paulo, da fundação de O Boticário?` The prompt hands over 1969; only 1977 had to be recalled.

Identifiers count as values. An arXiv id is `YYMM.NNNN`, a DOI embeds the registrant and year, an IBGE aggregate code embeds the table and period, a CNPJ embeds the head office state — quoting one hands over part of the answer.

> ✗ `Quantos anos separam a submissão de arXiv:1512.03385 da de arXiv:2304.02643?` The ids give 2015 and 2023; no tool is needed.
## 3. Never name the entity the model has to identify

Prefer describing an entity by its attributes so the first hop is a real lookup and not a name match.

> ✗ `…a WEG, criada em Jaraguá do Sul (SC)…` — the municipality is given.
>
> ✓ `…a fabricante catarinense de motores elétricos fundada em 1961, que começou como Eletromotores Jaraguá…` — the name must be recovered first.

## 4. Prefer entity identification over value lookup

`FILTER-AND-INTERSECT` ("which municipality satisfies A, B and C?") forces enumeration and checking. `EXTRACT-OBSCURE-FACT` on an already-named entity ("what is the population of X?") degenerates into recall as soon as X is famous — or into a coin flip.

## 5. Treat census tables as famous, area included

Municipal **Censo 2022 totals are memorised**, including for mid-size cities (Parintins, Vila Velha, Itabuna, Niterói, Maceió were all produced closed-book). The same is true of the **Censo 2010**, which was the reference census for a decade: in the batch-3 probe, every single closed-book solve (4 of 50) targeted a 2010 figure — Formosa do Rio Preto, Monteiro, Santana do Riacho and Assaré were all recalled exactly.

**Area is also not a super safe alternative.** Area is stable over time and repeated in every Wikipedia infobox, so it is a more memorable than a census count, not less. Density and urbanisation rate are no escape either: both are ratios of census fields and inherit whatever the model recalls of their numerator and denominator. Area can be better used as an **identifier** — "the municipality with the largest area in the state" than as an operand.

> ✓ `Qual era o valor adicionado bruto a preços correntes da indústria em 2021 do município com maior área territorial do Acre, segundo o PIB dos Municípios do IBGE?`
> ✗ `…qual era a população residente no Censo Demográfico de 2010 desse município?`
> ✗ `…qual é a área territorial desse município?`

## 6. Retire the "year gap between two famous companies" shape

The founding years of Banco do Brasil (1808), Petrobras (1953), Vale (1942), WEG (1961), Globo (1925), Natura (1969), O Boticário (1977), Tramontina (1911), Havaianas (1962), Garoto (1929) and Cacau Show (1988) are all memorised. The
whole family is a parametric quiz regardless of how the arithmetic is arranged.

## 7. Retire the famous-paper bibliometrics

Author counts, author lists, submission years and categories of `1706.03762` (Attention), `1512.03385` (ResNet), `2103.00020` (CLIP), `2006.11239` (DDPM), `1406.2661` (GAN), `2212.04356` (Whisper) are memorised. If you use arXiv, pick mid-tail works and ask for a field that is *not* in the abstract: an affiliation, a dataset size, a table value, the journal of record or the DOI's registration metadata.

## 8. Ban textbook constants and world records as hinges

Speed of light, the astronomical unit, absolute zero, number of UN members, EU membership, capitals of states, UNESCO World Heritage counts, Burj Khalifa (828 m), the Eiffel Tower (330 m), Everest, the Amazon. If a comparison is built only from such numbers, closed-book works. When two famous objects must appear, the *difference* has to come from two obscure facts about them.

## 9. Make every expression depend on ≥ 2 retrieved values

Perturbation test: incrementing any operand must change the result. Reject cancelling sub-expressions (`y - y`) and expressions dominated by a constant (`y * 32`), which let the model skip a hop.

## 10. Make every hop individually non-obvious, and the chain non-memorable

Multi-hop is not automatically hard: if the model knows all the hops, the chain collapses into one recall. Join facts from **different domains** (a poet's birthplace → a 1991 census figure; a patent's inventor → a municipal budget) so the pair is not co-stored. Assert machine-checkably that every sample has `hops >= 2` and at least two `sources`.

## 11. Reach for low-republication sources

The fewer places a fact is repeated, the less likely it is in the weights and the less likely a single page answers the question: Diário Oficial, municipal legislation, private archives, thesis repositories, patent families, historical statistical yearbooks — and, for bibliometrics, the minor Crossref/DataCite fields rather than the title and author list.

## 12. Probe before shipping, and never repeat a shape

Run the closed-book probe: the sample must **fail** with the tools disabled and **succeed** with them. Then check the *shape*, not just the topic: two samples that share an expression skeleton (or the same hinge pattern) let a model that solved one generalise to the other. Keep expressions distinct dataset-wide.

---

## Checklist for a new batch

- [ ] Every sample has ≥ 2 hops and ≥ 2 `sources`.
- [ ] No prompt states a value the answer depends on.
- [ ] No prompt names the entity the answer requires identifying.
- [ ] No hinge is a household-name entity, a headline census total (population or
      area), a famous-paper bibliometric, a textbook constant or a world record.
- [ ] Every expression depends on ≥ 2 retrieved values (perturbation test).
- [ ] The closed-book probe fails for **every** sample.
- [ ] Expressions are unique dataset-wide.
