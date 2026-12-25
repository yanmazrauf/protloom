# Prediction method

ProtLoom transfers experimentally supported Gene Ontology terms from two
sets of reference proteins. Each query uses one [snapshot](runbook.md) and
one [configuration](../configs/method.toml). Scoring requires neither
target-specific training nor a tabular classifier.

## Evidence available at prediction time

The engine resolves a protein to a normalized ProtT5 embedding. It reuses
the stored vector for an exact sequence match. Local installations can
encode a new sequence after validating their encoder against the snapshot.

Visible terms include eligible experimental annotations and accepted user
assumptions. The latter are marked separately in the response. The engine
closes each set under GO `is_a` and `part_of` and removes roots. It excludes
the query accession and all exact sequence matches from both neighbor sets
and from the information content calculation.

## Evidence weights

Let $y_{it}$ indicate whether protein $i$ carries term $t$ after propagation.
Each transfer channel returns the fraction of its weight that supports $t$.

$$
V(q,t) = \frac{\sum_i w_i y_{it}}{\sum_i w_i}
$$

Both channels exclude the query and exact sequence matches. They use only
proteins with experimental annotations in the requested aspect.

- **Sequence.** Among the 128 nearest ProtT5 vectors, retain positive cosines
  $s_i$ and weight each eligible protein by $\exp((s_i-\max_j s_j)/0.04)$.
  Subtracting the maximum keeps the exponent bounded. The temperature
  concentrates weight on close matches while allowing a wider pool of terms.
- **Annotations.** Compare the query’s visible terms with each reference
  protein’s propagated annotations across all three aspects. Use the
  [simGIC](https://doi.org/10.1186/1471-2105-9-S5-S4) similarity as the
  weight for up to 128 proteins with the highest positive overlap.
  For sets $Q$ and $R_i$ the weight is
  $\sum_{u\in Q\cap R_i} I(u) / \sum_{u\in Q\cup R_i} I(u)$.
  Here $I(u)=\log_2((N+1)/(n_u+1))$, where $N$ counts annotated proteins
  in the aspect of $u$ and $n_u$ counts those carrying $u$. Both counts
  exclude query matches. Terms absent from the reference vocabulary are
  omitted. A zero denominator gives zero overlap.

## Final ranking

Let $A$ contain the channels with positive total weight for a given query
and GO aspect. The score for a term in the union of their labels is

$$
S(q,t) = \frac{1}{|A|} \sum_{a \in A} V_a(q,t).
$$

A channel that supports other terms but has no vote for $t$ contributes
zero. If a channel has no eligible matches it drops out of the entire
ranking. With no visible annotations, only sequence similarity contributes.
If neither channel supplies eligible terms, the engine returns
`no_candidates`.

The engine discards roots, known terms, terms that imply an explicit
negative assertion and terms incompatible with the query taxon when
constraints are available. A term needs at least one eligible reference
positive. Scores descend with ties resolved by GO identifier. The response
includes `neighbor_score` for sequence support and `annotation_score` for
shared annotations. A missing channel is null. The two channels can share
proteins. Their mean is uncalibrated.

For example, sequence support of 0.6 and annotation support of 0.2 give
a score of 0.4. With no annotation matches the same sequence evidence
gives 0.6. The evidence panel lists up to three supporting proteins per
channel and the evidence codes of annotations that entail the term.

## Evaluation and scope

The [paired comparison](../benchmarks/ablation) measures the cost and
accuracy of adding TabICLv2. The archived classifier, example selection,
feature construction and optional evidence experiments remain available
to research callers. The default engine skips training example selection,
model fitting and classifier inference. The public worker uses stored
vectors and requires no GPU.

The reference may lack annotations for a valid function. Shared domains,
prior curation and differences in study intensity affect retrieval.
The [evaluation guide](evaluation.md) separates results by initial annotation
status and identifies prior studies. See [data provenance](provenance.md)
for model and reference sources.

## Implementation boundaries

- **Taxon checks.** During snapshot preparation, place the pinned GO
  constraints, taxon groupings and NCBI `nodes.dmp` and `merged.dmp` files
  beside `go-basic.obo`. Map each filename in `taxonomy-sources.json` to
  its HTTPS URL, release date and SHA-256 digest. The GO releases must
  agree with the ontology. If the archive date differs from the OBO version,
  provide `ontology_sha256` from the archive for both GO sources. Cutoffs
  exclude later tables. Incomplete lineages give unknown compatibility.
- **Sequence coverage.** The public endpoint uses stored vectors only.
  Local deployments can accept the full sequence of an unresolved isoform.
- **Live records.** QuickGO records displayed by the service can change.
  The benchmark uses frozen annotations with external lookups disabled.
