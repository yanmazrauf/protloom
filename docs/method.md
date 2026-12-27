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
the query accession and all exact sequence matches from the reference set before fitting the embedding transformation,
selecting neighbors or computing information content.

## Evidence weights

Let $y_{it}$ indicate whether protein $i$ carries term $t$ after propagation.
Each transfer channel returns the fraction of its weight that supports $t$.

$$
V(q,t) = \frac{\sum_i w_i y_{it}}{\sum_i w_i}
$$

Both channels exclude the query and exact sequence matches. They use only
proteins with experimental annotations in the requested aspect.

### No known terms in the requested aspect

We use this rule both for a protein with no experimental annotations (NK)
and for a protein annotated only in other aspects (LK). Restrict the
reference to proteins with positive experimental evidence in this aspect.
Let $\mu$ and $C$ be the mean and population covariance of their normalized
ProtT5 vectors. Compute the Cholesky factor $L$ and the transformed vector

$$
LL^\top=C+0.0004 I, \qquad
z(x)=\frac{L^{-1}(x-\mu)}{\lVert L^{-1}(x-\mu)\rVert_2}.
$$

This [regularized whitening transform](https://ideas.repec.org/a/taf/amstat/v72y2018i4p309-314.html)
reduces the influence of high-variance directions. Regularization limits
amplification of directions with little variance. The worker caches the
transform and search index for each aspect and checks the eligible row
identities before reuse. No GO term is fitted as an output class.

Search the 128 closest transformed vectors by cosine similarity. Keep
positive matches and use weights $\exp((s_i-\max_j s_j)/0.125)$. If fewer
than two references remain or no transformed similarity is positive, use
the original sequence search below. Terms in other aspects alone do not
activate a second vote.

### Known terms in the requested aspect

For partial knowledge (PK), retain two sources of evidence.

- **Sequence.** Among the 128 nearest original ProtT5 vectors, retain
  positive cosines $s_i$ with evidence in the requested aspect and weight
  each by $\exp((s_i-\max_j s_j)/0.04)$.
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

Adding the first assumption in an unannotated aspect switches that aspect
to the two-source rule. A change in rank can reflect both a different set
of sequence neighbors and new annotation support.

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

The [retrieval study](../benchmarks/transfer) compares both knowledge
settings against a supervised MLP. The [earlier comparison](../benchmarks/ablation) measures the cost and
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
