# Prediction method

ProtLoom transfers experimentally supported Gene Ontology terms from two
sets of reference proteins. Each query uses one [snapshot](runbook.md) and
one [configuration](../configs/method.toml). An aspect-specific multilayer
perceptron (MLP) reranks supported terms only when the query has no
visible terms in that aspect.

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
identities before reuse. The transform uses no term-specific targets.

Search the 128 closest transformed vectors by cosine similarity. Keep
positive matches and use weights $\exp((s_i-\max_j s_j)/0.125)$. If fewer
than two references remain or no transformed similarity is positive, use
an untransformed search across the snapshot and retain eligible matches. Terms in other aspects alone do not
activate a second vote.

### Known terms in the requested aspect

For partial knowledge (PK), retain two sources of evidence.

- **Sequence.** Search a cached index of the original ProtT5 vectors for
  proteins annotated in this aspect. Exclude the query and identical
  sequences before selecting the 128 nearest matches. Keep positive
  cosines $s_i$ and weight
  each by $\exp((s_i-\max_j s_j)/0.04)$.
- **Annotations.** Compare the query’s visible terms with each reference
  protein’s propagated annotations across all three aspects. Use the
  [simGIC](https://doi.org/10.1186/1471-2105-9-S5-S4) similarity to
  select the 128 highest positive matches. For sets $Q$ and $R_i$,
  the similarity $s_i$ is
  $\sum_{u\in Q\cap R_i} I(u) / \sum_{u\in Q\cup R_i} I(u)$.
  We set $w_i=s_i^4$ before normalizing. A similarity of 0.6
  therefore carries 16 times the weight of 0.3. This suppresses weak
  overlaps without dropping supported candidates. Displayed similarities
  remain the original simGIC values.
  Here $I(u)=\log_2((N+1)/(n_u+1))$, where $N$ counts annotated proteins
  in the aspect of $u$ and $n_u$ counts those carrying $u$. Both counts
  exclude query matches. Terms absent from the reference vocabulary are
  omitted. A zero denominator gives zero overlap.

## Transfer support

Let $A$ contain the channels with positive total weight for a given query
and GO aspect. The score for a term in the union of their labels is

$$
T(q,t) = \frac{1}{|A|} \sum_{a \in A} V_a(q,t).
$$

Adding the first assumption in an unannotated aspect switches that aspect
to the two-source rule and disables neural reranking there. A change in
rank can reflect different sequence neighbors, annotation support and
the change in scoring rule.

A channel that supports other terms but has no vote for $t$ contributes
zero. If a channel has no eligible matches it drops out of the entire
transfer calculation. Without visible annotations the sequence vote determines transfer.
If neither channel supplies eligible terms, the engine returns
`no_candidates`.

The engine discards roots, known terms, terms that imply an explicit
negative assertion and terms incompatible with the query taxon when
constraints are available. A term needs at least one eligible reference
positive. The response reports the two votes as `neighbor_score` and
`annotation_score`. A missing channel is null. The same reference protein
can support both votes.

## Training and model selection

Each aspect has its own training set of reference rows with experimental
annotations in that aspect. The targets are propagated multi-label
indicators. Only terms observed in the training rows enter the output
vocabulary. We standardize the ProtT5 coordinates using those rows and fit
a 512-unit hidden layer with layer normalization, ReLU and 30% dropout.
The output layer starts with biases based on smoothed term frequencies.
We minimize binary cross-entropy with logits for 20 epochs using AdamW,
a learning rate of 0.001, batches of 256 and seed 0.

For each aspect, we fit one full model and five additional models.
The integer SHA-256 digest of the normalized amino acid sequence modulo
five assigns the same fold to every exact copy. Model `BP-2`, for example,
excludes fold 2 from its training labels, vocabulary and standardization
statistics. When a network is needed and a matching sequence
contributed training labels in fold 2 for BP, ProtLoom uses that model.
It uses `BP-full` when none of the excluded rows contributed BP labels.
Assumptions can change whether the network runs. They never
change the weights or the assignment of a sequence to a fold.
Related nonidentical sequences can remain in training.

## Final ranking

Let $p(q,t)$ be the sigmoid output and $D(t)$ the set containing $t$ and
its descendants under the same GO relations used for label propagation.
If the aspect has visible terms, the final score is $S(q,t)=T(q,t)$.
Otherwise, we compute

$$
M(q,t) = \max_{u \in D(t)} p(q,u), \qquad
S(q,t) = 0.25\,T(q,t) + 0.75\,M(q,t).
$$

The engine computes the maximum over the model vocabulary before
restricting the ranking to supported terms. If the model has no output
for an eligible term, `mlp_score` is null and its contribution is zero.
A missing or incompatible model bundle makes prediction unavailable.
Scores are uncalibrated. The engine sorts by decreasing score, breaks
ties by GO identifier and then applies the requested limit.

The response includes `transfer_score` and the final `score`. If the
network runs, `mlp_head` identifies the model and `raw_score` uses
the direct neural output before propagation. When the network is
skipped, `mlp_head` and `mlp_score` are null.
The evidence panel lists up to three supporting proteins per channel
and the evidence codes for their annotations. These proteins document
the transfer vote. They cannot explain the network's internal features.

## Evaluation and scope

The [evaluation](../benchmarks) compares the frozen service weights with
the MLP and transfer components, ProteInfer and DIAMOND. The public worker
uses stored vectors and NumPy inference on CPU.

The reference may lack annotations for a valid function. Shared domains,
prior curation and differences in study intensity affect retrieval.
See [data provenance](provenance.md) for model and reference sources.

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
