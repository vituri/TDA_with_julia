# Reader-focused review and revision

Reviewed on November 6, 2026. Scope: every page in the configured book, including the nine paper reproductions. The review assumes the audience declared in the introduction: readers comfortable with basic sets, functions, vectors, matrices, means, and Julia arrays, with no previous topology course. The references page was checked as supporting material; its entries did not require an instructional rewrite.

## Overall assessment

The book already had enough substantial computational examples for an introductory TDA text. Its strongest teaching devices were the running square, explicit boundary matrices, worked exercises, sensitivity analyses, and applications that discuss unsuccessful results. The principal weakness was the uneven amount of explanation between those examples. A reader could run the code while still lacking the vocabulary needed to explain the output.

The ordering was sound at the level of parts, but not consistently at the level of concepts. Metric spaces appeared before the distance axioms; the Čech discussion assumed covers, nerves, contractibility, and homotopy type; the homology discussion relied on several unstated linear-algebra operations; Mapper assumed level sets and pullbacks. The reproduction chapters introduced larger jumps into cohomology, statistical calibration, genomics, and kernel learning.

The revision keeps the overall chapter sequence and makes these dependencies explicit where they arise. It adds short hand calculations rather than more large datasets. The purpose is to let a reader predict a result, trace its construction, and explain its limits before examining another plot.

## Answers to the review questions

**Is it didactic enough?** The original core was useful for a mathematically prepared reader, but the advertised beginner route needed more bridges. The revised route states prerequisites, explains notation, distinguishes previews from formal definitions, and gives direct links back to the required example. Technical category-theory notation was removed from the introductory topology motivation because it added prerequisites without helping that chapter's task.

**Are there enough examples and explanations?** There were many runnable examples, but fewer small examples connecting a definition to an operation. The revision adds explicit inverse-image calculations, a finite-field quotient, density arithmetic, one k-means iteration, DBSCAN core/border assignments, linkage calculations, Mapper membership tables, a Ball Mapper counterexample, two-bar vectorizations, literal delay windows, a residual projection, cocycle smoothing, and a one-bar kernel calculation. These complement the existing figures and computations.

**Are terms introduced in the right order?** The major dependencies are now explained before their consequential use: metric spaces before the discrete-cloud argument, homotopy before the nerve conclusion, covers and nerves before Čech and Mapper, linear-algebra operations before homology quotients, peak lifetimes before the ToMATo threshold experiment, and cochains and kernels before the advanced reproduction calculations. The opening chapter still previews later topics in plain language and links to their formal treatment; a motivating preview is distinguished from assuming an unexplained prerequisite.

## Chapter-by-chapter findings and changes

| Page | Reader difficulty | Revision |
|---|---|---|
| Preface | Mathematics advice could discourage readers; execution expectations were implicit | Replaced the admonition with an example-first reading approach and linked session/setup guidance |
| Introduction | Dense terminology, ambiguous computational shortcut, no notation reference | Added a reading-route table, notation with examples, a guided quick start, and Julia block/session conventions |
| Topology | Metric arguments and algebraic functor notation arrived without prerequisites | Defined metric balls and isometries; introduced homotopy and contractibility; added open-set and inverse-image examples; simplified the invariant motivation |
| Simplicial complexes | Graph vocabulary, convex hulls, and nerve-theorem terminology were assumed | Defined graph terms and convex combinations; derived graph cycle rank; defined covers, nerves, and 1-skeletons; contrasted Rips and Čech on an equilateral triangle |
| Homology | Readers could manipulate symbols without understanding the quotient or dimension | Added coefficient arithmetic, chain-coordinate examples, kernel/image/rank reminders, a two-element one-dimensional homology example, rank–nullity, and an explanation of H₀ |
| Point clouds | Matrix orientation and geometric dimension were easy to confuse | Added a literal coordinate matrix and corresponding distance matrix; distinguished ambient and intrinsic dimensions; defined features, bandwidth, modes, and data splits; calculated a density score with duplicate observations |
| Clustering | Algorithm descriptions lacked a sufficiently small calculation | Added one k-means iteration, DBSCAN core/border/noise assignments, and numerical single/complete/average linkage values; tightened the partition definition |
| Persistence | Lower-star modeling, interval decomposition, norms, and stability terminology could be opaque | Added an edge-valued sublevel example, direct-sum/isomorphism explanations, matching-cost arithmetic, tameness context, and the two directed parts of Hausdorff distance |
| Computing persistence | New filtrations and vectorizations were explained too compactly | Added geometric definitions for Alpha and cubical inputs, the meaning of binomial simplex counts and circumdiameters, a worked two-bar Betti/landscape table, and exact diagram-to-empty distances |
| Uncertainty | Statistical terminology was assumed despite the introductory audience | Defined the population, statistic, null, p-value, quantile, bootstrap, and confidence-set vocabulary; displayed the Monte Carlo formula and a numerical interpretation |
| ToMATo | The threshold was used before its peak-lifetime explanation | Moved the five-vertex lifetime and tie discussion ahead of the zero-threshold experiment; defined the saddle and distinguished density-superlevel H₀ from distance persistence |
| Classical Mapper | Level sets, lenses, pullbacks, and nerve terminology arrived quickly | Added a sphere-height Reeb example, a complete four-observation Mapper calculation, and definitions of coverage, multiplicity, and cycle rank |
| Ball Mapper | Repeated the full Rips definition while leaving its own membership rule abstract | Replaced that repetition with the landmark question and a three-observation example distinguishing witnessed overlap from ambient ball overlap |
| General Mapper | The abstraction depended heavily on recognizing API objects | Added a small refinement example, defined pullback and two-coordinate product covers, and named Jaccard similarity |
| ToMATo application | Readers needed help interpreting evaluation tables independently of label numbers | Added a prerequisite bridge and explained contingency rows, columns, splits, merges, and invariance to cluster-label renaming |
| Digits | Long feature and model blocks mixed topological and learning concepts | Added a pipeline map, distinguished digit pixels from persistence-image pixels, worked through a masked 3×3 grid, and explained classifier layers, one-hot labels, loss, batches, epochs, and accuracy |
| Time series | A delay formula did not show how array entries become points; theorem vocabulary was assumed | Added literal six-measurement windows, physical time units, embedding/manifold definitions, Gaussian white-noise meaning, rational independence, and short definitions of parameter diagnostics |
| Shapes | Heatmap axes and the meaning of geometric similarity could be misread | Added prerequisites, an explicit size-normalization choice, between-cloud matrix interpretation, and single-point/empty-diagram comparisons |
| Reproduction part introduction | Readers had to navigate acquisition and audit detail before understanding the scientific route | Added a prerequisite map, defined provenance/checksums, separated reading from rerunning, and clarified book versus workspace starting directories |
| Reaven–Miller Mapper | Overlap and flare comparisons needed concrete interpretation | Added branch vocabulary, a numerical four-interval overlap calculation, and a worked question distinguishing graph branching from membership recovery |
| Lum expression data | Biological assay and rank-filter vocabulary was unexplained | Defined probe sets, expression, ESR1 versus clinical ER status, log intensities, maximal-distance centrality, and equalization; added a four-patient outcome-cover example and an interpretation exercise |
| Chazal twin spirals | Density estimators and audit terms were easy to conflate | Added an RMS-neighbor versus maximum-neighbor calculation, defined union–find/root terminology, and added a question about count agreement versus assignment agreement |
| Perea–Harer signals | Coefficient effects appeared as a surprising software setting | Defined harmonic and finite-field arithmetic, explained the Möbius boundary relation, introduced the Gram/eigenvalue check, and added a theorem-hypothesis exercise |
| Stability reproduction | A successful numerical bound could be confused with equality or a fixed feature count | Explained fixed-domain comparison and slack numerically, linked the cubical prerequisite, and added a diagonal-matching exercise |
| Fasy confidence sets | Population targets, radii, sample counts, and asymptotic notation required more background | Added confidence-set geometry, a lifetime-versus-radius calculation, support versus smoothed-density targets, separate n/b/replicate roles, and an exercise interpreting a conservative decision |
| Nicolau healthy-state model | Assay joins and projection terminology obscured the actual construction | Defined identifiers, imputation, least squares, SVD, and orthonormal directions; added a two-coordinate projection; explained the Wold diagnostic and distinct patient/node counts |
| Circular coordinates | Cohomology was a major new prerequisite absent from the core | Added cochains, coboundaries, cocycles, the H¹ quotient, a three-edge example, exact smoothing potentials, winding and anchors; explained integer lifting, RMSE, entropy, angular basis changes, and weighted coordinate extension |
| Reininghaus kernels | Kernel/SVM/HKS/CV terminology was introduced through a benchmark | Added a learning bridge, defined Gram matrices and positive semidefiniteness, evaluated the reflected kernel on one bar, explained nested CV and feature-space distance, and added an oracle-versus-test exercise |
| Closing summary | The synthesis did not include the advanced reproductions | Added their role and a cumulative conceptual readiness check; updated the cohomology further-study description |
| New term finder | Returning readers had no single route back to definitions | Added a linked index grouped into spaces, persistence, and methods/evidence; linked it from the preface and conclusion |

## Visual pass

The follow-up revision adds eleven reproducible vector diagrams: the vertex/edge/face progression, cycles and boundaries, intersection witnesses for nerves, all Mapper steps, six views of two persistence bars, diagonal matching, a literal delay-window calculation, sinusoidal delay geometry, ToMATo peak merging, Ball Mapper witnesses, and circular-coordinate smoothing. Each appears after its prerequisites and is discussed directly in the surrounding text. Labels and numerical examples match the existing worked calculations.

Two HTML explorers let readers change the square Rips scale and the Mapper cover expansion. The square explorer shows the current complex and barcode together. The Mapper explorer also exposes the local clustering radius, exact memberships, component count, and graph cycle count. Its expansion is explicitly measured in data units; it is not the Julia package's expansion convention. Static figures and calculations cover the same cases for printing or JavaScript-free reading. The controls use local browser SVG, native keyboard-accessible inputs, live textual descriptions, and no remote dependencies.

Sixty-one computational figures receive explanatory captions and alternative text. Existing illustrated captions were expanded where they did not explain the mathematical construction. Captions distinguish spatial coordinates from filtration parameters, density scores from cluster labels, node memberships from observations, and graph cycles from full-nerve holes. Two time-series barcodes that were suppressed by subsequent text output are now explicitly displayed. The numerical calculations, seeds, and reproduction records are unchanged.

The diagram generator is `scripts/teaching_figures.py`; rebuilding and browser checks are documented in `scripts/teaching-visuals.md`. The committed SVGs let Quarto render without adding Python dependencies to the book environment. Wide figures scroll individually on small screens, interactive panels stack vertically, and print styling retains the static illustrations.

## Verification of the reader-focused pass

The mathematical examples were checked independently, including the two landscape layers, density multiplicities, clustering steps, Mapper/nerve intersections, delay indices, cocycle smoothing, interval overlap, projection arithmetic, and kernel exponent. In that first pass, the executable Julia blocks were unchanged; the ToMATo blocks were reordered to follow the new teaching sequence. The subsequent visual pass adds figure metadata and two explicit barcode display calls, without changing the calculations. Existing reproduction datasets, numerical results, parameter grids, and audit claims are retained as the recorded experiments.

Verification completed:

- `quarto render` built all **31 configured pages** successfully, without warnings. Unchanged computations were read from the existing Jupyter cache; all 14 reordered ToMATo cells executed successfully in the first build. The static reproduction experiments were not rerun.
- **16 independent arithmetic/structure checks** passed for the new worked examples.
- All **138 source chapter links** resolve to existing files and section identifiers.
- The rendered book has **3,509 local hyperlinks** and **475 image/script references**; all audited targets and local HTML fragments resolve.
- Browser checks on the introduction and eight further representative pages found no mathematical rendering errors or missing images. The notation table was visually inspected at desktop width.
- A 390-pixel screen check exposed wide tables and displayed formulas shifting the reading page sideways. A small-screen stylesheet rule now lets those items scroll individually. The introduction, computation chapter, circular-coordinate chapter, and term finder remain within the viewport after that change.
- Source-file whitespace checks pass. Generated HTML, search data, navigation, and required experiment resources were refreshed in `docs/`.

Those counts describe the reader-focused build before the visual pass. The established Quarto book theme is retained; the new figures and controls extend its teaching presentation.

This is an editorial and mathematical reading review, rather than a study measuring comprehension with novice participants. Full proofs of interval decomposition, the nerve theorem, Takens' theorem, statistical coverage, and the kernel's theoretical guarantees remain in the cited sources. The book gives the definitions and operational examples needed for its computations and identifies those deeper results as further reading. Existing implementation limitations and numerical reproduction mismatches remain visible.


## Verification of the visual pass

- All 31 configured pages render successfully with no warnings. The affected
  executable notebooks ran successfully during the visual pass; subsequent
  renders reuse those checked results. Recorded paper-reproduction experiments
  were not rerun or altered.
- All eleven teaching SVGs regenerate byte-for-byte and have explicit titles,
  descriptions, captions, and alternative text. Twenty-nine existing Markdown
  figures also gained concise alternative text. The three embedded digit mosaics
  retain programmatically associated explanatory captions.
- The rendered audit resolves 3,561 local hyperlinks and 645 image, script, and
  stylesheet references, with no missing files or local fragments. All new figure
  references resolve, including the two time-series barcodes now explicitly
  displayed. Published CSS, JavaScript, and teaching SVGs match their source files.
- Browser checks validate six square-filtration settings and seven Mapper
  settings against independent expected counts. Preset buttons, arrow-key input,
  the radius selector, and the exact membership table work. Curved edges keep
  triple singleton overlaps visible instead of hiding an edge behind a path.
- The nine chapters containing the new visuals were checked at a 390-pixel
  viewport, with no missing images or mathematical-rendering errors. Wide static
  figures scroll inside their own containers; captions remain in the reading
  column. Print media hides the controls and fits the static diagrams to the page.
  JavaScript-disabled browser contexts retain the figures, explanations, and
  fallback links in both interactive chapters.
- Source whitespace and JavaScript syntax checks pass. Apart from metadata and
  the previously reordered ToMATo cells, executable Julia content differs only
  in two explicit barcode-display calls. The scientific calculations, parameters,
  seeds, source environments, datasets, and saved reproduction results remain
  unchanged.
