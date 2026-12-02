# W3 — Descriptive task structure and performance audit

Status: exploratory, non-causal. Five training seeds and only three task identities.

## Data provenance
- W2 final input: `/mnt/data/w2_final_representation.csv`
- W2 trajectories: `/mnt/data/w2_block_trajectories.csv`
- W2 config: `/mnt/data/w2_config.json`
- Samples: 1024; data noise: 0.1; train ratio: 0.8.

## Measurement definitions
- Class centroid separation: Euclidean distance between training-class centroids; scaled version divides by pooled within-class RMS radius.
- Local label agreement: fraction of 5/10 nearest **training** neighbors agreeing with each test label.
- Linear probe: logistic regression fitted to training features/labels and evaluated on test features/labels.
- kNN: 5/10-neighbor classifier fitted to training set and evaluated on test set.
- Gaussian TC: imported final-block epoch-40 minus epoch-0 values from W2; not recalculated.
- 95% CIs: two-sided Student-t across five seeds, descriptive and not independent-task uncertainty.

## Limitations
- Task structure is not causally isolated; only three named task families.
- The original `datasets.py` standardizes the full generated sample before splitting; this transductive input preprocessing should be disclosed.
- The W2 script's `--data-noise` overrides dataset-specific generator defaults; settings must match the original W2 run.
- Training seeds are not 75 independent task geometries; nested structure and shared data generation matter.
- Accuracy is a post-training outcome; regression adjustment is not a causal control.
- Near-ceiling accuracy can obscure differences in cross-entropy; losses are only available from original trajectories.
- Correlations within cells have n=5 and are descriptive only.

## Proposed reviewer response
We characterized the three synthetic tasks using class-centroid separation, local label agreement, linear-probe accuracy, and kNN classification accuracy. We summarized final-representation Gaussian TC changes by task and architecture, alongside training and test performance. These analyses contextualize task-specific trajectories but do not establish that geometric properties causally determine covariance-based dependence dynamics.

## Closure criterion
Close W3 after verifying the W2 configuration and supplying original W2 trajectories for loss values (or explicitly reporting their unavailability), checking all output tables, and updating the manuscript's Methodology, Results, and Limitations.

## Verified final performance findings (original W2 trajectories)
The 420-row block trajectories table contains 75 unique runs (3 tasks × 5 variants × 5 seeds), with final train/test accuracy and cross-entropy loss for every run. The actual W2 configuration was 1024 samples, data_noise=0.1, 40 epochs, ridge=1e-6, width=8, batch_size=128, lr=0.01. Losses are read from the final block at epoch 40 and are not inferred from accuracy.

- Two Moons: test accuracy 0.9971–0.9990 across architecture means; test loss 0.0035–0.0069; final-block mean ΔGaussian TC +1.944 to +13.817 nats. High accuracy therefore does not uniquely determine TC change.
- XOR: test accuracy 0.8390–0.8478; all five architectures have negative mean ΔTC, and all 25 individual seeds have negative ΔTC.
- Spiral: original two-block MLP test accuracy 0.9317 and test loss 0.1191 versus depth-matched MLP 0.9941 and 0.0135. Architecture comparisons can be entangled with learning success.
- At the level of the 15 task × architecture means, exploratory Spearman association of mean ΔTC with test accuracy is approximately +0.777, and with test loss approximately −0.832. These pooled associations are confounded by task identity, are not independent observations of 15 geometries, and should not be used to argue that performance explains TC or vice versa.

## Interpretation and manuscript action
The results support task- and architecture-dependent *descriptive* Gaussian covariance-based dependence trajectories. They do not establish causal geometry effects, causal recurrence effects, estimator-independent information integration, or incremental predictive utility. Report train/test accuracy and loss alongside final-block TC, disclose transductive standardization, and avoid fitting multivariable geometry regression with only three task families.

## Reviewer-facing wording
Across XOR, Two Moons, and Spiral, we characterized input structure using scaled centroid separation, neighborhood label agreement, linear-probe performance, and k-nearest-neighbor classification. We compared final-block Gaussian TC changes across five architectural variants and five training seeds, while reporting both accuracy and cross-entropy loss. Two Moons exhibited positive mean TC changes across variants despite near-ceiling accuracy; XOR showed negative changes across variants; Spiral displayed more architecture-dependent patterns, accompanied in some cases by substantial performance differences. These results provide descriptive evidence of task-by-architecture variation, but the limited number of task families and non-equivalent architecture parameterizations preclude attributing these effects causally to task geometry or recurrence.

## Internal W3 closure status
The four requested artifacts are complete using the W2 files currently available. W3 may be closed internally after integrating the stated manuscript wording and limitations; reviewer acceptance is not guaranteed. W2 interaction robustness testing is a separate outstanding documentation check and is not claimed to have been performed here.
