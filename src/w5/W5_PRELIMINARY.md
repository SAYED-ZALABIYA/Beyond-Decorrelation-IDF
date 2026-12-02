# W5 preliminary controls audit

Original experiment controls; no new training.

**Critical limitation:** random-label runs report test accuracy against true test labels, not training accuracy against shuffled labels. Memorization cannot be assessed from this CSV.

**Untrained:** single epoch 0. Frozen features: 40 epochs, feature extractor frozen; TC is computed on test activations. Delta for frozen control uses epoch 1 as start, not untrained epoch 0.

**Comparisons:** paired by seed ID; shared seed labels are not proof of full experimental pairing. t intervals are descriptive with n=5.

**TC:** compare final-representation TC within architecture; do not compare summed TC across MLP/RNN.

**Next:** verify code and existing checkpoints for train accuracy under randomized labels; if unavailable, report limitation rather than claim memorization.
