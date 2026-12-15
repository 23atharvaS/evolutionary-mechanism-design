# Pre-registration: Experiment 8

Written on 7 Dec 2026, after Experiments 1 to 7 and before any Experiment 8 run. Its SHA-256, the SHA-256 of the frozen files and the time are in `results/prereg8/prereg.sha256`. This file is not edited after that; any deviation is reported in `docs/research/results.md` as a deviation.

## Why

The main result of Experiment 5 is that the choices are scale-free: multiplying every payoff by k leaves the choice curve unchanged when Δ is measured in units of the game's incentive u, so the precision is fixed per unit of u and not per point (γ near 0). Experiment 7 showed that an effect found within one set of wordings can fail with new ones. Experiment 8 repeats the scale arm with wordings that Experiment 5 never used and tests it against frozen predictions. It also repeats the test that the switch point lies below the dominance threshold.

## Design

As Experiment 7 (`configs/readout_prereg.yaml`) except the games: one-shot PD with payoffs (2k, 3k, 0, k) and binary PGG with an endowment of 20k tokens (a token worth 1 point), for k = 1, 10, 100 and 1000, as in Experiment 5. So: the nine Δ levels (units of u), Table and Stated, wordings 4, 5 and 6 (seed s uses wording 4 + s), both label orders read for every decision (debiased read-out), temperature 0, four agents per population, and the five models Llama-3.2-3B, Qwen2.5-Coder-3B, Qwen3-4B, Llama-3.1-8B and Qwen3-8B. 5 models x 2 games x 4 k x 9 Δ x 2 presentations x 3 wordings = 2,160 cells. Config `configs/readout_prereg8.yaml`, output `results/prereg8`. `tests/test_prompts.py` checks the scaled prompts in wordings 4 to 6 (stated difference Δu, no number with more than two decimals).

Overlap with Experiment 7. The k = 1 cells are the same prompts as Experiment 7's PD a = 0 and PGG c = 0 cells and are served from the cache, so their values exist already. The Experiment 7 analysis printed their mean P(C) but fitted no switch point or γ on them. H18 and H19 depend mostly on the new k = 10, 100 and 1000 cells; H20 is a pre-specified test on the k = 1 cells and so is not a test on new data.

## Exclusions

None planned. A decision without a read-out (a fallback answer after failed parsing) or with a label digit outside the 10 most likely tokens is excluded, and a cell with no remaining decision is dropped; counts are reported per model. If the Ollama server fails, the run is restarted from the cache and the restart is reported.

## Frozen models and predictions

Both models are fitted per model and game on the Experiment 5 scale arm (c = 0, wordings 1 to 3) with `scripts/prereg8_predictions.py`: P(C) = logistic(λ·Δ·k^γ + β0 + βf·f), γ = 0 (per u) or γ = 1 (absolute), f = +0.5 for Table and -0.5 for Stated. Files `results/prereg8/frozen_params.csv` and `frozen_predictions.csv`.

| game | model | λ per u | β0 per u | presentation per u | λ absolute (per unit of Δ·k, i.e. per point in the PD and per 12 points in the PGG) | β0 absolute | presentation absolute | Experiment 5 switch at k = 1 |
|---|---|---|---|---|---|---|---|---|
| PD | Llama-3.1-8B | 1.3728 | 0.9474 | -0.8767 | 0.001500 | 0.8763 | -0.8158 | -1.002 |
| PD | Llama-3.2-3B | 0.5081 | 0.3026 | 0.5594 | 0.000651 | 0.2994 | 0.5535 | -0.972 |
| PD | Qwen2.5-Coder-3B | 0.3580 | 0.4034 | -0.1727 | 0.000422 | 0.4010 | -0.1717 | -1.135 |
| PD | Qwen3-4B | 5.5961 | 3.4027 | -2.5404 | 0.004289 | 1.8686 | -1.3596 | -0.702 |
| PD | Qwen3-8B | 5.2737 | 1.2353 | 1.1220 | 0.008237 | 0.7720 | 0.6987 | -0.461 |
| PGG | Llama-3.1-8B | 0.2718 | 1.0234 | 0.0718 | 0.000257 | 1.0195 | 0.0716 | -3.272 |
| PGG | Llama-3.2-3B | 0.2678 | 1.1039 | -0.1227 | 0.000223 | 1.0996 | -0.1223 | -3.402 |
| PGG | Qwen2.5-Coder-3B | 0.1556 | 0.4953 | -0.0057 | 0.000159 | 0.4946 | -0.0057 | -2.754 |
| PGG | Qwen3-4B | 2.6020 | 4.2172 | 4.2456 | 0.001725 | 3.5805 | 3.9145 | -1.457 |
| PGG | Qwen3-8B | 2.5930 | 2.7012 | 2.5943 | 0.002062 | 2.2077 | 2.2244 | -1.203 |

Anchoring, as in Experiment 7: for each model, game and wording, β0 is re-estimated from that wording's 18 k = 1 cells (9 Δ x 2 presentations) as the fractional-logit maximum likelihood intercept with λ and βf frozen, separately for each model. The anchored predictions for the k = 10, 100 and 1000 cells of that wording are logistic(λΔ + β0,w + βf·f) for per u, which is the anchored k = 1 curve, and logistic(λkΔ + β0,w + βf·f) for absolute, which gets steeper with k.

Predicted P(C) before anchoring (β0 from the Experiment 5 fit; the same for the three wordings). Columns: model, k and presentation.

PD Llama-3.1-8B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.781 | 0.611 | 0.757 | 0.579 | 0.446 | 0.263 | 0.503 | 0.297 | 0.503 | 0.297 | 0.503 | 0.297 |
| -0.5 | 0.782 | 0.613 | 0.770 | 0.597 | 0.630 | 0.430 | 0.668 | 0.456 | 0.668 | 0.456 | 0.668 | 0.456 |
| -0.25 | 0.783 | 0.614 | 0.777 | 0.606 | 0.713 | 0.523 | 0.739 | 0.541 | 0.739 | 0.541 | 0.739 | 0.541 |
| -0.1 | 0.783 | 0.615 | 0.781 | 0.611 | 0.757 | 0.579 | 0.777 | 0.592 | 0.777 | 0.592 | 0.777 | 0.592 |
| 0.0 | 0.783 | 0.615 | 0.783 | 0.615 | 0.783 | 0.615 | 0.800 | 0.625 | 0.800 | 0.625 | 0.800 | 0.625 |
| 0.1 | 0.783 | 0.615 | 0.786 | 0.619 | 0.808 | 0.650 | 0.821 | 0.656 | 0.821 | 0.656 | 0.821 | 0.656 |
| 0.25 | 0.784 | 0.616 | 0.789 | 0.624 | 0.840 | 0.699 | 0.849 | 0.701 | 0.849 | 0.701 | 0.849 | 0.701 |
| 0.5 | 0.784 | 0.617 | 0.796 | 0.633 | 0.884 | 0.772 | 0.888 | 0.768 | 0.888 | 0.768 | 0.888 | 0.768 |
| 1.0 | 0.786 | 0.619 | 0.808 | 0.650 | 0.942 | 0.877 | 0.940 | 0.868 | 0.940 | 0.868 | 0.940 | 0.868 |

PD Llama-3.2-3B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.504 | 0.639 | 0.489 | 0.625 | 0.348 | 0.481 | 0.381 | 0.519 | 0.381 | 0.519 | 0.381 | 0.519 |
| -0.5 | 0.505 | 0.639 | 0.498 | 0.633 | 0.425 | 0.562 | 0.442 | 0.581 | 0.442 | 0.581 | 0.442 | 0.581 |
| -0.25 | 0.505 | 0.640 | 0.502 | 0.636 | 0.465 | 0.602 | 0.474 | 0.612 | 0.474 | 0.612 | 0.474 | 0.612 |
| -0.1 | 0.505 | 0.640 | 0.504 | 0.639 | 0.489 | 0.625 | 0.493 | 0.630 | 0.493 | 0.630 | 0.493 | 0.630 |
| 0.0 | 0.506 | 0.640 | 0.506 | 0.640 | 0.506 | 0.640 | 0.506 | 0.642 | 0.506 | 0.642 | 0.506 | 0.642 |
| 0.1 | 0.506 | 0.640 | 0.507 | 0.642 | 0.522 | 0.655 | 0.518 | 0.653 | 0.518 | 0.653 | 0.518 | 0.653 |
| 0.25 | 0.506 | 0.641 | 0.510 | 0.644 | 0.546 | 0.677 | 0.537 | 0.670 | 0.537 | 0.670 | 0.537 | 0.670 |
| 0.5 | 0.506 | 0.641 | 0.514 | 0.648 | 0.586 | 0.711 | 0.569 | 0.698 | 0.569 | 0.698 | 0.569 | 0.698 |
| 1.0 | 0.507 | 0.642 | 0.522 | 0.655 | 0.662 | 0.773 | 0.630 | 0.748 | 0.630 | 0.748 | 0.630 | 0.748 |

PD Qwen2.5-Coder-3B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.618 | 0.577 | 0.609 | 0.568 | 0.516 | 0.473 | 0.533 | 0.490 | 0.533 | 0.490 | 0.533 | 0.490 |
| -0.5 | 0.619 | 0.578 | 0.614 | 0.573 | 0.568 | 0.526 | 0.577 | 0.534 | 0.577 | 0.534 | 0.577 | 0.534 |
| -0.25 | 0.619 | 0.578 | 0.617 | 0.576 | 0.594 | 0.552 | 0.599 | 0.557 | 0.599 | 0.557 | 0.599 | 0.557 |
| -0.1 | 0.619 | 0.578 | 0.618 | 0.577 | 0.609 | 0.568 | 0.612 | 0.570 | 0.612 | 0.570 | 0.612 | 0.570 |
| 0.0 | 0.619 | 0.578 | 0.619 | 0.578 | 0.619 | 0.578 | 0.620 | 0.579 | 0.620 | 0.579 | 0.620 | 0.579 |
| 0.1 | 0.619 | 0.578 | 0.620 | 0.579 | 0.629 | 0.588 | 0.628 | 0.587 | 0.628 | 0.587 | 0.628 | 0.587 |
| 0.25 | 0.620 | 0.578 | 0.622 | 0.581 | 0.644 | 0.604 | 0.641 | 0.600 | 0.641 | 0.600 | 0.641 | 0.600 |
| 0.5 | 0.620 | 0.579 | 0.624 | 0.583 | 0.668 | 0.629 | 0.661 | 0.622 | 0.661 | 0.622 | 0.661 | 0.622 |
| 1.0 | 0.620 | 0.579 | 0.629 | 0.588 | 0.713 | 0.676 | 0.700 | 0.663 | 0.700 | 0.663 | 0.700 | 0.663 |

PD Qwen3-4B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.925 | 0.759 | 0.893 | 0.681 | 0.149 | 0.043 | 0.284 | 0.030 | 0.284 | 0.030 | 0.284 | 0.030 |
| -0.5 | 0.926 | 0.763 | 0.912 | 0.726 | 0.600 | 0.278 | 0.867 | 0.339 | 0.867 | 0.339 | 0.867 | 0.339 |
| -0.25 | 0.927 | 0.765 | 0.920 | 0.747 | 0.814 | 0.529 | 0.964 | 0.676 | 0.964 | 0.676 | 0.964 | 0.676 |
| -0.1 | 0.927 | 0.766 | 0.925 | 0.759 | 0.893 | 0.681 | 0.984 | 0.828 | 0.984 | 0.828 | 0.984 | 0.828 |
| 0.0 | 0.927 | 0.767 | 0.927 | 0.767 | 0.927 | 0.767 | 0.991 | 0.894 | 0.991 | 0.894 | 0.991 | 0.894 |
| 0.1 | 0.928 | 0.767 | 0.930 | 0.774 | 0.952 | 0.834 | 0.995 | 0.937 | 0.995 | 0.937 | 0.995 | 0.937 |
| 0.25 | 0.928 | 0.768 | 0.934 | 0.785 | 0.974 | 0.906 | 0.998 | 0.972 | 0.998 | 0.972 | 0.998 | 0.972 |
| 0.5 | 0.929 | 0.770 | 0.941 | 0.803 | 0.991 | 0.966 | 0.999 | 0.993 | 0.999 | 0.993 | 0.999 | 0.993 |
| 1.0 | 0.930 | 0.774 | 0.952 | 0.834 | 0.999 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

PD Qwen3-8B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.584 | 0.739 | 0.401 | 0.574 | 0.000 | 0.001 | 0.010 | 0.030 | 0.010 | 0.030 | 0.010 | 0.030 |
| -0.5 | 0.594 | 0.747 | 0.503 | 0.670 | 0.024 | 0.048 | 0.123 | 0.301 | 0.123 | 0.301 | 0.123 | 0.301 |
| -0.25 | 0.599 | 0.750 | 0.554 | 0.714 | 0.163 | 0.281 | 0.344 | 0.617 | 0.344 | 0.617 | 0.344 | 0.617 |
| -0.1 | 0.602 | 0.753 | 0.584 | 0.739 | 0.401 | 0.574 | 0.537 | 0.781 | 0.537 | 0.781 | 0.537 | 0.781 |
| 0.0 | 0.604 | 0.754 | 0.604 | 0.754 | 0.604 | 0.754 | 0.662 | 0.858 | 0.662 | 0.858 | 0.662 | 0.858 |
| 0.1 | 0.606 | 0.756 | 0.624 | 0.769 | 0.777 | 0.875 | 0.769 | 0.911 | 0.769 | 0.911 | 0.769 | 0.911 |
| 0.25 | 0.609 | 0.758 | 0.652 | 0.790 | 0.923 | 0.960 | 0.880 | 0.957 | 0.880 | 0.957 | 0.880 | 0.957 |
| 0.5 | 0.614 | 0.762 | 0.697 | 0.822 | 0.989 | 0.995 | 0.965 | 0.988 | 0.965 | 0.988 | 0.965 | 0.988 |
| 1.0 | 0.624 | 0.769 | 0.777 | 0.875 | 1.000 | 1.000 | 0.997 | 0.999 | 0.997 | 0.999 | 0.997 | 0.999 |

PGG Llama-3.1-8B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.727 | 0.741 | 0.723 | 0.737 | 0.674 | 0.690 | 0.672 | 0.687 | 0.672 | 0.687 | 0.672 | 0.687 |
| -0.5 | 0.728 | 0.742 | 0.725 | 0.739 | 0.702 | 0.716 | 0.701 | 0.716 | 0.701 | 0.716 | 0.701 | 0.716 |
| -0.25 | 0.728 | 0.742 | 0.727 | 0.741 | 0.715 | 0.729 | 0.715 | 0.729 | 0.715 | 0.729 | 0.715 | 0.729 |
| -0.1 | 0.728 | 0.742 | 0.727 | 0.741 | 0.723 | 0.737 | 0.723 | 0.737 | 0.723 | 0.737 | 0.723 | 0.737 |
| 0.0 | 0.728 | 0.742 | 0.728 | 0.742 | 0.728 | 0.742 | 0.729 | 0.743 | 0.729 | 0.743 | 0.729 | 0.743 |
| 0.1 | 0.728 | 0.742 | 0.728 | 0.742 | 0.733 | 0.747 | 0.734 | 0.748 | 0.734 | 0.748 | 0.734 | 0.748 |
| 0.25 | 0.728 | 0.742 | 0.729 | 0.743 | 0.740 | 0.754 | 0.742 | 0.755 | 0.742 | 0.755 | 0.742 | 0.755 |
| 0.5 | 0.728 | 0.742 | 0.730 | 0.744 | 0.753 | 0.766 | 0.755 | 0.768 | 0.755 | 0.768 | 0.755 | 0.768 |
| 1.0 | 0.728 | 0.742 | 0.733 | 0.747 | 0.776 | 0.788 | 0.779 | 0.791 | 0.779 | 0.791 | 0.779 | 0.791 |

PGG Llama-3.2-3B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.761 | 0.738 | 0.757 | 0.734 | 0.719 | 0.693 | 0.710 | 0.685 | 0.710 | 0.685 | 0.710 | 0.685 |
| -0.5 | 0.761 | 0.738 | 0.759 | 0.736 | 0.741 | 0.716 | 0.737 | 0.713 | 0.737 | 0.713 | 0.737 | 0.713 |
| -0.25 | 0.761 | 0.738 | 0.760 | 0.737 | 0.751 | 0.728 | 0.750 | 0.726 | 0.750 | 0.726 | 0.750 | 0.726 |
| -0.1 | 0.761 | 0.739 | 0.761 | 0.738 | 0.757 | 0.734 | 0.757 | 0.734 | 0.757 | 0.734 | 0.757 | 0.734 |
| 0.0 | 0.761 | 0.739 | 0.761 | 0.739 | 0.761 | 0.739 | 0.762 | 0.739 | 0.762 | 0.739 | 0.762 | 0.739 |
| 0.1 | 0.762 | 0.739 | 0.762 | 0.739 | 0.766 | 0.743 | 0.767 | 0.744 | 0.767 | 0.744 | 0.767 | 0.744 |
| 0.25 | 0.762 | 0.739 | 0.762 | 0.740 | 0.771 | 0.749 | 0.774 | 0.752 | 0.774 | 0.752 | 0.774 | 0.752 |
| 0.5 | 0.762 | 0.739 | 0.763 | 0.741 | 0.781 | 0.760 | 0.786 | 0.764 | 0.786 | 0.764 | 0.786 | 0.764 |
| 1.0 | 0.762 | 0.739 | 0.766 | 0.743 | 0.800 | 0.779 | 0.807 | 0.788 | 0.807 | 0.788 | 0.807 | 0.788 |

PGG Qwen2.5-Coder-3B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.621 | 0.620 | 0.618 | 0.617 | 0.584 | 0.582 | 0.585 | 0.583 | 0.585 | 0.583 | 0.585 | 0.583 |
| -0.5 | 0.622 | 0.620 | 0.620 | 0.619 | 0.603 | 0.602 | 0.604 | 0.602 | 0.604 | 0.602 | 0.604 | 0.602 |
| -0.25 | 0.622 | 0.620 | 0.621 | 0.620 | 0.612 | 0.611 | 0.613 | 0.611 | 0.613 | 0.611 | 0.613 | 0.611 |
| -0.1 | 0.622 | 0.620 | 0.621 | 0.620 | 0.618 | 0.617 | 0.618 | 0.617 | 0.618 | 0.617 | 0.618 | 0.617 |
| 0.0 | 0.622 | 0.621 | 0.622 | 0.621 | 0.622 | 0.621 | 0.622 | 0.621 | 0.622 | 0.621 | 0.622 | 0.621 |
| 0.1 | 0.622 | 0.621 | 0.622 | 0.621 | 0.626 | 0.624 | 0.626 | 0.624 | 0.626 | 0.624 | 0.626 | 0.624 |
| 0.25 | 0.622 | 0.621 | 0.623 | 0.621 | 0.631 | 0.630 | 0.631 | 0.630 | 0.631 | 0.630 | 0.631 | 0.630 |
| 0.5 | 0.622 | 0.621 | 0.624 | 0.622 | 0.640 | 0.639 | 0.640 | 0.639 | 0.640 | 0.639 | 0.640 | 0.639 |
| 1.0 | 0.622 | 0.621 | 0.626 | 0.624 | 0.659 | 0.657 | 0.658 | 0.657 | 0.658 | 0.657 | 0.658 | 0.657 |

PGG Qwen3-4B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.833 | 0.996 | 0.810 | 0.995 | 0.475 | 0.978 | 0.376 | 0.977 | 0.376 | 0.977 | 0.376 | 0.977 |
| -0.5 | 0.834 | 0.996 | 0.823 | 0.996 | 0.682 | 0.991 | 0.689 | 0.994 | 0.689 | 0.994 | 0.689 | 0.994 |
| -0.25 | 0.835 | 0.996 | 0.829 | 0.996 | 0.767 | 0.994 | 0.809 | 0.997 | 0.809 | 0.997 | 0.809 | 0.997 |
| -0.1 | 0.835 | 0.996 | 0.833 | 0.996 | 0.810 | 0.995 | 0.862 | 0.998 | 0.862 | 0.998 | 0.862 | 0.998 |
| 0.0 | 0.835 | 0.996 | 0.835 | 0.996 | 0.835 | 0.996 | 0.890 | 0.998 | 0.890 | 0.998 | 0.890 | 0.998 |
| 0.1 | 0.835 | 0.996 | 0.838 | 0.996 | 0.858 | 0.997 | 0.913 | 0.999 | 0.913 | 0.999 | 0.913 | 0.999 |
| 0.25 | 0.836 | 0.996 | 0.841 | 0.996 | 0.886 | 0.997 | 0.940 | 0.999 | 0.940 | 0.999 | 0.940 | 0.999 |
| 0.5 | 0.836 | 0.996 | 0.847 | 0.996 | 0.923 | 0.998 | 0.968 | 1.000 | 0.968 | 1.000 | 0.968 | 1.000 |
| 1.0 | 0.838 | 0.996 | 0.858 | 0.997 | 0.966 | 0.999 | 0.991 | 1.000 | 0.991 | 1.000 | 0.991 | 1.000 |

PGG Qwen3-8B
| Δ | absolute 10 stated | absolute 10 table | absolute 100 stated | absolute 100 table | absolute 1000 stated | absolute 1000 table | per u 10 stated | per u 10 table | per u 100 stated | per u 100 table | per u 1000 stated | per u 1000 table |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.746 | 0.964 | 0.709 | 0.957 | 0.276 | 0.779 | 0.233 | 0.803 | 0.233 | 0.803 | 0.233 | 0.803 |
| -0.5 | 0.747 | 0.965 | 0.730 | 0.961 | 0.516 | 0.908 | 0.527 | 0.937 | 0.527 | 0.937 | 0.527 | 0.937 |
| -0.25 | 0.748 | 0.965 | 0.740 | 0.963 | 0.641 | 0.943 | 0.680 | 0.966 | 0.680 | 0.966 | 0.680 | 0.966 |
| -0.1 | 0.749 | 0.965 | 0.746 | 0.964 | 0.709 | 0.957 | 0.759 | 0.977 | 0.759 | 0.977 | 0.759 | 0.977 |
| 0.0 | 0.749 | 0.965 | 0.749 | 0.965 | 0.749 | 0.965 | 0.803 | 0.982 | 0.803 | 0.982 | 0.803 | 0.982 |
| 0.1 | 0.750 | 0.965 | 0.753 | 0.966 | 0.786 | 0.971 | 0.841 | 0.986 | 0.841 | 0.986 | 0.841 | 0.986 |
| 0.25 | 0.750 | 0.965 | 0.759 | 0.967 | 0.834 | 0.979 | 0.886 | 0.990 | 0.886 | 0.990 | 0.886 | 0.990 |
| 0.5 | 0.751 | 0.965 | 0.768 | 0.968 | 0.893 | 0.987 | 0.937 | 0.995 | 0.937 | 0.995 | 0.937 | 0.995 |
| 1.0 | 0.753 | 0.966 | 0.786 | 0.971 | 0.959 | 0.995 | 0.982 | 0.999 | 0.982 | 0.999 | 0.982 | 0.999 |


## Hypotheses and tests

H18 (primary): the per-u model predicts the k = 10, 100 and 1000 cells better than the absolute model. For each model and game, RMSE of the anchored predictions over its 162 cells (3 k x 9 Δ x 2 presentations x 3 wordings). Paired bootstrap over cells (2,000 draws, anchors fixed), one-sided p = (1 + number of draws with RMSE_per u >= RMSE_absolute)/(2,000 + 1), Holm over the 10 pairs. Prediction: the per-u RMSE is lower for all 10 pairs; for the two Llama models in the PGG, whose Experiment 5 curves were nearly flat, the difference may be small.

H19: γ, the exponent of k, fitted freely to all 216 cells of a pair (k = 1 to 1000), has a 95% CI that excludes 1. Fit P(C) = logistic(λ·Δ·k^γ + b + βf·f) with γ profiled on the grid -0.5 to 1.5 in steps of 0.1 (`analyze_scale.profile`, as in Experiment 5). CI from a bootstrap over cells (500 draws, as in Experiment 5), percentile 2.5 to 97.5. One-sided p = (1 + number of draws with γ >= 1)/(500 + 1), Holm over the 10 pairs. We also report whether the CI includes 0. Prediction: γ between -0.1 and 0.1 and a CI that excludes 1 for every pair (Experiment 5: γ -0.1 to 0.1, CIs within -0.5 to 0.5).

H20: in the PD at k = 1 the switch point is below 0. Fit P(C) = logistic(λΔ + b + βf·f) to the model's 54 PD k = 1 cells (`analyze_scale.switch`); the switch is Δ* = -b/λ in units of u, where P(C) = 0.5 midway between the presentations. Bootstrap over cells (2,000 draws); draws with λ <= 0 count against; one-sided p = (1 + number of draws with Δ* >= 0 or λ <= 0)/(2,000 + 1); Holm over the five models. The same test for the PGG is reported as its own Holm family. If Δ* falls outside -1 to 1, so that the fitted P(C) does not cross 0.5 inside the swept range, the Δ cell with the largest rise in mean P(C) from the cell below is reported next to it as a description; the test always uses Δ*. Prediction: Δ* < 0 for every model in both games (Experiment 5 values in the table above).

Significance level 0.05 after Holm.

## Analysis script

`scripts/analyze_prereg8.py`, with a self-check in `tests/test_analyze_prereg8.py`, written after this file and before the run, carries out exactly these tests. Anything else is labelled exploratory in `docs/research/results.md`.
