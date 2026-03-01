# ODD-Adaptive Lane Change Behavior Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset: 21,504 LC Events](https://img.shields.io/badge/LC%20Events-21%2C504-green.svg)](#dataset)
[![Paper: IEEE T-ITS](https://img.shields.io/badge/Paper-IEEE%20T--ITS-orange.svg)](#citation)

## Overview

This repository provides the **open-source lane change (LC) scenario database** and **analysis code** for the paper:

> **ODD-Adaptive Lane Change Behavior Analysis: A Cross-National Study Using Drone Trajectory Datasets**
>
> Ziyu Wang, Cheng Wang, Hubert P. H. Shum, and Yuxin Zhang*
>
> *IEEE Transactions on Intelligent Transportation Systems* (under review)

We propose an **ODD-Adaptive LC Analysis Framework** that introduces speed-regime normalization and dimensionless LC metrics, enabling principled cross-ODD behavioral comparison. An **ODD Transferability Index (OTI)** is defined to quantitatively classify LC parameters as ODD-invariant, ODD-scalable, or ODD-specific.

## Key Findings

- **21,504 LC events** extracted from 128 drone recordings across Germany (highD) and China (AD4CHE)
- **Universal safety-margin principle**: Time-based headway ratios are statistically invariant across ODDs (OTI = 0.94)
- **ODD Transferability Index**: Quantitative classification of which LC parameters transfer across ODDs
- Distance-based safety metrics are fully ODD-specific (OTI = 0), requiring recalibration for each deployment region

## Dataset

### LC Event Database

| File | Description | Events |
|------|-------------|--------|
| `data/all_lc_events.csv` | Complete dataset (both sources) | 21,504 |
| `data/highd/highd_lc_events.csv` | highD (Germany, free-flow) | 13,944 |
| `data/ad4che/ad4che_lc_events.csv` | AD4CHE (China, congested) | 7,560 |

### Feature Description (30+ features per event)

| Category | Features |
|----------|----------|
| **Metadata** | dataset, recording_id, vehicle_id, vehicle_class, driving_direction |
| **LC Event** | lc_direction, origin_lane, destination_lane, involves_ramp_lane |
| **Temporal** | duration_frames, duration_seconds |
| **Lateral Kinematics** | max/mean abs yVelocity, max/mean abs yAcceleration |
| **Longitudinal Dynamics** | speed_at_start, speed_at_end, speed_change, speed_change_pct, mean_speed_during |
| **Acceleration** | max_abs_xAcceleration, mean_xAcceleration_during |
| **Safety (during LC)** | min/mean DHW, min/mean THW, min TTC |
| **Safety (before LC)** | min DHW, min THW, min TTC (3s pre-LC window) |

### Statistical Summary Files

| File | Description |
|------|-------------|
| `data/summary_table_descriptive.csv` | Descriptive statistics for all features |
| `data/summary_table_hypothesis.csv` | Hypothesis test results (Mann-Whitney U, Cohen's d) |
| `data/frequency_stats.csv` | LC frequency and rate statistics |

## Source Datasets

The LC events were extracted from two publicly available drone trajectory datasets:

- **highD** (Germany): [https://levelxdata.com/highd-dataset/](https://levelxdata.com/highd-dataset/) - R. Krajewski et al., ITSC 2018
- **AD4CHE** (China): Y. Zhang et al., IEEE Trans. Intell. Veh., 2023

> **Note**: The raw trajectory datasets must be obtained from the original sources. This repository provides the extracted LC event features only.

## Code

The `code/` directory contains the complete analysis pipeline:

| Script | Description |
|--------|-------------|
| `config.py` | Configuration: paths, constants, parameters |
| `data_loader.py` | Unified data loading for both datasets |
| `lane_change_detector.py` | Two-stage LC event detection algorithm |
| `feature_extractor.py` | Multi-dimensional feature extraction |
| `stats_analysis.py` | Statistical analysis (Mann-Whitney U, Cohen's d) |
| `visualizations.py` | Publication-quality figure generation |
| `main.py` | Main orchestrator script |

### Running the Analysis

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scipy tqdm

# Run complete analysis (requires raw datasets)
python code/main.py

# Run quick analysis (first 5 recordings per dataset)
python code/main.py --quick
```

## Figures

All 12 publication-quality figures are available in `figures/`:

| Figure | Description |
|--------|-------------|
| `fig01_lane_change_frequency.pdf` | LC frequency comparison |
| `fig02_lane_change_rate.pdf` | LC rate per 1,000 veh-km |
| `fig03_duration_distribution.pdf` | Duration KDE distribution |
| `fig04_lateral_velocity_boxplot.pdf` | Lateral velocity comparison |
| `fig05_lateral_acceleration_boxplot.pdf` | Lateral acceleration comparison |
| `fig06_longitudinal_speed_profile.pdf` | Normalized speed profile |
| `fig07_speed_change_distribution.pdf` | Speed change violin plot |
| `fig08_safety_indicators_boxplot.pdf` | Safety surrogate measures |
| `fig09_ttc_cdf.pdf` | TTC cumulative distribution |
| `fig10_lc_direction_distribution.pdf` | LC direction distribution |
| `fig11_vehicle_class_comparison.pdf` | Vehicle class comparison |
| `fig12_scatter_speed_vs_duration.pdf` | Speed vs. duration scatter |

## Citation

If you use this dataset or code in your research, please cite:

```bibtex
@article{wang2026oddadaptive,
  title={ODD-Adaptive Lane Change Behavior Analysis: A Cross-National Study Using Drone Trajectory Datasets},
  author={Wang, Ziyu and Wang, Cheng and Shum, Hubert P. H. and Zhang, Yuxin},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  year={2026},
  note={Under review}
}
```

Please also cite the source datasets:

```bibtex
@inproceedings{krajewski2018highd,
  title={The highD dataset: A drone dataset of naturalistic vehicle trajectories on German highways for validation of highly automated driving systems},
  author={Krajewski, Robert and Bock, Julian and Kloeker, Laurent and Eckstein, Lutz},
  booktitle={Proc. 21st Int. Conf. Intell. Transp. Syst. (ITSC)},
  pages={2118--2125},
  year={2018}
}

@article{zhang2023ad4che,
  title={The AD4CHE dataset and its application in typical congestion scenarios of traffic jam pilot systems},
  author={Zhang, Yuxin and Wang, Cheng and Yu, Ruilin and others},
  journal={IEEE Trans. Intell. Veh.},
  volume={8},
  number={5},
  pages={3312--3323},
  year={2023}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- **Yuxin Zhang** (Corresponding Author): yuxinzhang@jlu.edu.cn
- National Key Laboratory of Automotive Chassis Integration and Bionics, Jilin University
