# Open-Source Trajectory Dataset Survey for ODD-Adaptive Lane Change Analysis

## Context

The ODD-Adaptive-Lane-Change project studies lane-change behaviors across different Operational Design Domains (ODDs), currently using **highD** (Germany highways) and **AD4CHE** (China highways) drone trajectory datasets with 21,504 extracted lane-change events. This survey identifies additional open-source datasets to extend cross-ODD coverage and strengthen analytical generalizability.

---

## 1. Dataset Inventory

### A. Drone-Based (Bird's Eye View) Trajectory Datasets

| # | Dataset | Country | Scene Type | Vehicle Trajectories | Frame Rate | License | Link |
|---|---------|---------|------------|---------------------|------------|---------|------|
| 1 | **highD** *(in use)* | Germany | Highway | 110,500+ | 25 FPS | Academic free | [levelxdata.com](https://levelxdata.com/highd-dataset/) |
| 2 | **AD4CHE** *(in use)* | China | Highway/Expressway | 53,761+ | 30 FPS | By request | [GitHub](https://github.com/ADSafetyJointLab/AD4CHE) |
| 3 | **inD** | Germany | Urban intersection | 13,500+ | 25 FPS | Academic free | [levelxdata.com](https://levelxdata.com/ind-dataset/) |
| 4 | **rounD** | Germany | Roundabout | 13,746 | 25 FPS | Academic free | [levelxdata.com](https://levelxdata.com/) |
| 5 | **exiD** | Germany | Highway on/off-ramps | 69,000+ | 25 FPS | Academic free | [GitHub](https://github.com/ZhaoXiaocong20/exiD-tools) |
| 6 | **openDD** | Germany | Roundabout | 84,774 | - | Open source | [Paper](https://www.semanticscholar.org/paper/openDD:-A-Large-Scale-Roundabout-Drone-Dataset-Breuer-Term%C3%B6hlen/de1bf2dc076813bb9924ebf2f019ed237305254d) |
| 7 | **pNEUMA** | Greece (Athens) | Urban road network | 500,000+ | 25 FPS | CC BY 4.0 | [EPFL](https://open-traffic.epfl.ch/) |
| 8 | **CitySim** | USA | Urban intersection | - | - | Open source | [Paper](https://journals.sagepub.com/doi/abs/10.1177/03611981231185768) |
| 9 | **SIND** | China | Signalized intersection | - | - | Open source | [ResearchGate](https://www.researchgate.net/publication/365105466_SIND_A_Drone_Dataset_at_Signalized_Intersection_in_China) |
| 10 | **DRIFT** | - | Urban environment | - | - | Open source | [arXiv](https://arxiv.org/html/2504.11019v1) |

### B. Vehicle-Mounted / Roadside Sensor Trajectory Datasets

| # | Dataset | Country | Scene Type | Data Scale | License | Link |
|---|---------|---------|------------|------------|---------|------|
| 11 | **NGSIM** | USA | Highway + urban | ~45min high-density trajectories | Public domain | [DOT](https://data.transportation.gov/stories/s/Next-Generation-Simulation-NGSIM-Open-Data/i5zb-xe34/) |
| 12 | **INTERACTION** | Multi-national | Highway merge/intersection | Multi-scene interactions | Open source | [Website](http://interaction-dataset.com/) |
| 13 | **Waymo Open Motion (WOMD)** | USA | Urban + suburban | 2,030 segments x 20s, 10Hz | Non-commercial | [GitHub](https://github.com/waymo-research/waymo-open-dataset) |
| 14 | **Argoverse 2** | USA | Urban | 250,000 scenarios x 11s | CC BY-NC-SA 4.0 | [Website](https://www.argoverse.org/) |
| 15 | **nuScenes / nuPlan** | USA + Singapore | Urban | 1,000 scenes (nuScenes) | CC BY-NC-SA 4.0 | [Website](https://www.nuscenes.org/) |
| 16 | **Lyft Level 5** | USA | Urban | 1,000+ hours | Non-commercial | [Website](https://self-driving.lyft.com/level5/data/) |
| 17 | **InterHub** | Multi-national | Multi-scene dense interaction | Large-scale interaction events | Open source | [Nature](https://www.nature.com/articles/s41597-025-05344-7) |

---

## 2. Comparative Analysis

### 2.1 Most Relevant Datasets for Highway Lane-Change Scenarios

| Dimension | highD (in use) | AD4CHE (in use) | NGSIM | exiD | INTERACTION |
|-----------|---------------|-----------------|-------|------|-------------|
| **Scene** | German highway free-flow | Chinese highway congested | US highway (US-101, I-80) | German highway ramps | Multi-national highway merge |
| **LC events** | ~13,944 | ~7,560 | ~6,000 (literature) | Rich (merge/diverge) | Rich (interactions) |
| **Collection** | Drone | Drone | Roadside camera | Drone | Mixed |
| **Positioning accuracy** | <10cm | High | Lower (known noise) | <10cm | Medium |
| **Data format** | CSV (tracks/meta) | CSV (tracks/meta) | CSV | CSV (tracks/meta) | CSV |
| **Traffic state** | Mainly free-flow | Mainly congested | Mixed (incl. congested) | Mixed (merge zones) | Interaction-dense |
| **Geographic diversity** | 6 German segments | 68 Chinese highway segments | 4 US segments | Multiple German ramps | Multi-national |
| **Compatibility** | ★★★★★ | ★★★★★ | ★★★★☆ | ★★★★☆ | ★★★☆☆ |

### 2.2 Key Dimension Comparison

#### (1) Data Collection Method
- **Drone BEV** (highD/AD4CHE/inD/rounD/exiD/pNEUMA/CitySim): Overhead view, no occlusion, high positioning accuracy (<10cm), best for trajectory analysis
- **Roadside sensor** (NGSIM): Fixed position, known noise and positioning errors
- **Vehicle-mounted sensor** (Waymo/Argoverse/nuScenes/Lyft): Ego-vehicle perspective, trajectories derived from perception pipeline, accuracy depends on perception module

#### (2) Scene Type Coverage
- **Highway (most relevant)**: highD, AD4CHE, NGSIM, exiD
- **Highway merge/diverge**: exiD, INTERACTION
- **Urban intersection**: inD, SIND, CitySim, nuScenes, Argoverse
- **Roundabout**: rounD, openDD
- **Large-scale urban network**: pNEUMA, Waymo, Lyft

#### (3) Data Format Compatibility
With the project's CSV (tracks + meta + recordingMeta) format:
- **Fully compatible**: highD, inD, rounD, exiD (same LevelXData series, unified format)
- **Similar format**: AD4CHE, NGSIM (CSV format, different field names but mappable)
- **Requires conversion**: Waymo (TFRecord), Argoverse (Parquet), nuScenes (JSON + database)

#### (4) Geographic / Traffic Culture Diversity
| ODD Region | Datasets |
|------------|----------|
| Europe (Germany) | highD, inD, rounD, exiD, openDD |
| Asia (China) | AD4CHE, SIND |
| North America (USA) | NGSIM, CitySim, Waymo, Argoverse, Lyft |
| Southern Europe (Greece) | pNEUMA |
| Multi-national | INTERACTION, InterHub |

#### (5) Openness and Accessibility
- **Fully open (CC BY or public domain)**: NGSIM, pNEUMA, openDD
- **Academic free (application required)**: highD, inD, rounD, exiD, AD4CHE
- **Non-commercial license**: Waymo, Argoverse, nuScenes, Lyft
- **Open-source tooling**: [drone-dataset-tools](https://github.com/ika-rwth-aachen/drone-dataset-tools), [Dronalize](https://github.com/westny/dronalize), [trajectory_dataset_support](https://github.com/SCP-CN-001/trajectory_dataset_support)

---

## 3. Recommended Priority (for Project Extension)

### Priority 1: Highway LC, format-compatible, directly extends ODD comparison
1. **NGSIM** — US highway trajectory data, most widely used in academia, adds "North American ODD" dimension
2. **exiD** — German highway ramps, same series as highD with fully compatible format, supplements merge/diverge LC scenarios

### Priority 2: Extends scene types
3. **INTERACTION** — Multi-national interaction scenarios including highway merge LCs
4. **pNEUMA** — Large-scale urban trajectories, CC BY 4.0 open license, Southern European ODD

### Priority 3: Extends ODD coverage but requires format conversion
5. **Waymo WOMD** — Large-scale urban trajectories, US ODD
6. **Argoverse 2** — Rich urban LC/interaction scenarios

---

## 4. Integration Recommendations

To incorporate new datasets into the existing analysis framework:

1. **NGSIM integration**: Add NGSIM data loader in `data_loader.py`, mapping fields to existing schema (Vehicle_ID -> id, Frame_ID -> frame, Lane_ID -> laneId, etc.)
2. **exiD integration**: Since exiD uses the same format as highD, only path configuration in `config.py` is needed to use the existing pipeline directly
3. **Statistical analysis extension**: Extend pairwise comparison in `stats_analysis.py` to multi-group comparison (e.g., Kruskal-Wallis test) to support simultaneous comparison of three or more ODDs

---

## References

- [awesome-autonomous-driving-datasets](https://github.com/lhyfst/awesome-autonomous-driving-datasets)
- [Awesome-Traffic-Agent-Trajectory-Prediction](https://github.com/Psychic-DL/Awesome-Traffic-Agent-Trajectory-Prediction)
- [av-datasets (commercially usable)](https://github.com/klintan/av-datasets)
- [drone-dataset-tools](https://github.com/ika-rwth-aachen/drone-dataset-tools)
- [Dronalize toolbox](https://github.com/westny/dronalize)
- [15 Notable AI Datasets for Autonomous Driving 2024-2025](https://www.basic.ai/blog-post/15-new-autonomous-driving-datasets-in-2024-2025)
- [InterHub (Nature Scientific Data, 2025)](https://www.nature.com/articles/s41597-025-05344-7)
