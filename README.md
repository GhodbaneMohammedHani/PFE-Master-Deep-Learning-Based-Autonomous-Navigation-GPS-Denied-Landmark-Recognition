# PFE Master : Deep Learning Based Autonomous Navigation in GPS Denied Environments Using Landmark Recognition

This is my Master's end-of-study project in college, carried out in the Department of Computer Science at the University of 8 Mai 1945, Guelma, under the supervision of Bourouaieh Douadi. The original project brief is available in [sujet-pfe-master.pdf](./sujet-pfe-master.pdf).

## Project motivation

Autonomous navigation systems often rely on GPS for localization and guidance. GPS can be weak or unavailable in environments such as urban canyons, tunnels, indoor spaces, and underground areas. The project brief proposes using deep learning and visual landmark recognition to help a robot, vehicle, or drone localize and navigate in those GPS-denied settings.

The research question is how a deep-learning model can support autonomous navigation and localization by detecting and recognizing visual landmarks, with visual information combined with inertial measurements.

## Research objectives in the project brief

- Review research on GPS-denied navigation and landmark-based localization.
- Design a neural architecture that combines visual and inertial data.
- Develop a model for automatic landmark detection and tracking.
- Evaluate the approach using benchmark datasets or simulation.
- Compare its results with traditional SLAM and visual-odometry methods.

The brief lists deep learning, computer vision, landmark recognition, sensor fusion, SLAM, CNNs, YOLO, and LSTMs as relevant topics. These are research directions and keywords; they are not all implemented in the current demo.

## Current implementation

The code in this repository is a software simulation and cross-view visual-localization prototype, not a flight controller and not a complete implementation of every objective in the brief:

1. A flight profile in `config.yaml` defines route waypoints, simulation length, IMU drift, model weights, and a precomputed OSM image index.
2. `sim_demo.py` simulates movement along the route and accumulates noisy IMU measurements, illustrating how the position estimate drifts.
3. At each configured visual-check interval, the simulator selects a nearby offline drone image. Low-texture images (such as open water) can skip the visual correction.
4. A two-stream MobileNetV3-Small model matches the drone image against precomputed OpenStreetMap (OSM) image embeddings for a coarse location estimate. A six-channel ResNet18 then predicts a fine image offset and refines the estimate.
5. A live Matplotlib dashboard displays the true, IMU-only, and corrected paths. After the dashboard closes, the run saves an HTML map.

The current runtime demonstrates visual matching with simulated drift; it does not control a physical vehicle or provide a live sensor-fusion, landmark-tracking, or SLAM/visual-odometry comparison system.

## Flight profiles

The root `config.yaml` provides these mission names:

| Mission | Route |
| --- | --- |
| `annaba_oran` | Annaba to Oran |
| `sahara` | Ghardaia to Adrar |
| `mediterranean` | Oran to Barcelona |
| `annaba_oran_night` | Annaba to Oran at night |

## Requirements and setup

- Python 3
- PyTorch and Torchvision (install a build suitable for your CPU/GPU)
- PyYAML, Folium, Pillow, NumPy, Matplotlib, Pandas, tqdm, and Requests

From the repository root, create and activate a virtual environment in PowerShell, then install the packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision pyyaml folium pillow numpy matplotlib pandas tqdm requests
```

If PowerShell prevents virtual-environment activation, use the activation instructions for your Python installation or run the commands from another shell.

## Data required to run a mission

The model checkpoints and precomputed index files referenced by `config.yaml` are included. The drone-image datasets and paired OSM image directories are not: the `dataset_*` directories are excluded by `.gitignore`. A fresh clone needs the dataset files in the locations specified by the selected profile before the simulator can run.

The simulator searches the profile's dataset directory recursively for images named `drone_<latitude>_<longitude>.jpg` or `.png`. The precomputed index also refers to paired OSM images, so those image paths must exist. The large source `.pbf` map files are not included; they were kept local and excluded from the GitHub push. They are needed only if you are rebuilding map data from those sources.

## Run a mission

Run commands from the repository root so the relative paths in `config.yaml` resolve correctly:

```powershell
python sim_demo.py --mission annaba_oran
```

Choose another profile by changing `--mission`, for example:

```powershell
python sim_demo.py --mission sahara
python sim_demo.py --mission mediterranean
python sim_demo.py --mission annaba_oran_night
```

The default configuration file is `config.yaml`. To use another YAML file:

```powershell
python sim_demo.py --mission annaba_oran --config path\to\config.yaml
```

PyTorch selects CUDA when available, then Apple MPS, and otherwise CPU. Runs can take longer on CPU.

## Map tiles and output

The simulator downloads missing basemap tiles for a mission and caches them under `tile_cache/`. Re-running with the same area and style can use the cache without a network connection. If tiles cannot be fetched and are not cached, the dashboard falls back to a blank grid.

The interactive dashboard remains open until you close it. The simulator then writes the HTML flight map to the profile's `output_html` path (for example, `flight_report_annaba_oran.html`).

## Project layout

- `sim_demo.py` — flight simulation, visual localization, dashboard, and HTML map output
- `config.yaml` — runtime flight profiles
- `models/` — trained model checkpoints
- `train/` — model-training scripts
- `data/` — data-generation and map-processing scripts
- `test/` — localization experiments and test scripts
- `sujet-pfe-master.pdf` — Master's end-of-study project brief

## Selected references from the brief

- Cadena et al. (2016), “Past, Present, and Future of Simultaneous Localization and Mapping: Toward the Robust-Perception Age.”
- Kendall et al. (2015), “PoseNet: A Convolutional Network for Real-Time 6-DOF Camera Relocalization.”
- Tateno et al. (2017), “CNN-SLAM: Real-Time Dense Monocular SLAM with Learned Depth Prediction.”
- Mur-Artal and Tardós (2017), “ORB-SLAM2: An Open-Source SLAM System for Monocular, Stereo, and RGB-D Cameras.”
- Dosovitskiy et al. (2020), “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.”
