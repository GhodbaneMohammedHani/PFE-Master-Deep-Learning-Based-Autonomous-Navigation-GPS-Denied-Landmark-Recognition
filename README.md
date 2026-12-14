# Autonomous Navigation System for Drones

This project is a research prototype for estimating a drone's position when GPS is unavailable. It simulates a flight, adds inertial measurement unit (IMU) drift, and uses cross-view visual matching between drone photographs and OpenStreetMap (OSM) road images to correct the position estimate.

The project brief is available in [sujet-pfe-master.pdf](./sujet-pfe-master.pdf).

## How it works

1. A flight profile in `config.yaml` defines the route waypoints, simulation length, drift, model weights, and precomputed OSM image index.
2. `sim_demo.py` simulates movement along the route and accumulates noisy IMU measurements to produce a drifting position estimate.
3. At each configured visual-check interval, the simulator finds a nearby offline drone image. Low-texture images (for example, open water) can skip the visual correction.
4. A two-stream MobileNetV3-Small model compares the drone image with precomputed OSM image embeddings to find a coarse location match. A six-channel ResNet18 then estimates a fine image offset and refines the position.
5. A live Matplotlib dashboard shows the true, IMU-only, and corrected paths. After the dashboard is closed, the run saves an HTML map at the output path specified by the profile.

This is a software simulation; it does not connect to or control a physical drone.

## Flight profiles

The root `config.yaml` provides these mission names:

| Mission | Route |
| --- | --- |
| `annaba_oran` | Annaba to Oran |
| `sahara` | Ghardaia to Adrar |
| `mediterranean` | Oran to Barcelona |
| `annaba_oran_night` | Annaba to Oran at night |

## Requirements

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

The model checkpoints and precomputed index files referenced by `config.yaml` are included in the repository. The drone-image datasets and paired OSM image directories are not: the `dataset_*` directories are excluded by `.gitignore`. A fresh clone therefore needs the dataset files in the locations specified by the selected profile before the simulator can run.

The simulator searches the profile's dataset directory recursively for images named `drone_<latitude>_<longitude>.jpg` or `.png`. The precomputed index also refers to paired OSM images, so those image paths must be present. The large source `.pbf` map files are not included; they were kept local and excluded from the GitHub push. They are only needed if you are rebuilding map data from those sources.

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
- `sujet-pfe-master.pdf` — end-of-study project brief
