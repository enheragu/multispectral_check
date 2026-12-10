<p align="center">
  <img
    src="./src/frontend/resources/media/banner.png"
    alt="Multispectral Dataset Viewer"
    width="70%"
  />
</p>

GUI for multispectral dataset review, calibration, and labeling for detection tasks.

Many labeling tools already exist, but I needed one for multispectral data. This one works with two images at the same time. Once the intrinsic and extrinsic calibration is computed, it aligns both images and projects the labels from one to the other.

<p align="center">
  <img
    src="./docs/media/gui_general_view.gif"
    alt="Animation of the GUI stepping through calibration images. The calibration pattern is detected in both images, the corners are highlighted, and the overlay shows the reprojection error of the calibration."
    title="General view of the GUI with calibration results."
    width="45%"
  />
  <img
    src="./docs/media/gui_general_view_labelling.gif"
    alt="Animation of the GUI in labeling mode: a passer-by labeled as a person crosses the scene, and the label is displayed in the images."
    title="General view of the GUI with labeling results."
    width="45%"
  />
</p>


## ⚙️ Requirements

- **OS**: Linux (tested on Ubuntu 24.04, also used on Ubuntu 20.04)
- **Python**: 3.12 (the tested version, see `.python-version`)
- Main dependencies: PyQt6, OpenCV, and NumPy. `requirements.txt` lists the supported version ranges (OpenCV 4.x and 5.x are both supported), and `requirements.lock` lists the exact tested versions.

## 🚀 Installation

Work in a virtual environment so that the dependencies match. [UV](https://docs.astral.sh/uv/) works well for this, as it manages several Python versions and their dependencies.

```sh
# Clone the repository
git clone https://github.com/enheragu/multispectral_check.git
cd multispectral_check

# Install UV package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Python 3.12 and create virtual env
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
python --version  # Should show 3.12.x

# Install the exact tested dependency versions
uv pip install -r requirements.lock
```

Alternatively, once UV is installed, `./scripts/install.sh` does the rest. It creates the virtual environment with the tested Python and the dependencies from `requirements.lock`, and registers the app in the system launcher (add `--no-desktop` to skip the launcher entry). `./scripts/install.sh --latest` installs the newest versions that `requirements.txt` allows instead. After testing an upgrade, run `scripts/update_lock.sh` to regenerate the lock.

## ▶️ Usage

The main entry point is `src/main.py`. It can run directly, but the recommended way to start the app is `scripts/run_debug.sh`. This script writes extra logs to a file and enables the coverage tools, which makes errors and crashes easier to debug.

Run it from the root directory of the repository:
```sh
./scripts/run_debug.sh
```

### First steps with the GUI

[GETTING_STARTED.md](docs/GETTING_STARTED.md) walks through each task step by step, with screenshots of the interface. In short:

1. **Set a workspace**: click **Open workspace…** on the start screen (or use *Workspace › Open workspace…*) and choose the folder that contains your datasets and collections. The *Workspace view* tab shows the statistics of each dataset.
2. **Open a dataset**: select it in the workspace table and click **Open selected**; the app switches to the *Dataset / Collection view* tab. *Dataset › Load recent* reopens a recent one.
3. **Browse images**: use ← / → or Space to move between LWIR/visible pairs.
4. **Filter and clean**: the sweeps in *Workspace › Detect delete candidates* (or *Dataset › Detect delete candidates* for the open dataset) flag duplicates, blurry images, and test patterns. Missing pairs are flagged automatically when a dataset loads. Tag images by hand with right-click or the keyboard shortcuts. ⚠ The blur/motion sweep is still experimental.
5. **Calibrate**: with chessboard images, the Calibration menu detects the corners, computes the intrinsic and extrinsic matrices, and shows the calibration report. After calibration, the undistorted and stereo-aligned views become available.
6. **Label**: configure a detection model and a labels YAML file in the Labelling menu, then run automatic labeling on one image or on the whole dataset, and accept, edit, or reject its suggestions with right-click. By default the suggestions also carry the attribute values that the labels YAML marks as suggested (such as a person's role), from SigLIP 2. *Manual labelling mode* (Ctrl+L) lets you draw and edit bounding boxes directly.

### Command-line tools

`scripts/autolabel_cli.py` labels datasets without the GUI, for example overnight, and leaves the suggestions for review in the GUI. `scripts/detect_chessboards_cli.py` detects calibration chessboards the same way. Both take dataset, collection, or workspace folders:

```sh
.venv/bin/python scripts/autolabel_cli.py /data/workspace --channel visible --model gdino-base
.venv/bin/python scripts/autolabel_cli.py /data/workspace --channel visible --attributes-only
.venv/bin/python scripts/detect_chessboards_cli.py /data/calibration_collection --dry-run
```

They skip the datasets they cannot lock (open in the GUI or another tool, locked on another host, or read-only) and report them, and log to `logs/cli_<tool>_<time>.log`. [GUI_FUNCTIONALITIES.md](docs/GUI_FUNCTIONALITIES.md#command-line-tools) describes their options and exit codes.

## 📁 Dataset expected structure

Once the GUI starts, load a workspace. A workspace is a folder that contains one or more collections of datasets. Each collection can contain one or more datasets, and each dataset contains the images and their metadata. The expected structure is as follows:

```text
workspace/
├── collection1/          # Groups related datasets
│   ├── set_a/            # LWIR + Visible synchronized pairs
│   │   ├── lwir/
│   │   │   ├── img_001.png
│   │   │   ├── img_001.yaml (metadata)
│   │   │   └── ...
│   │   └── visible/      # Same structure
│   └── set_b/
├── collection2/
│   └── day/              # Collections can be nested
│       ├── set_c/
│       └── set_d/
└── standalone_set/       # Treated as single-set collection
```

Collections are optional. Use them to group related datasets, such as all calibration datasets or all daylight datasets. A collection can hold its datasets at any depth, and the workspace table lists them all under the top-level collection. A dataset outside any collection is treated as a single-dataset collection, and a dataset folder that also holds other datasets is a collection: only its child datasets are listed and processed.

Some folder names are reserved for the data that the app writes, so no folder with these names is taken for a dataset, at any depth. The workspace scan skips `labels`, `suggestions`, `corners`, `calibration`, `calibration_corners`, `annotations`, `masks`, `output`, `outputs`, and `results` with a warning banner, and skips `to_delete`, `trash`, `.trash`, `.git`, and `__pycache__` silently.

### Concurrent use and sync

Each dataset is changed by one program at a time. A dataset open in the GUI, or being processed by a command-line tool, is marked as in use by a `.dataset.lock` file in its folder, which stays there, empty, when the dataset is free. The other programs wait for it or skip it, and the GUI shows a "Dataset in use" dialog. When another program changes a dataset's saved state while the GUI has it open, the GUI keeps that version and saves its own changes to a hidden `.image_labels.yaml.conflict-<time>` file next to it. Files are written to a hidden `.*.tmp` file first and then renamed. The lock works on local disks; keep each dataset on one machine at a time, and leave these files out when you copy or sync datasets between machines:

```sh
rsync -a --exclude=.dataset.lock --exclude='.*.tmp' --exclude='*.conflict-*' source/ target/
```

## ✨ Core features

- ✅ Review multispectral datasets of two synchronized images.
- ✅ Handle large amounts of data split into many datasets, grouped in collections inside a workspace. A dataset without its own calibration uses the one of its collection or the workspace default, and other useful settings are shared across the workspace.
- ✅ Filter out common image problems with automatic sweeps (duplicates, missing pairs, and calibration patterns) and with manual tags (such as synchronization problems or blurry images). ⚠ Blur/motion detection is still experimental.
- ✅ Tag the calibration image pairs (those with a chessboard pattern) by hand or with the calibration search sweep. The chessboard detector returns subpixel-accurate corners.
- ✅ Compute the intrinsic and extrinsic calibration, and refine it by excluding outliers (detected automatically or selected by hand).
- ✅ Several views to check the rectification that matches the field of view of both images through the calibration.
- ✅ Manual labeling with bounding box drawing (crosshair guides), class selection (autocomplete), and editing or deletion of each label. `config/labels_multispectral_dataset.yaml` is an example of label configuration.
- ✅ Automatic label suggestions from configurable detection models, on one image, on the whole dataset in the background, or from the command line (overnight runs). The models are based on [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), and a template helps integrate other detectors. An ensemble mode combines GDINO and YOLO with IoU fusion. An attribute model ([SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384)) can also suggest attribute values, with the boxes or for the labels already there, only where the labels YAML says how (`suggest`) and only when it is sure; the values stay unconfirmed until a person reviews them. Without a usable GPU, the app and the command line say why and ask before running the models on the CPU. The suggestions are saved apart from the labels until a person accepts, edits, or rejects them; rejections are remembered across runs, and only validated labels (reviewed and manual) are kept as labels.
- ✅ Provenance: each label, tag, calibration candidate, and calibration records when, by whom (`user@host` or a labeller name), with which app version, and how it was set, and a label accepted from a suggestion keeps the model, labels YAML, score, and run it came from. Versions before 0.12.0 do not know these fields and remove them if they save the file, so update every machine that opens the dataset first.
- ✅ Label report with per-class statistics, channel and source breakdown, attribute distributions, the review of the suggestions per class (accepted, edited, rejected, saved with another class, and the acceptance rate), and YOLO-style charts (class histogram, bbox overlay, center heatmap, and size distribution heatmap). It is available for a dataset and for the whole workspace, with a filter per class.
- ✅ Dataset export (*File › Export…*) of undistorted and aligned images, with their labels in the project's own YAML format.
- ✅ Session log, problem reports (*Help › Report a problem…*), and coverage tracking for debugging.
- ⏳ [TBD] Label export in other formats, such as YOLO or Pascal VOC.


## 📚 Extra documentation

- [GETTING_STARTED.md](docs/GETTING_STARTED.md): step-by-step guide to the main tasks, with screenshots of the interface.
- [GUI_FUNCTIONALITIES.md](docs/GUI_FUNCTIONALITIES.md): reference of every panel, menu, and shortcut of the GUI.
- [CALIBRATION.md](docs/CALIBRATION.md): chessboard calibration pipeline, from corner detection to the intrinsic and extrinsic solve.
- [DESIGN_PHILOSOPHY.md](docs/DESIGN_PHILOSOPHY.md): design and coding principles of the project.
- [CHANGELOG.md](CHANGELOG.md): history of changes by version.

## 📝 How to cite

If you use this software, please cite it. The citation metadata are in [`CITATION.cff`](CITATION.cff), and
GitHub's *Cite this repository* button exports them as APA or BibTeX.

## ⚖️ License

The code in this repository is released under the [MIT License](LICENSE). Its dependencies keep their own
licenses. In particular, Riverbank Computing distributes PyQt6 under the GNU GPL v3 or a commercial
license. The installation steps above install it as a separate package, so a distribution that bundles it,
such as a packaged executable, is subject to the GPL.

## 🐛 Bug reports & Contact

If you find a bug or have a feature request, please [open an issue](https://github.com/enheragu/multispectral_check/issues) on GitHub or contact the maintainer by [email](mailto:e.heredia@umh.es).

General questions are also welcome in the issue tracker of the repository.
