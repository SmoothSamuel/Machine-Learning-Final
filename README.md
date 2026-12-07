# Eye-Controlled Space Invaders

Space Invaders controlled by webcam eye gestures. MediaPipe tracks facial landmarks and a PyTorch model classifies eye crops as open or closed. Wink to steer, blink both eyes to fire. Keyboard arrows and Space remain available.

The game currently shows a temporary live camera/debug panel beside the playfield.

## Requirements

- Python 3.9–3.12
- Webcam access
- macOS, Windows, or Linux

## Setup

From the project folder, create a virtual environment and install dependencies.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open this folder in VS Code and select its `.venv` Python interpreter. Allow camera access if prompted.

## Run

From the project folder, with the virtual environment active:

```bash
python main.py
```

On macOS, you can also double-click `Run Eye-Controlled Space Invaders.command`. Close the game window to quit.

To run only the webcam eye detector:

```bash
python eye_blink_detector.py
```

Press **q** or **Esc** in its preview to close.

## Train the eye model

The trained checkpoint `eye_state_model.pth` is included, so the game runs without the dataset. To retrain, download and extract the [MRL Eye Dataset](https://www.kaggle.com/datasets/tauilabdelilah/mrl-eye-dataset), then run:

```bash
python train_eye_model.py --data-dir /path/to/mrlEyes_2018_01
```

The trainer uses the eye-state field in each MRL image filename and keeps subjects separated across train, validation, and test splits. It saves the best checkpoint to `eye_state_model.pth`. Dataset files should stay out of Git; see `.gitignore`.

## Project files

- `main.py`, `game.py`, `spaceship.py`, `alien.py`, `laser.py`, `obstacle.py`: game
- `eye_blink_input.py`, `eye_state_model.py`, `eye_blink_detector.py`: webcam detection and inference
- `train_eye_model.py`: model training
- `eye_state_model.pth`: trained model checkpoint used by the game
- `Graphics/`, `Sounds/`, `Font/`: game assets
- `requirements.txt`: Python dependencies

## Sharing

The MRL dataset is not included. Before making a public repository, verify that you have permission to redistribute the game assets and checkpoint, and choose a license for your project.
