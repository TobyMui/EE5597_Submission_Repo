"""Export the trained 960 px pothole model for Hailo-8.

The default Hailo allocator timed out at this resolution. A lower compiler
optimization level allowed the same checkpoint and calibration set to compile.
"""

from pathlib import Path

from hailo_sdk_client import ClientRunner
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "pothole_yolo11n_960.pt"
DATA = ROOT / "datasets" / "pothole_roboflow" / "data.yaml"
OUTPUT = ROOT / "models" / "pothole_yolo11n_960_hailo_model"
HAR = ROOT / "runs" / "build_960" / "pothole_960_optimized.har"
ORIGINAL_LOAD = ClientRunner.load_model_script
ORIGINAL_COMPILE = ClientRunner.compile


def load_model_script(self, model_script=None, append=False):
    if isinstance(model_script, str) and "allocator_param(width_splitter_defuse=disabled)" in model_script:
        model_script += "\nperformance_param(compiler_optimization_level=0)"
        print("Using compiler_optimization_level=0 for 960 px allocation", flush=True)
    return ORIGINAL_LOAD(self, model_script, append=append)


def compile_with_saved_har(self):
    self.save_har(str(HAR), compilation_only=True)
    print(f"Saved optimized Hailo archive: {HAR}", flush=True)
    return ORIGINAL_COMPILE(self)


def main():
    if OUTPUT.exists() or HAR.exists():
        raise FileExistsError("Move aside the existing export and HAR before rerunning this build")
    HAR.parent.mkdir(parents=True, exist_ok=True)
    ClientRunner.load_model_script = load_model_script
    ClientRunner.compile = compile_with_saved_har
    result = YOLO(str(CHECKPOINT)).export(
        format="hailo",
        name="hailo8",
        imgsz=960,
        data=str(DATA),
        split="train",
        conf=0.001,
    )
    print(f"Exported: {result}", flush=True)


if __name__ == "__main__":
    main()
