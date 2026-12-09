"""Run directly inside the pinned Spleeter Python 3.11 venv."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import urlopen


def acquire_checkpoint(root: Path, manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_bytes())
    release = manifest["model_release"]
    url = f"https://github.com/deezer/spleeter/releases/download/{release}/4stems.tar.gz"
    expected_size = manifest["archive_byte_length"]
    digest = hashlib.sha256()
    with TemporaryFile(dir=root) as archive:
        with urlopen(url, timeout=30) as response:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > expected_size:
                    raise ValueError("Spleeter release archive exceeds its pinned size")
                digest.update(chunk)
                archive.write(chunk)
        if total != expected_size or digest.hexdigest() != manifest["archive_sha256"]:
            raise ValueError("Spleeter release archive does not match its pinned identity")
        archive.seek(0)
        expected = {Path(item["name"]).name for item in manifest["model_files"]}
        expected.remove(".probe")
        model = root / "4stems"
        model.mkdir()
        with tarfile.open(fileobj=archive, mode="r:gz") as release_archive:
            for member in release_archive:
                name = member.name.removeprefix("./")
                if name not in expected | {"._checkpoint"} or not member.isfile():
                    raise ValueError(f"Unexpected Spleeter archive member: {member.name}")
                if name == "._checkpoint":
                    continue
                with (
                    release_archive.extractfile(member) as source,
                    (model / name).open("xb") as target,
                ):
                    shutil.copyfileobj(source, target)
        (model / ".probe").write_bytes(b"OK")
    print(f"Spleeter checkpoint: {model}", flush=True)


def check_device(device: str) -> None:
    # The batch worker and its Torch interpreter never import TensorFlow.
    import tensorflow as tf

    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        target = "CPU:0"
        label = "CPU verified"
    else:
        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            raise SystemExit("Spleeter TensorFlow cannot see an NVIDIA GPU.")
        for gpu in devices:
            tf.config.experimental.set_memory_growth(gpu, True)
        details = tf.config.experimental.get_device_details(devices[0])
        target = "GPU:0"
        label = f"CUDA verified on {details.get('device_name', target)}"
    tf.config.set_soft_device_placement(False)
    with tf.device(f"/{target}"):
        # Spleeter uses convolution. Running a real operation also checks cuDNN.
        image = tf.ones((1, 4, 4, 1), dtype=tf.float32)
        kernel = tf.ones((2, 2, 1, 1), dtype=tf.float32)
        output = tf.nn.conv2d(image, kernel, strides=1, padding="VALID")
        if target not in output.device or output.numpy()[0, 0, 0, 0] != 4.0:
            raise SystemExit(f"Spleeter TensorFlow {device.upper()} computation failed.")
    print(f"Spleeter TensorFlow {tf.__version__} {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe")
    checkpoint = commands.add_parser("checkpoint")
    checkpoint.add_argument("manifest", type=Path)
    separate = commands.add_parser("separate")
    separate.add_argument("model_id")
    separate.add_argument("input_wav")
    separate.add_argument("output_dir")
    separate.add_argument("duration", type=float)
    args = parser.parse_args()

    if not os.environ.get("MODEL_PATH"):
        raise SystemExit("Set MODEL_PATH to the dedicated Spleeter checkpoint cache.")
    if importlib.metadata.version("spleeter") != os.environ["SPLEETER_PACKAGE_VERSION"]:
        raise SystemExit("The isolated Spleeter version does not match checkpoint.json.")
    device = os.environ["SPLEETER_DEVICE"]
    if device == "cuda":
        # Apply to the estimator's TensorFlow v1 session as well as the probe.
        os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

    if args.command == "probe":
        check_device(device)
    elif args.command == "checkpoint":
        acquire_checkpoint(Path(os.environ["MODEL_PATH"]), args.manifest)
    else:
        import tensorflow as tf

        if device == "cpu":
            tf.config.set_visible_devices([], "GPU")
        elif not tf.config.list_physical_devices("GPU"):
            raise SystemExit("Spleeter TensorFlow cannot see an NVIDIA GPU for separation.")

        from spleeter.model.provider import ModelProvider
        from spleeter.separator import Separator
        from spleeter.utils.logging import configure_logger

        class CachedModelProvider(ModelProvider):
            def download(self, name, path):
                raise RuntimeError(f"Verified Spleeter cache is no longer available: {name}")

        ModelProvider.default = CachedModelProvider
        configure_logger(False)
        Separator(args.model_id, multiprocess=False).separate_to_file(
            args.input_wav,
            args.output_dir,
            duration=args.duration,
            filename_format="{instrument}.{codec}",
        )


if __name__ == "__main__":
    main()
