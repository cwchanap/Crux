"""Run directly inside the pinned Spleeter Python 3.11 venv."""

import argparse
import importlib.metadata
import os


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
    commands.add_parser("checkpoint")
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

    if args.command == "probe":
        check_device(device)
    elif args.command == "checkpoint":
        from spleeter.model.provider import ModelProvider
        from spleeter.utils.logging import configure_logger

        configure_logger(False)
        print(f"Spleeter checkpoint: {ModelProvider.default().get('4stems')}", flush=True)
    else:
        import tensorflow as tf

        if device == "cpu":
            tf.config.set_visible_devices([], "GPU")
        elif not tf.config.list_physical_devices("GPU"):
            raise SystemExit("Spleeter TensorFlow cannot see an NVIDIA GPU for separation.")

        from spleeter.separator import Separator
        from spleeter.utils.logging import configure_logger

        configure_logger(False)
        Separator(args.model_id, multiprocess=False).separate_to_file(
            args.input_wav,
            args.output_dir,
            duration=args.duration,
            filename_format="{instrument}.{codec}",
        )


if __name__ == "__main__":
    main()
