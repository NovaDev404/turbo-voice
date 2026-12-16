import os

from openwakeword.model import Model

import audio_queue
from openwakeword_assets import ensure_openwakeword_assets


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODEL_PATHS = [
    os.path.join(BASE_DIR, "models", "turbo.onnx"),
    os.path.join(BASE_DIR, "models", "hey_turbo.onnx"),
]


class WakeWord:

    def __init__(
        self,
        model_paths=None,
        threshold=0.4,
        reset_threshold=0.2
    ):

        if model_paths is None:
            model_paths = DEFAULT_MODEL_PATHS
        else:
            # Resolve relative paths from this file, not the launch directory.
            model_paths = [
                path if os.path.isabs(path)
                else os.path.join(BASE_DIR, path)
                for path in model_paths
            ]

        missing = [
            path for path in model_paths
            if not os.path.isfile(path)
        ]

        if missing:
            raise FileNotFoundError(
                "Missing wake word models: "
                + ", ".join(missing)
            )

        # Use the OpenWakeWord 0.6 ONNX backend explicitly.
        assets = ensure_openwakeword_assets()
        self.model = Model(
            wakeword_models=model_paths,
            inference_framework="onnx",
            melspec_model_path=str(assets["melspectrogram"]),
            embedding_model_path=str(assets["embedding"])
        )

        # OpenWakeWord uses each model file's basename as its model key.
        self.model_names = list(self.model.models.keys())

        self.threshold = threshold
        self.reset_threshold = reset_threshold
        self.triggered = False

        print(
            "Loaded wake word models: "
            + ", ".join(self.model_names)
        )

    def wait(self):

        print("Waiting for wake word...")

        while True:

            frame = audio_queue.get_chunk(
                timeout=0.1
            )

            if frame is None:
                continue

            # Every configured model evaluates the same incoming frame.
            predictions = self.model.predict(frame)

            scores = {
                name: float(predictions[name])
                for name in self.model_names
            }

            if not self.triggered:

                detected = [
                    (name, score)
                    for name, score in scores.items()
                    if score > self.threshold
                ]

                if detected:

                    # Report the strongest model if both trigger together.
                    name, score = max(
                        detected,
                        key=lambda item: item[1]
                    )

                    self.triggered = True

                    print(
                        f"Wake word detected: {name} "
                        f"(confidence: {score:.3f})"
                    )

                    return name

            elif all(
                score < self.reset_threshold
                for score in scores.values()
            ):

                self.triggered = False
