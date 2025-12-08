import json
from pathlib import Path

from comet import download_model, load_from_checkpoint
from torch.utils.tensorboard.writer import SummaryWriter

from tia.train.utils import get_console_width


def evaluate_pred(base_dir: Path, log_dir: Path) -> None:
    print("Loading COMET model...")
    model_path = download_model("Unbabel/wmt22-comet-da")
    comet_model = load_from_checkpoint(model_path)

    print("Getting models paths...")
    models_dir = [model_dir for model_dir in base_dir.iterdir()]
    models_dir.sort()

    top = {}

    for model_dir in models_dir:
        width = get_console_width()
        print("=" * width)
        print(f"Processing model {model_dir.name}")
        print("=" * width)
        checkpoints = [checkpoint for checkpoint in model_dir.iterdir()]
        checkpoints.sort()
        for ckpt in checkpoints:
            print("-" * width)
            print(f"Checkpoint {ckpt.name}")
            with ckpt.open() as file:
                data = json.loads(file.readline())

            epoch = data["epoch"]
            experiment = data["experiment"]
            sentences = data["data"]

            writer = SummaryWriter(log_dir / experiment)

            comet_output = comet_model.predict(sentences, batch_size=16)

            mean = comet_output.system_score
            writer.add_scalar("comet/avg_score_2", mean, epoch)
            print(f"Score: {mean}")
            print("-" * width)
            writer.close()

            top[ckpt] = (mean, epoch)

    top = sorted(top.items(), key=lambda item: (item[1][0], item[1][1]), reverse=True)
    print("=== TOP COMET SCORES ===")
    for index, (model, (score, epoch)) in enumerate(top, start=1):
        print(f"{index}. {model}:{epoch} {score}")
