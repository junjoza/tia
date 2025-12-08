import os
import json
from torch.utils.tensorboard import SummaryWriter
from comet import download_model, load_from_checkpoint


def compute_comet_for_experiments(json_dir, logdir):
    """
    json_dir: directory containing {experiment}.json files
    logdir: original TensorBoard logdir with experiments (type A structure)
    """

    # Load COMET model only once
    print("Loading COMET model Unbabel/wmt22-comet-da...")
    model_path = download_model("Unbabel/wmt22-comet-da")
    model = load_from_checkpoint(model_path)
    print("COMET model loaded.")

    json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]
    print(f"Found {len(json_files)} experiment JSONs")

    for filename in json_files:
        json_path = os.path.join(json_dir, filename)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        exp_name = data["experiment_name"]
        print(f"\nProcessing experiment: '{exp_name}'")

        # Path to the original experiment TB logs
        tb_path = os.path.join(logdir, exp_name)
        writer = SummaryWriter(tb_path)

        epochs_dict = data["epochs"]
        updated_epochs = {}

        for epoch_str, samples in epochs_dict.items():
            epoch = int(epoch_str)

            print(f"  Epoch {epoch} - {len(samples)} samples")

            # Prepare data for COMET
            comet_batch = []
            for item in samples:
                if not (item.get("src") and item.get("mt") and item.get("ref")):
                    continue

                comet_batch.append({
                    "src": item["src"],
                    "mt": item["mt"],
                    "ref": item["ref"],
                })

            if not comet_batch:
                print(f"    Skipping epoch {epoch}: no valid samples")
                continue

            # Run COMET
            comet_output = model.predict(comet_batch, batch_size=8, gpus=1)
            mean_score = comet_output.system_score

            print(f"    COMET avg score = {mean_score:.4f}")

            # Write to TensorBoard
            writer.add_scalar("comet/epoch", mean_score, epoch)

            # Save updated epoch data
        writer.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("json_dir", type=str, help="Directory containing extracted experiment JSONs")
    parser.add_argument("logdir", type=str, help="Original TensorBoard logdir")

    args = parser.parse_args()

    compute_comet_for_experiments(args.json_dir, args.logdir)
