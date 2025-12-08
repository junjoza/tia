import os
import json
from collections import defaultdict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def extract_experiment_text(logdir, output_dir="extracted_json"):
    os.makedirs(output_dir, exist_ok=True)

    # List all experiments (subfolders containing event files)
    experiments = [
        d for d in os.listdir(logdir)
        if os.path.isdir(os.path.join(logdir, d))
    ]

    print(f"Found {len(experiments)} experiments:")

    for exp in experiments:
        exp_path = os.path.join(logdir, exp)
        print(f"\nProcessing experiment: {exp}")

        # Load the TensorBoard event file(s)
        ea = EventAccumulator(exp_path)
        try:
            ea.Reload()
        except Exception as e:
            print(f"Skipping {exp}: could not load events: {e}")
            continue

        all_tags = ea.Tags().get("tensors", [])

        # epochs → idx → {source/ref/pred}
        epochs = defaultdict(lambda: defaultdict(dict))

        for tag in all_tags:
            if not tag.startswith("examples/epoch_"):
                continue

            parts = tag.split("/")
            # Expected: examples/epoch_xx/type_i/text_summary
            if len(parts) != 4:
                print(f"Skipping malformed tag: {tag}")
                continue

            _, epoch_str, entry, _ = parts

            try:
                epoch = int(epoch_str.replace("epoch_", ""))
            except:
                print(f"Skipping tag with invalid epoch: {tag}")
                continue

            try:
                entry_type, idx = entry.split("_")
                idx = int(idx)
            except:
                print(f"Skipping tag with invalid entry: {tag}")
                continue

            events = ea.Tensors(tag)
            if not events:
                continue

            # Extract text
            try:
                raw = events[-1].tensor_proto.string_val[0]
                text = raw.decode("utf-8")
            except:
                print(f"Skipping tag with bad text encoding: {tag}")
                continue

            epochs[epoch][idx][entry_type] = text

        # Build JSON structure
        output = {
            "experiment_name": exp,
            "epochs": {
                epoch: [
                    {
                        "src": epochs[epoch][i].get("source"),
                        "ref": epochs[epoch][i].get("reference"),
                        "mt": epochs[epoch][i].get("prediction"),
                    }
                    for i in sorted(epochs[epoch].keys())
                ]
                for epoch in sorted(epochs.keys())
            }
        }

        # Save JSON
        out_path = os.path.join(output_dir, f"{exp}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f"✔ Saved: {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("logdir", type=str, help="TensorBoard log directory (type A structure)")
    parser.add_argument("--out", type=str, default="extracted_json", help="Directory to save JSON output")

    args = parser.parse_args()

    extract_experiment_text(args.logdir, args.out)
