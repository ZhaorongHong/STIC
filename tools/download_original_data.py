"""Download the pinned PHOEBI dataset revision; requires huggingface_hub."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="original_data", help="Dataset download directory."
    )
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="sochastic/PHOEBI",
        repo_type="dataset",
        revision="1e7fa151c9a105ec210c9d831c046c056cb78e58",
        local_dir=args.output,
    )


if __name__ == "__main__":
    main()
