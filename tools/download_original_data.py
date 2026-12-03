import argparse
parser=argparse.ArgumentParser(description='Download the exact original PHOEBI data revision (about 16.13 GB). Requires huggingface_hub.')
parser.add_argument('--output',default='original_data')
args=parser.parse_args()
from huggingface_hub import snapshot_download
snapshot_download(repo_id='sochastic/PHOEBI',repo_type='dataset',revision='1e7fa151c9a105ec210c9d831c046c056cb78e58',local_dir=args.output)
