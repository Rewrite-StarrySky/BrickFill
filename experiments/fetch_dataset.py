"""Download the public StableText2Brick dataset into an (empty) target directory given as argv[1]."""
import sys
from huggingface_hub import snapshot_download

target = sys.argv[1]
path = snapshot_download(repo_id="AvaLovelace/StableText2Brick", repo_type="dataset", local_dir=target)
print("downloaded to", path)
