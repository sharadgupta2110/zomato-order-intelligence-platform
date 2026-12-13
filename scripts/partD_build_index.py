"""Rebuild the persisted policy index from the original corpus."""

import argparse

import torch

from app.policy_retrieval import EMBED_MODEL, build_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tfidf", action="store_true", help="Use the download-blocked embedding fallback.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    backend = "tfidf" if args.tfidf else EMBED_MODEL
    count, raw_max, indexed_max, dimension = build_index(backend)
    print(f"Index: {count} policies, max lengths {raw_max}/{indexed_max}, dimension {dimension}, backend {backend}.")
