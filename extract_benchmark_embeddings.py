


    
  
"""Extract balanced CIFAR-10 gallery and query embeddings for the SVD benchmark."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


def balanced_indices(dataset, per_class, rng):
    labels = np.asarray(dataset.targets)
    ids = np.concatenate([
        rng.choice(np.flatnonzero(labels == label), per_class, replace=False)
        for label in range(10)
    ])
    rng.shuffle(ids)
    return ids


def embed(dataset, ids, processor, model, device, batch_size):
    batches = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start:start + batch_size]
            images = [dataset[int(index)][0] for index in batch_ids]
            pixels = processor(images=images, return_tensors="pt").pixel_values
            vectors = model(pixel_values=pixels.to(device)).image_embeds.float()
            norms = vectors.norm(dim=1, keepdim=True)
            if not bool(torch.isfinite(norms).all() and (norms > 0).all()):
                raise ValueError("CLIP returned a zero or non-finite embedding")
            batches.append((vectors / norms).cpu().numpy())
            if len(batches) % 20 == 0 or start + batch_size >= len(ids):
                print(f"Embedded {min(start + batch_size, len(ids))}/{len(ids)}", flush=True)
    return np.concatenate(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/benchmark_embeddings.npz"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    train = CIFAR10(args.dataset_root, train=True, download=True)
    test = CIFAR10(args.dataset_root, train=False, download=True)
    rng = np.random.default_rng(args.seed)
    gallery_ids = balanced_indices(train, 1000, rng)
    query_ids = balanced_indices(test, 50, rng)
    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPImageProcessor.from_pretrained(model_id)
    model = CLIPVisionModelWithProjection.from_pretrained(model_id).eval().to(args.device)

    print(f"Embedding gallery on {args.device}", flush=True)
    gallery = embed(train, gallery_ids, processor, model, args.device, args.batch_size)
    print("Embedding queries", flush=True)
    queries = embed(test, query_ids, processor, model, args.device, args.batch_size)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(".tmp.npz")
    np.savez(
        temporary_path,
        gallery=gallery,
        queries=queries,
        gallery_ids=gallery_ids,
        query_ids=query_ids,
        gallery_labels=np.asarray(train.targets)[gallery_ids],
        query_labels=np.asarray(test.targets)[query_ids],
    )
    temporary_path.replace(args.output)
    print(f"Saved {args.output}: X {gallery.shape}, Q {queries.shape}")


if __name__ == "__main__":
    main()
