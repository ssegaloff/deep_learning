"""Sanity checks for DGCNN before any real run: edge features vs a slow reference, point-order invariance, size, memory."""

import time

import torch

from shapes.model import DGCNN, edge_features


def slow_edge_features(x: torch.Tensor, k: int) -> torch.Tensor:
    # the definition written out with loops: nearest k by true euclidean distance, then (x_j - x_i, x_i) per edge
    batch, channels, n = x.shape
    out = torch.empty(batch, 2 * channels, n, k)
    for b in range(batch):
        pts = x[b].T
        # cdist + argsort: an independent route to the neighbors (the fast path uses the dot-product expansion and topk)
        nearest = torch.cdist(pts, pts).argsort(dim=1)[:, :k]
        for i in range(n):
            for slot, j in enumerate(nearest[i]):
                out[b, :, i, slot] = torch.cat([pts[j] - pts[i], pts[i]])
    return out


def main() -> None:
    torch.manual_seed(0)

    # 1. fast edge features match the slow definition (random floats, so distance ties are practically impossible)
    x = torch.randn(2, 3, 50, dtype=torch.float64)
    fast, slow = edge_features(x, 5).float(), slow_edge_features(x, 5)
    print("edge features match slow reference:", torch.allclose(fast, slow, atol=1e-6))

    # 2. shuffling the points must not change the output (eval mode, so batch norm and dropout are fixed)
    model = DGCNN(n_classes=10).eval()
    pts = torch.randn(4, 1024, 3)
    perm = torch.randperm(1024)
    with torch.no_grad():
        same = torch.allclose(model(pts), model(pts[:, perm]), atol=1e-4)
    print("point order invariant:", same)

    # 3. size: compare with the arithmetic in the chat (1,801,866 for 10 classes)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 4. one training step at the real batch size on the gpu: peak memory and time, the numbers that decide feasibility
    if torch.cuda.is_available():
        device = torch.device("cuda")
        model = DGCNN(n_classes=10).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = torch.randn(32, 1024, 3, device=device)
        labels = torch.randint(0, 10, (32,), device=device)
        # first step includes cuda/cudnn warm-up, so time the next ten
        for step in range(11):
            if step == 1:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(batch), labels).backward()
            opt.step()
        # cuda runs asynchronously; without synchronize the timer would stop before the gpu finished
        torch.cuda.synchronize()
        per_step = (time.perf_counter() - start) / 10
        print(f"train step, batch 32: {per_step * 1000:.0f} ms; peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        # 3,392 training objects / 32 = 106 steps; eval adds roughly a third more (guess), so this is a lower bound
        print(f"estimated train time per epoch: {per_step * 106:.0f} s (plus val)")
    else:
        print("no gpu: skipped the memory and timing check")


if __name__ == "__main__":
    main()
