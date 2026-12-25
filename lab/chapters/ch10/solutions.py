"""Solutions to Chapter 10's exercises that need code: 4, 7 and 8.

    python solutions.py        # from the lab/chapters/ch10 folder
"""
import torch
import torch.nn.functional as F

from transformer import Block, ClassicalLM, bigram, residual_experiment, train_steps


class PostNormBlock(Block):
    """Normalization after the addition, as in the original transformer."""
    def forward(self, x, key_mask=None):
        a, _ = self.attn(x, key_mask)
        x = self.norm1(x + a)
        return self.norm2(x + self.ffn(x))


def exercise_4(L=8, steps=200, seed=2026):
    data = bigram.load_data()
    x, _, mask = next(bigram.batches(data["train"]))
    torch.manual_seed(seed)
    model = ClassicalLM(L=L)
    model.blocks = torch.nn.ModuleList(
        [PostNormBlock(64, 4, 256) for _ in range(L)])
    with torch.no_grad():
        h0 = model.emb(x) + model.pos(torch.arange(x.shape[1]))
        h = h0
        for block in model.blocks:
            h = block(h)
        kept = F.cosine_similarity(h0[mask], h[mask], dim=-1).mean().item()
    return round(kept, 2), round(train_steps(model, data, steps), 2)


def exercise_7(seed=2026, steps=200):
    """After 200 steps: the mean probability of the right token on validation, from the embedding alone, then with each block."""
    data = bigram.load_data()
    torch.manual_seed(seed)
    model = ClassicalLM()
    train_steps(model, data, steps)
    with torch.no_grad():
        probs = []
        for x, y, mask in bigram.batches(data["val"]):
            h = model.emb(x) + model.pos(torch.arange(x.shape[1]))
            row = []
            for k in range(len(model.blocks) + 1):
                if k:
                    h = model.blocks[k - 1](h)
                p = torch.softmax(model.head(model.norm(h)), dim=-1)
                row.append(p.gather(-1, y.clamp(min=0)[..., None])[..., 0][mask])
            probs.append(torch.stack(row))
        probs = torch.cat(probs, dim=1)
    return [round(v, 3) for v in probs.mean(dim=1).tolist()]


def exercise_8():
    return {r: (round(k, 2), round(loss, 2)) for r, (k, loss) in residual_experiment(L=2).items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("4:", exercise_4())
    print("7:", exercise_7())
    print("8:", exercise_8())
