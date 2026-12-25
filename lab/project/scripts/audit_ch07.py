"""Independent scalar oracle for masked attention and its backward pass."""
from math import exp, fsum, sqrt
import torch
from arabic_llm.attention import scaled_dot_product_attention


def scalar_oracle(q, k, v, km, qm, upstream):
    # independent scalar loops; no PyTorch operations in the reference.
    nq, nk, dk, dv = len(q), len(k), len(q[0]), len(v[0])
    scale = sqrt(dk)
    a = [[0.0] * nk for _ in range(nq)]
    out = [[0.0] * dv for _ in range(nq)]
    dq = [[0.0] * dk for _ in range(nq)]
    dk_grad = [[0.0] * dk for _ in range(nk)]
    dv_grad = [[0.0] * dv for _ in range(nk)]
    valid = [j for j in range(nk) if km[j]]
    for i in range(nq):
        if not qm[i]:
            continue
        scores = [fsum(q[i][r] * k[j][r] for r in range(dk)) / scale for j in valid]
        largest = max(scores)
        numer = [exp(s - largest) for s in scores]
        denom = fsum(numer)
        for j, n in zip(valid, numer):
            a[i][j] = n / denom
        for r in range(dv):
            out[i][r] = fsum(a[i][j] * v[j][r] for j in valid)
        da = {j: fsum(upstream[i][r] * v[j][r] for r in range(dv)) for j in valid}
        mean_da = fsum(a[i][j] * da[j] for j in valid)
        for j in valid:
            ds = a[i][j] * (da[j] - mean_da)
            for r in range(dk):
                dq[i][r] += ds * k[j][r] / scale
                dk_grad[j][r] += ds * q[i][r] / scale
            for r in range(dv):
                dv_grad[j][r] += a[i][j] * upstream[i][r]
    return out, a, dq, dk_grad, dv_grad


def main():
    torch.set_num_threads(1)
    q = [[0.6, -0.3], [1.5, 0.1], [-0.7, 1.2]]
    k = [[1.3, 0.4], [-0.5, -0.8], [0.7, 1.1], [-1.0, 0.2]]
    v = [[0.3, 0.4, -0.3], [0.5, -1.0, 2.2], [0.6, 1.7, 0.8], [-0.4, 0.2, -1.3]]
    km = [True, False, True, True]
    qm = [True, False, True]
    upstream = [[0.1, 1.1, 0.4], [0.4, 0.9, 1.8], [-0.5, 0.4, 0.3]]
    ref = scalar_oracle(q, k, v, km, qm, upstream)
    qt, kt, vt = [torch.tensor([x], dtype=torch.float64, requires_grad=True) for x in (q, k, v)]
    out, a = scaled_dot_product_attention(qt, kt, vt, key_valid_mask=torch.tensor([km]), query_valid_mask=torch.tensor([qm]))
    (out * torch.tensor([upstream], dtype=torch.float64)).sum().backward()
    actual = [out, a, qt.grad, kt.grad, vt.grad]
    for name, got, expected in zip(('context', 'weights', 'dQ', 'dK', 'dV'), actual, ref):
        expected_tensor = torch.tensor([expected], dtype=torch.float64)
        error = (got - expected_tensor).abs().max().item()
        print(f'{name:8s} max_abs_error={error:.16e}')
        torch.testing.assert_close(got, expected_tensor, atol=1e-12, rtol=1e-12)
    assert torch.count_nonzero(qt.grad[:, 1]) == 0
    assert torch.count_nonzero(kt.grad[:, 1]) == 0
    assert torch.count_nonzero(vt.grad[:, 1]) == 0
    # central finite differences computed with the independent scalar reference.
    def loss():
        ctx = scalar_oracle(q, k, v, km, qm, upstream)[0]
        return fsum(ctx[i][r] * upstream[i][r] for i in range(len(q)) for r in range(len(v[0])))
    h = 1e-5
    max_error = 0.0
    for var, grad in zip((q, k, v), actual[2:]):
        for i, row in enumerate(var):
            for j, original in enumerate(row):
                row[j] = original + h
                p = loss()
                row[j] = original - h
                m = loss()
                row[j] = original
                numerical = (p - m) / (2 * h)
                max_error = max(max_error, abs(numerical - grad[0, i, j].item()))
    print(f'finite_difference_all_26_entries max_abs_error={max_error:.16e}')
    assert max_error < 1e-8
    print('CH07_INDEPENDENT_SCALAR_FORWARD_BACKWARD_PASS')


if __name__ == '__main__':
    main()
