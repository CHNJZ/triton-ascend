# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CV matrix products on device, checked against unbatched and CPU results."""
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

from block_batching_test_utils import assert_applied, require_batching_target


@pytest.fixture(autouse=True)
def batching_target(monkeypatch):
    require_batching_target(monkeypatch)


@triton.jit
def independent_dot(X, W0, W1, Bias, Y0, Y1, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BY_N: tl.constexpr,
                    MODE: tl.constexpr, choice, T: tl.constexpr = 32):
    p = tl.program_id(0)
    i, j, k = tl.arange(0, T), tl.arange(0, T), tl.arange(0, T)
    if BY_N:
        j = p * T + j
    else:
        i = p * T + i
    ai = i[:, None] * K + k[None, :]
    bi = k[:, None] * N + j[None, :]
    ma = (i[:, None] < M) & (k[None, :] < K)
    mb = (k[:, None] < K) & (j[None, :] < N)
    if BY_N:
        x = tl.load(X + bi, mb, 0)
        w0 = tl.load(W0 + ai, ma, 0)
        if MODE == 'transpose':
            w1 = tl.trans(tl.load(W1 + k[:, None] * M + i[None, :], (k[:, None] < K) & (i[None, :] < M), 0))
        else:
            w1 = tl.load(W1 + ai, ma, 0)
        y0 = tl.dot(w0, x, input_precision='ieee')
        if MODE == 'dependent':
            y1 = tl.dot(w1, x, y0, input_precision='ieee')
        else:
            y1 = tl.dot(w1, x, input_precision='ieee')
    else:
        x = tl.load(X + ai, ma, 0)
        w0 = tl.load(W0 + bi, mb, 0)
        if MODE == 'transpose':
            w1 = tl.trans(tl.load(W1 + j[:, None] * K + k[None, :], (j[:, None] < N) & (k[None, :] < K), 0))
        else:
            w1 = tl.load(W1 + bi, mb, 0)
        y0 = tl.dot(x, w0, input_precision='ieee')
        if MODE == 'dependent':
            y1 = tl.dot(x, w1, y0, input_precision='ieee')
        else:
            y1 = tl.dot(x, w1, input_precision='ieee')
    out = i[:, None] * N + j[None, :]
    mask = (i[:, None] < M) & (j[None, :] < N)
    if MODE == 'branch':
        if choice > 0:
            tl.store(Y0 + out, y0 - y1, mask)
        else:
            tl.store(Y1 + out, y0 * y1, mask)
        return
    if MODE == 'sum':
        value = y0 + y1
    elif MODE == 'cast_add':
        value = (y0 / 3.).to(tl.int32).to(tl.float32) + y1
    elif MODE == 'bias_relu':
        bias = tl.load(Bias + j, j < N, 0.)
        value = tl.maximum(y0 + bias[None, :], 0.) * y1
    elif MODE == 'where':
        value = tl.where(i[:, None] >= j[None, :], y0, y1)
    elif MODE == 'reduce':
        # Each program owns its reduction. Concatenating the reduced axis
        # without segmentation would change which values contribute.
        if BY_N:
            value = y0 - tl.sum(y1, 1)[:, None]
        else:
            value = y0 - tl.sum(y1, 0)[None, :]
    elif MODE == 'dependent':
        value = y1
    else:
        value = y0
        tl.store(Y1 + out, y1, mask)
    tl.store(Y0 + out, value, mask)


def _storage(shape):
    m, n = shape
    buf = torch.full((m * n + 128, ), -12345.0, device='npu')
    return buf, buf[64:-64].view(m, n)


def _compare_outputs(buffers, outputs, expected):
    torch.npu.synchronize()
    for buf, out, ref in zip(buffers, outputs, expected):
        assert (buf[:64] == -12345.).all() and (buf[-64:] == -12345.).all()
        if ref is None:
            assert (out == -12345.).all()
        else:
            torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


def _assert_spatial(kernel, direction, factor, dots, control=None, element='f32'):
    assert_applied(kernel, factor)
    spelling = f'{direction}_concat_matmul' + ('_uniform_control' if control else '')
    assert kernel.block_batching['cv_lowering'] == spelling, kernel.block_batching
    ir = kernel.candidate.asm['ttir']
    products = [line for line in ir.splitlines() if ' = tt.dot ' in line]
    assert len(products) == dots
    width = 32 * factor
    shape = f'{width}x32' if direction == 'm' else f'32x{width}'
    assert all(f'-> tensor<{shape}x{element}>' in line for line in products), products
    if control:
        assert control in ir


def _random_operands(direction, k, dtype):
    m, n = (125, 29) if direction == 'm' else (29, 125)
    x_shape, w_shape = ((m, k), (k, n)) if direction == 'm' else ((k, n), (m, k))
    rng = torch.Generator().manual_seed(k * 17)
    return [torch.randint(-4, 5, shape, generator=rng).to(dtype) for shape in (x_shape, w_shape, w_shape)]


@pytest.mark.parametrize('direction', ['m', 'n'])
@pytest.mark.parametrize('mode,factor,k,dtype', [
    ('outputs', 2, 31, torch.float32),
    ('outputs', 4, 32, torch.float16),
    ('sum', 2, 31, torch.float32),
    ('sum', 4, 32, torch.float16),
    ('cast_add', 2, 31, torch.float32),
    ('transpose', 2, 31, torch.bfloat16),
    ('bias_relu', 2, 31, torch.float32),
    ('where', 4, 31, torch.float16),
    ('branch', 2, 31, torch.float32),
    ('reduce', 2, 31, torch.float32),
    ('dependent', 2, 31, torch.float32),
])
def test_dot_combinations(direction, mode, factor, k, dtype):
    x, w0, w1 = _random_operands(direction, k, dtype)
    y0, y1 = [(x.float() @ w.float() if direction == 'm' else w.float() @ x.float()) for w in (w0, w1)]
    m, n = y0.shape
    bias = torch.arange(n).float() - 7
    choice = 3 if direction == 'm' else -3
    if mode in ('sum', 'dependent'):
        expected = y0 + y1, None
    elif mode == 'cast_add':
        expected = (y0 / 3.).int().float() + y1, None
    elif mode == 'where':
        expected = torch.where(torch.arange(m)[:, None] >= torch.arange(n)[None, :], y0, y1), None
    elif mode == 'bias_relu':
        expected = torch.relu(y0 + bias) * y1, None
    elif mode == 'branch':
        expected = (y0 - y1, None) if choice > 0 else (None, y0 * y1)
    elif mode == 'reduce':
        axis = int(direction == 'n')
        sums = [part.sum(axis, keepdim=True).expand_as(part) for part in y1.split(32, dim=axis)]
        expected = y0 - torch.cat(sums, axis), None
    else:
        expected = y0, y1
    inputs = (x, w0, w1.T.contiguous() if mode == 'transpose' else w1, bias)
    args = tuple(src.npu() for src in inputs)
    buffers, outputs = zip(*[_storage((m, n)) for _ in range(2)])
    for f in (1, factor):
        for out in outputs:
            out.fill_(-12345.)
        kernel = independent_dot[(4, )](*args, *outputs, m, n, k, direction == 'n', mode, choice,
                                        block_batching_factor=f, block_batching_axis=0)
        if f == 1:
            assert kernel.metadata.block_batching_factor == 1 and not hasattr(kernel, 'candidate')
        _compare_outputs(buffers, outputs, expected)
        for src, device in zip(inputs, args):
            assert torch.equal(src, device.cpu())
    if mode in ('dependent', 'reduce'):
        assert kernel.candidate is None
        assert kernel.last_launch['runtime_status'] == 'BASELINE_SELECTED'
        reason = 'CV_SPATIAL_DOT_DEPENDENCY' if mode == 'dependent' else 'CV_SPATIAL_OPERATION_NOT_SUPPORTED'
        assert kernel.block_batching['reason'] == reason
    else:
        _assert_spatial(kernel, direction, factor, 2, 'scf.if' if mode == 'branch' else None)


@triton.jit
def k_products(X, W0, W1, Y0, Y1, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BY_N: tl.constexpr,
               PAIR: tl.constexpr, POINTERS: tl.constexpr, BIAS: tl.constexpr, T: tl.constexpr = 32,
               INTEGER: tl.constexpr = False, SUM: tl.constexpr = False):
    p = tl.program_id(0)
    i, j, r = tl.arange(0, T), tl.arange(0, T), tl.arange(0, T)
    if BY_N:
        j = p * T + j
    else:
        i = p * T + i
    if INTEGER:
        y0 = tl.zeros((T, T), tl.int32)
        y1 = tl.zeros((T, T), tl.int32)
    else:
        y0 = tl.full((T, T), BIAS, tl.float32)
        y1 = tl.full((T, T), -BIAS, tl.float32)
    if POINTERS:
        ai = i[:, None] * K + r[None, :]
        bi = r[:, None] * N + j[None, :]
        if BY_N:
            px, pw0, pw1 = X + bi, W0 + ai, W1 + ai
        else:
            px, pw0, pw1 = X + ai, W0 + bi, W1 + bi
    for t in range(0, K, T):
        k = t + r
        ma = (i[:, None] < M) & (k[None, :] < K)
        mb = (k[:, None] < K) & (j[None, :] < N)
        if not POINTERS:
            ai = i[:, None] * K + k[None, :]
            bi = k[:, None] * N + j[None, :]
            if BY_N:
                px, pw0, pw1 = X + bi, W0 + ai, W1 + ai
            else:
                px, pw0, pw1 = X + ai, W0 + bi, W1 + bi
        if BY_N:
            x = tl.load(px, mb, 0)
            w0 = tl.load(pw0, ma, 0)
            y0 = tl.dot(w0, x, y0, input_precision='ieee', out_dtype=y0.dtype)
            if PAIR:
                w1 = tl.load(pw1, ma, 0)
                y1 = tl.dot(w1, x, y1, input_precision='ieee', out_dtype=y1.dtype)
            if POINTERS:
                px += T * N
                pw0 += T
                pw1 += T
        else:
            x = tl.load(px, ma, 0)
            w0 = tl.load(pw0, mb, 0)
            y0 = tl.dot(x, w0, y0, input_precision='ieee', out_dtype=y0.dtype)
            if PAIR:
                w1 = tl.load(pw1, mb, 0)
                y1 = tl.dot(x, w1, y1, input_precision='ieee', out_dtype=y1.dtype)
            if POINTERS:
                px += T
                pw0 += T * N
                pw1 += T * N
    out = i[:, None] * N + j[None, :]
    mask = (i[:, None] < M) & (j[None, :] < N)
    if SUM:
        tl.store(Y0 + out, y0 + y1, mask)
    else:
        tl.store(Y0 + out, y0, mask)
        if PAIR:
            tl.store(Y1 + out, y1, mask)


def _run_k_products(x, w0, w1, direction, pair, pointers, bias, factor, blocks, sum_products=False):
    by_n = direction == 'n'
    m, k = (w0 if by_n else x).shape
    n = (x if by_n else w0).shape[1]
    y0, y1 = [w.float() @ x.float() if by_n else x.float() @ w.float() for w in (w0, w1)]
    expected = (y0 + y1, None) if sum_products else (y0 + bias, y1 - bias if pair else None)
    args = (x.npu(), w0.npu(), w1.npu())
    buffers, outputs = zip(*[_storage((m, n)) for _ in range(2)])
    for f in (1, factor):
        for out in outputs:
            out.fill_(-12345.)
        kernel = k_products[(blocks, )](*args, *outputs, m, n, k, by_n, pair, pointers, bias,
                                        INTEGER=x.dtype == torch.int8, SUM=sum_products, block_batching_factor=f,
                                        block_batching_axis=0)
        if f == 1:
            assert kernel.metadata.block_batching_factor == 1 and not hasattr(kernel, 'candidate')
        _compare_outputs(buffers, outputs, expected)
    for src, device in zip((x, w0, w1), args):
        assert torch.equal(src, device.cpu())
    return kernel, outputs


@pytest.mark.parametrize('pointers', [True, False])
def test_k_products_distinct_partial_sums(pointers):
    x = torch.ones((64, 63))
    x[32:, :] += 2
    x[:, 32:] += 1
    w0 = torch.ones((63, 32))
    w1 = torch.full_like(w0, 2.)
    w1[32:] = 5
    kernel, (y0, y1) = _run_k_products(x, w0, w1, 'm', True, pointers, 0., 2, 2)
    _assert_spatial(kernel, 'm', 2, 2, 'scf.for')
    assert (y0[0, 0].item(), y1[0, 0].item()) == (94, 374)
    assert (y0[37, 0].item(), y1[37, 0].item()) == (220, 812)


@pytest.mark.parametrize('direction', ['m', 'n'])
@pytest.mark.parametrize('k,pointers,pair,bias,factor,dtype', [
    (0, True, False, 3., 2, torch.float32),
    (1, False, True, 0., 2, torch.float32),
    (31, True, True, 0., 2, torch.float32),
    (32, True, True, 0., 4, torch.float32),
    (33, True, False, 3., 2, torch.float32),
    (63, False, True, 0., 4, torch.float32),
    (64, True, True, 0., 2, torch.bfloat16),
    (65, True, True, 0., 4, torch.float32),
    (97, False, False, -2., 2, torch.float32),
    (129, True, True, 0., 2, torch.float16),
])
def test_k_loop_products(direction, k, pointers, pair, bias, factor, dtype):
    x, w0, w1 = _random_operands(direction, k, dtype)
    kernel, _ = _run_k_products(x, w0, w1, direction, pair, pointers, bias, factor, 4)
    if k == 0:
        # The frontend deletes the entire loop. No matrix product reaches CV.
        assert 'tt.dot' not in kernel.block_batching['operations']
    else:
        _assert_spatial(kernel, direction, factor, 1 + int(pair), 'scf.for' if k > 32 else None)


@pytest.mark.parametrize('direction', ['m', 'n'])
@pytest.mark.parametrize('k,dtype', [(31, torch.int8), (65, torch.int8), (31, torch.float32), (65, torch.float16)])
def test_sum_of_accumulated_products(direction, k, dtype):
    # A single trip disappears during inlining. Combine then folds the add
    # into C. A multi-trip loop must instead keep two distinct recurrences.
    operands = _random_operands(direction, k, dtype)
    kernel, _ = _run_k_products(*operands, direction, True, True, 0., 2, 4, sum_products=True)
    _assert_spatial(kernel, direction, 2, 2, 'scf.for' if k > 32 else None, 'i32' if dtype == torch.int8 else 'f32')
