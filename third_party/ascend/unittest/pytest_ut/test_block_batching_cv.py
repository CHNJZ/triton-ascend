# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU-only tests of CV projection, probe/commit and memory obligations."""
import json

import pytest
from triton._C.libtriton import ascend
from block_batching_test_utils import assign_npu, check_guard, cv_ir, ops_by_name, parse  # noqa: F401 - fixture

pytestmark = pytest.mark.backend('native')

_DOT_TYPE = 'tensor<4x4xf32> * tensor<4x4xf32> -> tensor<4x4xf32>'
_PTR = 'tensor<4x4x!tt.ptr<f32>>'


def _probe_and_rewrite(tmp_path, source, factor=2):
    mod = parse(tmp_path, source)
    assert mod.verify()
    before = str(mod)
    probe = ascend.passes.ttir.analyze_block_batching(mod, factor, 0, True)
    assert str(mod) == before
    result = ascend.passes.ttir.rewrite_block_batching(mod, factor, 0, 'semantic_only', True, None)
    assert mod.verify()
    if result['compile_status'] == 'REJECTED':
        assert str(mod) == before
        assert probe['compile_status'] == 'REJECTED', probe
        assert result['reason'] == probe['reason']
    else:
        assert result['compile_status'] == 'REWRITTEN', result
        assert probe['compile_status'] == 'ANALYZED', probe
        assert result['selected_axis'] == 0
    return mod, result


def _independent(direction='m', epilogue=False):
    source = cv_ir(f'spatial-{direction}').split('    tt.store %cp, %dot')[0]
    source = source.replace('%limit: i32)', '%limit: i32, %w: !tt.ptr<f32>, %out: !tt.ptr<f32>)')
    offset, operands = ('%boff', '%a, %weight') if direction == 'm' else ('%aoff', '%weight, %b')
    source += f"""
    %wp = tt.splat %w : !tt.ptr<f32> -> {_PTR}
    %weights = tt.addptr %wp, {offset} : {_PTR}, tensor<4x4xi32>
    %weight = tt.load %weights : {_PTR}
    %other = tt.dot {operands}, %zero, inputPrecision = ieee : {_DOT_TYPE}
"""
    if epilogue:
        source += f"""
    %sum = arith.addf %dot, %other : tensor<4x4xf32>
    tt.store %cp, %sum, %mask : {_PTR}
"""
    else:
        source += f"""
    %yp2 = tt.splat %out : !tt.ptr<f32> -> {_PTR}
    %out2 = tt.addptr %yp2, %coff : {_PTR}, tensor<4x4xi32>
    tt.store %cp, %dot, %mask : {_PTR}
    tt.store %out2, %other, %mask : {_PTR}
"""
    return source + '    tt.return\n  }\n}'


@pytest.mark.parametrize('direction', ['m', 'n'])
@pytest.mark.parametrize('epilogue', [True, False])
@pytest.mark.parametrize('factor', [2, 4, 8])
def test_independent_dot_bindings(tmp_path, direction, epilogue, factor):
    mod, report = _probe_and_rewrite(tmp_path, _independent(direction, epilogue), factor)
    assert report['cv_lowering'] == f'{direction}_concat_matmul', report
    ops = ops_by_name(mod)
    a, b, weight = ops['tt.load']
    first, second = ops['tt.dot']
    shared = int(direction == 'n')
    assert first.get_operand(0).id() == a.get_result(0).id()
    assert first.get_operand(1).id() == b.get_result(0).id()
    assert first.get_operand(shared).id() == second.get_operand(shared).id()
    assert second.get_operand(1 - shared).id() == weight.get_result(0).id()
    assert first.get_operand(2).id() == second.get_operand(2).id()
    shape = f'{factor * 4}x4' if direction == 'm' else f'4x{factor * 4}'
    left, right = (shape, '4x4') if direction == 'm' else ('4x4', shape)
    expected = f'tensor<{left}xf32> * tensor<{right}xf32> -> tensor<{shape}xf32>'
    assert str(mod).count(expected) == 2

    outputs = [first, second]
    if epilogue:
        add, = ops['arith.addf']
        assert [add.get_operand(i).id() for i in range(2)] == [dot.get_result(0).id() for dot in outputs]
        outputs = [add]
    assert len(ops['tt.store']) == len(outputs)
    for store, value in zip(ops['tt.store'], outputs):
        assert store.get_operand(1).id() == value.get_result(0).id()
        assert store.get_operand(2).id() == ops['tt.store'][0].get_operand(2).id()

    guard = json.loads(report['guard_json'])
    assert len(guard['accesses']) == 3 + len(outputs)
    args = [0x10000, 0x20000, 0x30000, factor * 4 - 1, 0x40000, 0x50000]
    grid = (factor, 1, 1)
    assert check_guard(guard, args, grid, factor) == (True, 'PROVEN_AT_RUNTIME')
    if not epilogue:
        for offset in (0, 4):
            alias = args[:-1] + [args[2] + offset]
            assert check_guard(guard, alias, grid, factor) == (False, 'WRITE_ALIAS')
    args[4] = args[2]
    assert check_guard(guard, args, grid, factor) == (False, 'WRITE_ALIAS')


def test_three_dots_share_an_epilogue(tmp_path):
    source = _independent(epilogue=True).replace(
        '    tt.store %cp, %sum', f"""
    %third = tt.dot %a, %weight, %zero : {_DOT_TYPE}
    %total = arith.addf %sum, %third : tensor<4x4xf32>
    tt.store %cp, %total""")
    mod, report = _probe_and_rewrite(tmp_path, source)
    assert report['cv_lowering'] == 'm_concat_matmul'
    ops = ops_by_name(mod)
    assert len(ops['tt.dot']) == 3 and len(ops['tt.load']) == 3
    assert len(ops['tt.store']) == 1


def test_only_a_proven_product_sum_can_keep_the_folded_c_edge(tmp_path):
    from triton._C.libtriton import ir, passes

    independent = _independent(epilogue=True)
    mod = parse(tmp_path, independent)
    source_sum = ascend.passes.ttir.capture_cv_products(mod)
    assert source_sum
    pm = ir.pass_manager(mod.context)
    passes.ttir.add_combine(pm)
    pm.run(mod, 'test_fold_dot_sum')
    assert mod.verify()
    assert not ascend.passes.ttir.capture_cv_products(mod)
    d0, d1 = ops_by_name(mod)['tt.dot']
    assert d1.get_operand(2).id() == d0.get_result(0).id()
    # Without the pre-combine evidence this is a true C dependence.
    before = str(mod)
    rewrite = ascend.passes.ttir.rewrite_block_batching
    declined = rewrite(mod, 2, 0, 'semantic_only', True, None)
    assert declined['reason'] == 'CV_SPATIAL_DOT_DEPENDENCY'
    assert str(mod) == before
    with pytest.raises(TypeError):
        rewrite(mod, 2, 0, 'semantic_only', True, None, cv_products=True)
    with pytest.raises(ValueError, match='different module'):
        rewrite(parse(tmp_path, independent), 2, 0, 'semantic_only', True, None, cv_products=source_sum)
    probe = ascend.passes.ttir.analyze_block_batching(mod, 2, 0, True, cv_products=source_sum)
    assert probe['compile_status'] == 'ANALYZED'
    assert str(mod) == before
    result = rewrite(mod, 2, 0, 'semantic_only', True, None, cv_products=source_sum)
    assert result['cv_lowering'] == 'm_concat_matmul', result
    d0, d1 = ops_by_name(mod)['tt.dot']
    assert d1.get_operand(2).id() == d0.get_result(0).id()
    assert mod.verify()


@pytest.mark.parametrize('mode', ['after_cast', 'three'])
def test_product_sum_with_more_than_a_direct_add(tmp_path, mode):
    from triton._C.libtriton import ir, passes
    source = _independent(epilogue=True)
    if mode == 'after_cast':
        source = source.replace(
            '%sum = arith.addf %dot,', '''%int = arith.fptosi %dot : tensor<4x4xf32> to tensor<4x4xi32>
    %float = arith.sitofp %int : tensor<4x4xi32> to tensor<4x4xf32>
    %sum = arith.addf %float,''')
    else:
        source = source.replace(
            '    tt.store %cp, %sum', f'''    %neg = arith.negf %weight : tensor<4x4xf32>
    %third = tt.dot %a, %neg, %zero : {_DOT_TYPE}
    %total = arith.addf %sum, %third : tensor<4x4xf32>
    tt.store %cp, %total''')
    mod = parse(tmp_path, source)
    products = ascend.passes.ttir.capture_cv_products(mod)
    assert products is not None
    pm = ir.pass_manager(mod.context)
    passes.ttir.add_combine(pm)
    pm.run(mod, 'normalize_sums')
    result = ascend.passes.ttir.rewrite_block_batching(mod, 2, 0, 'semantic_only', True, None, cv_products=products)
    assert result['cv_lowering'] == 'm_concat_matmul', result
    ops = ops_by_name(mod)
    assert len(ops['tt.dot']) == (3 if mode == 'three' else 2)
    if mode == 'after_cast':
        assert ops['tt.dot'][1].get_operand(2).id() == ops['arith.sitofp'][0].get_result(0).id()
    assert mod.verify()


def test_nonzero_accumulator_is_not_a_zero_initialized_product_sum(tmp_path):
    source = _independent(epilogue=True).replace('dense<0.0> : tensor<4x4xf32>', 'dense<1.0> : tensor<4x4xf32>')
    assert not ascend.passes.ttir.capture_cv_products(parse(tmp_path, source))


@pytest.mark.parametrize('input_kind', ['lhs', 'rhs', 'accumulator', 'transpose', 'cast', 'pointwise'])
def test_dot_data_dependence_is_transactional(tmp_path, input_kind):
    setup, operand = {
        'lhs': ('', '%dot, %weight, %zero'),
        'rhs': ('', '%a, %dot, %zero'),
        'accumulator': ('', '%a, %weight, %dot'),
        'transpose':
        ('%v = tt.trans %dot {order = array<i32: 1, 0>} : tensor<4x4xf32> -> tensor<4x4xf32>', '%v, %weight, %zero'),
        'cast': ('%f = arith.truncf %dot : tensor<4x4xf32> to tensor<4x4xf16>\n'
                 '    %v = arith.extf %f : tensor<4x4xf16> to tensor<4x4xf32>', '%v, %weight, %zero'),
        'pointwise': ('%v = arith.addf %dot, %a : tensor<4x4xf32>', '%v, %weight, %zero'),
    }[input_kind]
    source = _independent().replace('%other = tt.dot %a, %weight, %zero', f'{setup}\n    %other = tt.dot {operand}')
    assert ascend.passes.ttir.capture_cv_products(parse(tmp_path, source)) is None
    _, report = _probe_and_rewrite(tmp_path, source)
    assert report['reason'] == 'CV_SPATIAL_DOT_DEPENDENCY', report


@pytest.mark.parametrize('mutation,reason', [
    ('opposite', 'CV_SPATIAL_MIXED_AXES'),
    ('batch', 'CV_SPATIAL_MIXED_AXES'),
    ('write_read', 'UNPROVEN_MEMORY_NONINTERFERENCE'),
    ('two_writes', 'UNPROVEN_MEMORY_NONINTERFERENCE'),
    ('uniform_store', 'CV_SPATIAL_STORE_NOT_CONCATENATED'),
])
def test_all_dots_and_outputs_must_agree(tmp_path, mutation, reason):
    original = _independent()
    source = {
        'opposite':
        original.replace('tt.dot %a, %weight', 'tt.dot %weight, %a'),
        'batch':
        original.replace('tt.dot %a, %weight', 'tt.dot %a, %a'),
        'write_read':
        original.replace('    tt.store %cp, %dot, %mask : ' + _PTR, '').replace(
            '%other = tt.dot %a,', f'tt.store %cp, %dot, %mask : {_PTR}\n'
            f'    %reload = tt.load %cp, %mask, %zero : {_PTR}\n    %other = tt.dot %reload,'),
        'two_writes':
        original.replace('tt.splat %out :', 'tt.splat %z :'),
        'uniform_store':
        original.replace('%yp2, %coff', '%yp2, %boff'),
    }[mutation]
    _, report = _probe_and_rewrite(tmp_path, source)
    assert report['reason'] == reason, report


def _k_loop(direction='m', k=7, step=4, lower=0):
    # Two accumulators and three input pointers. The output is placed at a
    # different root for each dot. Index offsets are in elements, not bytes.
    source = _independent(direction).split('    %a = tt.load')[0]
    delta, offset, other_inputs, extra_mask = ('%db', '%boff', '%a, %w1',
                                               '%mb') if direction == 'm' else ('%da', '%aoff', '%w1, %b', '%ma')
    return source + f"""
    %wp = tt.splat %w : !tt.ptr<f32> -> {_PTR}
    %weights = tt.addptr %wp, {offset} : {_PTR}, tensor<4x4xi32>
    %yp2 = tt.splat %out : !tt.ptr<f32> -> {_PTR}
    %out2 = tt.addptr %yp2, %coff : {_PTR}, tensor<4x4xi32>
    %init = arith.constant dense<0.0> : tensor<4x4xf32>
    %lb = arith.constant {lower} : i32
    %ub = arith.constant {k} : i32
    %step = arith.constant {step} : i32
    %da = arith.constant dense<4> : tensor<4x4xi32>
    %db = arith.constant dense<256> : tensor<4x4xi32>
    %final:5 = scf.for %iv = %lb to %ub step %step
        iter_args(%s0 = %zero, %s1 = %init, %pa = %ap, %pb = %bp, %pw = %weights)
        -> (tensor<4x4xf32>, tensor<4x4xf32>, {_PTR}, {_PTR}, {_PTR}) : i32 {{
      %kv = tt.splat %iv : i32 -> tensor<4xi32>
      %ki = arith.addi %kv, %range : tensor<4xi32>
      %klin = tt.splat %ub : i32 -> tensor<4xi32>
      %valid = arith.cmpi slt, %ki, %klin : tensor<4xi32>
      %row = tt.expand_dims %valid {{axis = 0 : i32}} : tensor<4xi1> -> tensor<1x4xi1>
      %col = tt.expand_dims %valid {{axis = 1 : i32}} : tensor<4xi1> -> tensor<4x1xi1>
      %ma = tt.broadcast %row : tensor<1x4xi1> -> tensor<4x4xi1>
      %mb = tt.broadcast %col : tensor<4x1xi1> -> tensor<4x4xi1>
      %a = tt.load %pa, %ma, %zero : {_PTR}
      %b = tt.load %pb, %mb, %zero : {_PTR}
      %w1 = tt.load %pw, {extra_mask}, %zero : {_PTR}
      %y0 = tt.dot %a, %b, %s0 : {_DOT_TYPE}
      %y1 = tt.dot {other_inputs}, %s1 : {_DOT_TYPE}
      %an = tt.addptr %pa, %da : {_PTR}, tensor<4x4xi32>
      %bn = tt.addptr %pb, %db : {_PTR}, tensor<4x4xi32>
      %wn = tt.addptr %pw, {delta} : {_PTR}, tensor<4x4xi32>
      scf.yield %y0, %y1, %an, %bn, %wn : tensor<4x4xf32>, tensor<4x4xf32>, {_PTR}, {_PTR}, {_PTR}
    }}
    tt.store %cp, %final#0, %mask : {_PTR}
    tt.store %out2, %final#1, %mask : {_PTR}
    tt.return
  }}
}}"""


@pytest.mark.parametrize('direction', ['m', 'n'])
@pytest.mark.parametrize('factor', [2, 4])
@pytest.mark.parametrize('k', [0, 1, 3, 4, 5, 7, 8, 13, 63])
def test_k_loop_slot_bindings_and_trip_domain(tmp_path, direction, factor, k):
    mod, report = _probe_and_rewrite(tmp_path, _k_loop(direction, k), factor)
    assert report['cv_lowering'] == f'{direction}_concat_matmul_uniform_control', report
    ops = ops_by_name(mod)
    loop, = ops['scf.for']
    end, = ops['scf.yield']
    assert len(ops['tt.dot']) == len(ops['tt.store']) == 2
    assert len(ops['tt.load']) == 3
    block = end.get_block()
    assert loop.get_operand(3).id() != loop.get_operand(4).id()
    for i, (dot, store) in enumerate(zip(ops['tt.dot'], ops['tt.store'])):
        assert dot.get_operand(2).id() == block.arg(i + 1).id()
        assert end.get_operand(i).id() == dot.get_result(0).id()
        assert store.get_operand(1).id() == loop.get_result(i).id()
    advances = [op for op in ops['tt.addptr'] if op.get_block().id() == block.id()]
    assert len(advances) == 3
    for slot, (ld, add) in enumerate(zip(ops['tt.load'], advances), 2):
        assert ld.get_operand(0).id() == add.get_operand(0).id() == block.arg(slot + 1).id()
        assert end.get_operand(slot).id() == add.get_result(0).id()
    iv_mul, = [op for op in ops['arith.muli'] if op.get_block().id() == block.id()]
    assert iv_mul.get_operand(0).id() == block.arg(0).id()
    assert any(op.get_operand(0).id() == iv_mul.get_result(0).id() for op in ops['tt.splat'])
    guard = json.loads(report['guard_json'])
    assert len(guard['accesses']) == 5
    for access in guard['accesses'][:3]:
        domain, = access['loops']
        assert domain['lower'] == ['const', 0, 32]
        assert domain['upper'] == ['const', (k + 3) // 4, 32]
        assert domain['step'] == ['const', 1, 32]
    args = [0x10000, 0x20000, 0x30000, factor * 4, 0x40000, 0x50000]
    assert check_guard(guard, args, (factor, 1, 1), factor) == (True, 'PROVEN_AT_RUNTIME')


@pytest.mark.parametrize('mutation', [
    'upper', 'step', 'lower', 'overflow', 'negative', 'varying', 'cross_pointer', 'cross_yield', 'not_k_tile', 'nonzero'
])
def test_unsafe_k_normalization_preserves_source(tmp_path, mutation):
    source = {
        'upper':
        _k_loop().replace('to %ub step', 'to %limit step'),
        'step':
        _k_loop().replace('step %step', 'step %limit'),
        'lower':
        _k_loop(lower=1),
        'overflow':
        _k_loop(k=2**31 - 1),
        'negative':
        _k_loop(k=-1),
        'varying':
        _k_loop().replace(
            '%an = tt.addptr %pa, %da', '''%delta = arith.fptosi %a : tensor<4x4xf32> to tensor<4x4xi32>
      %an = tt.addptr %pa, %delta'''),
        'cross_pointer':
        _k_loop().replace('scf.yield %y0, %y1, %an, %bn', 'scf.yield %y0, %y1, %bn, %an'),
        'cross_yield':
        _k_loop().replace('scf.yield %y0, %y1', 'scf.yield %y1, %y0'),
        'not_k_tile':
        _k_loop(step=3),
        'nonzero':
        _k_loop().replace('%init = arith.constant dense<0.0>', '%init = arith.constant dense<3.0>'),
    }[mutation]
    _, report = _probe_and_rewrite(tmp_path, source)
    assert report['compile_status'] == 'REJECTED', report


@pytest.mark.parametrize('mutation,reason', [
    ('swapped', 'CV_SPATIAL_DOT_RECURRENCE_NOT_PROVEN'),
    ('same_slot', 'CV_SPATIAL_DOT_RECURRENCE_NOT_PROVEN'),
    ('other_matrix', 'CV_SPATIAL_DOT_DEPENDENCY'),
    ('previous_round', 'CV_SPATIAL_DOT_DEPENDENCY'),
    ('nonzero', 'CV_SPATIAL_MULTIDOT_NONZERO_INIT'),
])
def test_loop_dependence_keeps_independent_programs(tmp_path, mutation, reason):
    # The unit-step loop is already supported by static cloning. Declining
    # spatial fusion must not discard that safe alternative.
    source = _k_loop(step=1, k=2)
    target = 'tt.dot %a, %w1, %s1'
    source = {
        'swapped': source.replace('scf.yield %y0, %y1', 'scf.yield %y1, %y0'),
        'same_slot': source.replace(target, 'tt.dot %a, %w1, %s0'),
        'other_matrix': source.replace(target, 'tt.dot %y0, %w1, %s1'),
        'previous_round': source.replace(target, 'tt.dot %s0, %w1, %s1'),
        'nonzero': source.replace('%init = arith.constant dense<0.0>', '%init = arith.constant dense<3.0>'),
    }[mutation]
    mod, report = _probe_and_rewrite(tmp_path, source)
    assert report['cv_lowering'] == 'static_uniform_control_lanes_v1', report
    assert json.loads(report['guard_json'])['cv_loop_fusion_rejection'] == reason
    ops = ops_by_name(mod)
    assert len(ops['scf.for']) == 2
    assert len(ops['tt.dot']) == len(ops['tt.store']) == 4
    assert 'tensor<8x4xf32>' not in str(mod)


@pytest.mark.parametrize('direction', ['m', 'n'])
@pytest.mark.parametrize('condition', ['%limit', '%p'])
def test_uniform_branch_after_top_level_products(tmp_path, direction, condition):
    src = _independent(direction).replace(
        '    tt.store %cp, %dot,', '''    %z0 = arith.constant 0 : i32
    %cond = arith.cmpi sgt, %limit, %z0 : i32
    %pair:2 = scf.if %cond -> (tensor<4x4xf32>, tensor<4x4xf32>) {
      scf.yield %dot, %other : tensor<4x4xf32>, tensor<4x4xf32>
    } else {
      scf.yield %other, %dot : tensor<4x4xf32>, tensor<4x4xf32>
    }
    tt.store %cp, %pair#0,''').replace('tt.store %out2, %other,', 'tt.store %out2, %pair#1,')
    mod, report = _probe_and_rewrite(tmp_path, src.replace('sgt, %limit', 'sgt, ' + condition))
    if condition == '%p':
        assert report['reason'] == 'VARYING_CONTROL_CONDITION'
        return
    assert report['cv_lowering'] == f'{direction}_concat_matmul_uniform_control', report
    ops = ops_by_name(mod)
    branch, = ops['scf.if']
    assert len(ops['scf.yield']) == len(ops['tt.dot']) == len(ops['tt.store']) == 2
    for index, store in enumerate(ops['tt.store']):
        assert store.get_operand(1).id() == branch.get_result(index).id()
    for side, end in enumerate(ops['scf.yield']):
        for index in range(2):
            assert end.get_operand(index).id() == ops['tt.dot'][index ^ side].get_result(0).id()


def test_k_loop_i64_preserves_induction_width(tmp_path):
    src = _k_loop().replace('%lb = arith.constant 0 : i32', '%lb = arith.constant 0 : i64').replace(
        '%ub = arith.constant 7 : i32', '%ub = arith.constant 7 : i64\n    %limit32 = arith.constant 7 : i32')
    src = src.replace('%step = arith.constant 4 : i32',
                      '%step = arith.constant 4 : i64').replace(') : i32 {', ') : i64 {')
    src = src.replace('%kv = tt.splat %iv :', '%iv32 = arith.trunci %iv : i64 to i32\n      %kv = tt.splat %iv32 :')
    mod, report = _probe_and_rewrite(tmp_path, src.replace('%klin = tt.splat %ub :', '%klin = tt.splat %limit32 :'))
    assert report['cv_lowering'] == 'm_concat_matmul_uniform_control'
    domain, = json.loads(report['guard_json'])['accesses'][0]['loops']
    assert domain['upper'] == ['const', 2, 64] and domain['step'] == ['const', 1, 64]
    ops = ops_by_name(mod)
    trunc, = ops['arith.trunci']
    assert any(trunc.get_operand(0).id() == mul.get_result(0).id() for mul in ops['arith.muli'])
