// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "TritonToGraph/BlockBatching/CVMemory.h"
#include "TritonToGraph/BlockBatching/CVRewriteVerifier.h"
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::cfg {
namespace {
bool isInteger(Value value, int64_t expected) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  if (auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue()))
    return dense.isSplat() &&
           dense.getSplatValue<APInt>() == static_cast<uint64_t>(expected);
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  return integer && integer.getInt() == expected;
}

bool isGroupBase(Value base, int axis, int64_t factor) {
  auto mul = base.getDefiningOp<arith::MulIOp>();
  if (!mul || !base.getType().isInteger(64) || !isInteger(mul.getRhs(), factor))
    return false;
  auto ext = mul.getLhs().getDefiningOp<arith::ExtSIOp>();
  if (!ext)
    return false;
  auto group = ext->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
  return group && static_cast<int>(group.getAxis()) == axis;
}

// Compare the actual clone in source order, rebuilding the correspondence
// independently of IRMapping used by clone(). Recurse into branches, loops and
// combiners, where an operand may refer to a block argument or an outer value.
struct StaticLane {
  triton::FuncOp function;
  unsigned originalArgCount;
  int axis;
  Value pid;
  IRMapping values;

  bool matches(Operation *source, Operation *&cursor) {
    if (auto query = dyn_cast<triton::GetProgramIdOp>(source);
        query && static_cast<int>(query.getAxis()) == axis) {
      values.map(query.getResult(), pid);
      return true;
    }
    if (auto query = dyn_cast<triton::GetNumProgramsOp>(source)) {
      values.map(query.getResult(),
                 function.getArgument(originalArgCount +
                                      static_cast<int>(query.getAxis())));
      return true;
    }
    Operation *copy = cursor;
    if (!copy || copy->getName() != source->getName() ||
        copy->getAttrDictionary() != source->getAttrDictionary() ||
        !llvm::equal(copy->getResultTypes(), source->getResultTypes()) ||
        copy->getNumOperands() != source->getNumOperands() ||
        copy->getNumRegions() != source->getNumRegions())
      return false;
    for (auto [old, operand] :
         llvm::zip(source->getOperands(), copy->getOperands()))
      if (values.lookupOrNull(old) != operand)
        return false;
    if (!matchesNested(source, copy))
      return false;
    values.map(source->getResults(), copy->getResults());
    cursor = copy->getNextNode();
    return true;
  }

  bool matchesNested(Operation *source, Operation *copy) {
    for (auto [before, after] :
         llvm::zip(source->getRegions(), copy->getRegions())) {
      if (before.getBlocks().size() != after.getBlocks().size())
        return false;
      for (auto [from, to] : llvm::zip(before, after)) {
        if (!llvm::equal(from.getArgumentTypes(), to.getArgumentTypes()))
          return false;
        values.map(from.getArguments(), to.getArguments());
        Operation *next = to.empty() ? nullptr : &to.front();
        for (Operation &op : from)
          if (!matches(&op, next))
            return false;
        if (next)
          return false;
      }
    }
    return true;
  }
};

template <typename Op> Op take(Operation *&cursor) {
  auto current = dyn_cast_or_null<Op>(cursor);
  if (current)
    cursor = cursor->getNextNode();
  return current;
}

// The transpose lowering permutes the pure address/mask DAG, then transposes
// the loaded value back. Follow that permutation all the way to SSA leaves.
// In particular, identical tensor shapes alone cannot prove a square tile.
bool matchesPermutation(Value expected, Value actual, ArrayRef<int32_t> order,
                        unsigned &budget) {
  auto type = dyn_cast<RankedTensorType>(expected.getType());
  if (!type)
    return expected == actual;
  if (!budget)
    return false;
  --budget;
  if (llvm::all_of(llvm::enumerate(order), [](auto item) {
        return item.index() == static_cast<unsigned>(item.value());
      }))
    return expected == actual;
  auto target = dyn_cast<RankedTensorType>(actual.getType());
  if (!target || type.getRank() != static_cast<int64_t>(order.size()) ||
      target.getRank() != type.getRank() ||
      target.getElementType() != type.getElementType())
    return false;
  for (auto [index, axis] : llvm::enumerate(order))
    if (target.getDimSize(index) != type.getDimSize(axis))
      return false;

  Operation *before = expected.getDefiningOp();
  Operation *after = actual.getDefiningOp();
  if (!before || !after)
    return false;
  if (auto trans = dyn_cast<triton::TransOp>(before)) {
    SmallVector<int32_t> composed;
    for (int axis : order)
      composed.push_back(trans.getOrder()[axis]);
    return matchesPermutation(trans.getSrc(), actual, composed, budget);
  }
  if (before->getName() != after->getName() ||
      before->getNumOperands() != after->getNumOperands())
    return false;
  if (auto constant = dyn_cast<arith::ConstantOp>(before)) {
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    return dense && dense.isSplat() &&
           dense.reshape(target) == cast<arith::ConstantOp>(after).getValue();
  }
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(before)) {
    auto mapped = cast<triton::ExpandDimsOp>(after);
    SmallVector<int32_t> inner;
    for (auto [index, axis] : llvm::enumerate(order)) {
      if (axis != expand.getAxis())
        inner.push_back(axis - (axis > expand.getAxis()));
      else if (index != static_cast<unsigned>(mapped.getAxis()))
        return false;
    }
    return matchesPermutation(expand.getSrc(), mapped.getSrc(), inner, budget);
  }
  if (before->getAttrDictionary() != after->getAttrDictionary())
    return false;
  for (auto [a, b] : llvm::zip(before->getOperands(), after->getOperands()))
    if (!matchesPermutation(a, b, order, budget))
      return false;
  return true;
}

bool matchesLanePids(Value value, const BatchPlan &plan) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  auto base = add.getLhs().getDefiningOp<triton::SplatOp>();
  auto range = add.getRhs().getDefiningOp<triton::MakeRangeOp>();
  if (!base || !range || range.getStart() != 0 ||
      range.getEnd() != plan.factor())
    return false;
  auto trunc = base.getSrc().getDefiningOp<arith::TruncIOp>();
  return trunc && trunc.getType().isInteger(32) &&
         isGroupBase(trunc->getOperand(0), plan.axis(), plan.factor());
}

struct MatrixBatch {
  triton::FuncOp function;
  unsigned originalArgCount;
  Value lanePids;
  const BatchRewriteWorkspace &workspace;
  const BatchPlan &plan;
  const CVBatchPlan *batch;

  bool matchesType(Type source, Type generated) const {
    auto type = dyn_cast<RankedTensorType>(generated);
    if (!type || type.getEncoding() || type.getRank() < 1 ||
        type.getDimSize(0) != plan.factor())
      return false;
    if (auto tensor = dyn_cast<RankedTensorType>(source))
      return type.getElementType() == tensor.getElementType() &&
             type.getShape().drop_front() == tensor.getShape();
    return type.getRank() == 1 && type.getElementType() == source;
  }

  // Check intermediate shapes as well as the final dot. A reshape may
  // otherwise fold lanes into a matrix dimension and restore the original
  // shape only after an intervening transpose or reduction.
  bool matchesBinding(Value source) const {
    auto binding = workspace.generatedBinding(source);
    if (!binding.value || !workspace.known(source) ||
        binding.varying != workspace.isVarying(source))
      return false;
    return binding.varying
               ? matchesType(source.getType(), binding.value.getType())
               : source.getType() == binding.value.getType();
  }

  // An operand is either the original binding, or a uniform value lifted
  // over the lane dimension. For a reordered load the leading lane dimension
  // stays fixed and both address and predicate must follow the same order.
  bool operand(Value old, Value actual, bool transposed = false) const {
    if (!old || !actual)
      return !old && !actual;
    auto binding = workspace.generatedBinding(old);
    Value bound = binding.value;
    if (!bound)
      return false;
    unsigned budget = 4096; // Same tensor-node bound as permuteAddress.
    if (bound.getType() == actual.getType() || (transposed && binding.varying))
      return transposed ? matchesPermutation(bound, actual, {0, 2, 1}, budget)
                        : bound == actual;
    if (!isa<RankedTensorType>(bound.getType())) {
      auto splat = actual.getDefiningOp<triton::SplatOp>();
      return splat && splat.getSrc() == bound;
    }
    auto broadcast = actual.getDefiningOp<triton::BroadcastOp>();
    // A varying scalar splat expands only trailing singleton dimensions.
    if (binding.varying) {
      if (broadcast)
        actual = broadcast.getSrc();
      while (actual != bound) {
        auto expand = actual.getDefiningOp<triton::ExpandDimsOp>();
        if (!expand ||
            expand.getAxis() !=
                cast<RankedTensorType>(actual.getType()).getRank() - 1)
          return false;
        actual = expand.getSrc();
      }
      return true;
    }
    if (!broadcast)
      return false;
    auto expand = broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
    if (!expand || expand.getAxis() != 0)
      return false;
    return transposed
               ? matchesPermutation(bound, expand.getSrc(), {1, 0}, budget)
               : bound == expand.getSrc();
  }

  bool matchesDot(triton::DotOp dot, Operation *actual) const {
    auto batch = dyn_cast_or_null<triton::DotOp>(actual);
    if (!batch ||
        batch.getResult() != workspace.lookupGenerated(dot.getResult()) ||
        dot->getAttrDictionary() != batch->getAttrDictionary() ||
        !matchesType(dot.getType(), batch.getType()))
      return false;
    // Check A, B and the accumulator separately, including their SSA origins.
    // Exchanging two same-shaped matrix operands must fail this check.
    for (auto [old, value] :
         llvm::zip(dot->getOperands(), batch->getOperands()))
      if (!matchesType(old.getType(), value.getType()) || !operand(old, value))
        return false;
    return true;
  }

  bool matchesAccess(Operation *source, Operation *actual) const {
    auto id = workspace.sourceIDsByOp().find(source);
    if (!actual || id == workspace.sourceIDsByOp().end() ||
        id->second >= plan.effects().size() ||
        id->second >= workspace.semanticAccesses.size() ||
        workspace.semanticAccesses[id->second] != actual)
      return false;
    auto rule = plan.effects()[id->second].rule;
    if (auto store = dyn_cast<triton::StoreOp>(source)) {
      auto target = dyn_cast<triton::StoreOp>(actual);
      return target && rule == BatchEffectRule::SupportedEffect &&
             store.getCache() == target.getCache() &&
             store.getEvict() == target.getEvict() &&
             store.getBoundaryCheck() == target.getBoundaryCheck() &&
             matchesType(store.getValue().getType(),
                         target.getValue().getType()) &&
             operand(store.getPtr(), target.getPtr()) &&
             operand(store.getMask(), target.getMask()) &&
             operand(store.getValue(), target.getValue());
    }
    auto load = cast<triton::LoadOp>(source);
    auto target = dyn_cast<triton::LoadOp>(actual);
    if (!target || load.getCache() != target.getCache() ||
        load.getEvict() != target.getEvict() ||
        load.getIsVolatile() != target.getIsVolatile() ||
        load->getAttr("was_bool_to_int8") !=
            target->getAttr("was_bool_to_int8") ||
        load.getBoundaryCheck() != target.getBoundaryCheck() ||
        load.getPadding() != target.getPadding())
      return false;
    auto binding = workspace.generatedBinding(load.getResult());
    if (rule != (load.getIsVolatile() ? BatchEffectRule::PreserveVolatile
                 : binding.varying    ? BatchEffectRule::ReplicateEffect
                                      : BatchEffectRule::ShareInvariantLoad))
      return false;
    if (!binding.varying)
      return target.getResult() == binding.value &&
             operand(load.getPtr(), target.getPtr()) &&
             operand(load.getMask(), target.getMask()) &&
             operand(load.getOther(), target.getOther());
    bool transposed = batch && batch->loadsToTranspose.contains(source);
    if (!transposed && binding.value != target.getResult())
      return false;
    if (transposed) {
      auto trans = binding.value.getDefiningOp<triton::TransOp>();
      if (load.getIsVolatile() || !trans ||
          trans.getSrc() != target.getResult() ||
          trans.getOrder() != ArrayRef<int32_t>({0, 2, 1}))
        return false;
    }
    if (!operand(load.getPtr(), target.getPtr(), transposed) ||
        !operand(load.getMask(), target.getMask(), transposed))
      return false;
    // A masked load with no source 'other' has an undefined inactive value.
    // The direct lowering materializes zero; the transpose keeps it absent.
    if (load.getMask() && !load.getOther() && !transposed)
      return isCVZero(target.getOther());
    return operand(load.getOther(), target.getOther(), transposed);
  }

  // Sanitized operands of full CV groups are exactly the true inputs. Do
  // not trust the marker without proving that every lane remains active.
  bool input(Value old, Value actual) const {
    if (auto select = actual.getDefiningOp<arith::SelectOp>();
        select && select->hasAttr(kBatchSafeInputAttr)) {
      if (!isInteger(select.getCondition(), 1))
        return false;
      actual = select.getTrueValue();
    }
    return operand(old, actual);
  }

  bool matchesPeriod(Operation *source, Value result) const {
    int64_t divisor = batch ? batch->divisors.lookup(source) : 0;
    if (!divisor)
      return false;
    if (isa<arith::RemSIOp>(source)) {
      auto add = result.getDefiningOp<arith::AddIOp>();
      if (!add ||
          add.getRhs() != lanePids.getDefiningOp<arith::AddIOp>().getRhs())
        return false;
      result = add.getLhs();
    }
    auto splat = result.getDefiningOp<triton::SplatOp>();
    auto *scalar = splat ? splat.getSrc().getDefiningOp() : nullptr;
    if (!scalar || scalar->getName() != source->getName())
      return false;
    auto base = scalar->getOperand(0).getDefiningOp<arith::MulIOp>();
    if (!base || !isInteger(scalar->getOperand(1), divisor) ||
        !isInteger(base.getRhs(), plan.factor()))
      return false;
    auto group = base.getLhs().getDefiningOp<triton::GetProgramIdOp>();
    return group && group.getAxisAsInt() == plan.axis();
  }

  bool matchesPointer(triton::IntToPtrOp source, Value result) const {
    auto add = result.getDefiningOp<triton::AddPtrOp>();
    auto ptr =
        cast<triton::PointerType>(getElementTypeOrSelf(source.getType()));
    auto bytes = ptr.getPointeeType().getIntOrFloatBitWidth() / 8;
    auto address = getBatchPointerPlan(source.getSrc(), bytes);
    if (!add || !address || !operand(address->base, add.getPtr()))
      return false;
    Value offset = add.getOffset();
    for (auto [delta, subtract] : llvm::reverse(address->byteOffsets)) {
      auto *update = offset.getDefiningOp();
      if (!update ||
          !(subtract ? isa<arith::SubIOp>(update) : isa<arith::AddIOp>(update)))
        return false;
      auto div = update->getOperand(1).getDefiningOp<arith::DivSIOp>();
      if (!div || !isInteger(div.getRhs(), bytes) ||
          !operand(delta, div.getLhs()))
        return false;
      offset = update->getOperand(0);
    }
    return isInteger(offset, 0);
  }

  bool matchesValue(Operation *source) {
    if (!source->getNumResults())
      return false;
    auto binding = workspace.generatedBinding(source->getResult(0));
    Value result = binding.value;
    if (!result || !result.getDefiningOp() || result.getDefiningOp() == source)
      return false;
    Operation *actual = result.getDefiningOp();
    if (auto ptr = dyn_cast<triton::IntToPtrOp>(source))
      return matchesPointer(ptr, result);
    if (binding.varying && isa<triton::SplatOp>(source))
      return operand(source->getOperand(0), result);
    if (binding.varying && isa<triton::UnsplatOp>(source))
      return isa<triton::ReshapeOp>(actual) &&
             operand(source->getOperand(0), actual->getOperand(0));
    if (source->getName() != actual->getName()) {
      if (isa<arith::DivSIOp, arith::RemSIOp>(source))
        return matchesPeriod(source, result);
      // ceildivui(a,b) lowers to a/b + zext(a%b != 0).
      if (!isa<arith::CeilDivUIOp>(source) || !isa<arith::AddIOp>(actual))
        return false;
      auto div = actual->getOperand(0).getDefiningOp<arith::DivUIOp>();
      auto ext = actual->getOperand(1).getDefiningOp<arith::ExtUIOp>();
      if (!div || !ext)
        return false;
      auto cmp = ext->getOperand(0).getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ne ||
          !isInteger(cmp.getRhs(), 0))
        return false;
      auto rem = cmp.getLhs().getDefiningOp<arith::RemUIOp>();
      return rem && llvm::equal(div->getOperands(), rem->getOperands()) &&
             input(source->getOperand(0), div.getLhs()) &&
             input(source->getOperand(1), div.getRhs());
    }
    if (source->getNumOperands() != actual->getNumOperands() ||
        source->getNumResults() != actual->getNumResults() ||
        source->getNumRegions() != actual->getNumRegions())
      return false;
    for (auto [old, mapped] :
         llvm::zip(source->getResults(), actual->getResults()))
      if (workspace.lookupGenerated(old) != mapped)
        return false;
    for (auto [old, mapped] :
         llvm::zip(source->getOperands(), actual->getOperands()))
      if (!input(old, mapped))
        return false;
    NamedAttrList attrs(source->getAttrs());
    if (binding.varying) {
      Builder builder(source->getContext());
      if (auto axis = source->getAttrOfType<IntegerAttr>("axis"))
        attrs.set("axis", builder.getI32IntegerAttr(axis.getInt() + 1));
      if (auto trans = dyn_cast<triton::TransOp>(source)) {
        SmallVector<int32_t> order{0};
        for (int axis : trans.getOrder())
          order.push_back(axis + 1);
        attrs.set("order", builder.getDenseI32ArrayAttr(order));
      }
    }
    if (attrs.getDictionary(source->getContext()) !=
        actual->getAttrDictionary())
      return false;
    if (!source->getNumRegions())
      return true;
    StaticLane combiner{function, originalArgCount, -1, {}, {}};
    for (Value v : getBatchCombinerCaptures(source))
      combiner.values.map(v, workspace.lookupGenerated(v));
    return combiner.matchesNested(source, actual);
  }

  bool matchesBlock(ArrayRef<Operation *> sources, Block &target) {
    // Collect from the actual destination, not just the rewrite side table:
    // this also catches an extra effect, a missing effect or an arm swap.
    llvm::DenseSet<Operation *> originals(sources.begin(), sources.end());
    SmallVector<Operation *> generated;
    for (Operation &op : target) {
      if (originals.contains(&op))
        continue;
      if (isa<triton::DotOp, triton::LoadOp, triton::StoreOp,
              triton::GetNumProgramsOp, triton::ReturnOp, scf::IfOp, scf::ForOp,
              scf::YieldOp>(op))
        generated.push_back(&op);
      else if (!isMemoryEffectFree(&op))
        return false;
    }
    auto next = generated.begin();
    for (Operation *op : sources) {
      for (Value result : op->getResults())
        if (!matchesBinding(result))
          return false;
      if (auto count = dyn_cast<triton::GetNumProgramsOp>(op)) {
        if (workspace.lookupGenerated(count.getResult()) !=
            function.getArgument(originalArgCount +
                                 static_cast<int>(count.getAxis())))
          return false;
        continue;
      }
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op)) {
        Value mapped = workspace.lookupGenerated(pid.getResult());
        if (static_cast<int>(pid.getAxis()) == plan.axis()) {
          if (mapped != lanePids)
            return false;
        } else {
          auto copy = mapped ? mapped.getDefiningOp<triton::GetProgramIdOp>()
                             : triton::GetProgramIdOp{};
          if (!copy || copy.getAxis() != pid.getAxis())
            return false;
        }
        continue;
      }
      if (!isa<triton::DotOp, triton::LoadOp, triton::StoreOp, triton::ReturnOp,
               scf::IfOp, scf::ForOp, scf::YieldOp>(op)) {
        if (!matchesValue(op))
          return false;
        continue;
      }
      if (next == generated.end())
        return false;
      Operation *actual = *next++;
      if (auto dot = dyn_cast<triton::DotOp>(op)) {
        if (!matchesDot(dot, actual))
          return false;
      } else if (isa<triton::LoadOp, triton::StoreOp>(op)) {
        if (!matchesAccess(op, actual))
          return false;
      } else if (!matchesControl(op, actual))
        return false;
    }
    return next == generated.end();
  }

  // An affine pointer recurrence can replace a loop argument with
  // init + ((iv - lb) / step) * delta. The plan identifies the source
  // backedge. Check the generated base, signed delta and iteration arithmetic.
  bool matchesRecurrence(Value arg, Value init, Value mapped,
                         scf::ForOp loop) const {
    if (!mapped || !batch)
      return false;
    auto delta = batch->pointerDeltas.find(arg);
    auto address = mapped.getDefiningOp<triton::AddPtrOp>();
    if (delta == batch->pointerDeltas.end() || !address ||
        !operand(init, address.getPtr()))
      return false;
    Value displacement = address.getOffset();
    if (auto splat = displacement.getDefiningOp<triton::SplatOp>())
      displacement = splat.getSrc();
    auto mul = displacement.getDefiningOp<arith::MulIOp>();
    if (!mul || !displacement.getType().isInteger(64) ||
        !isInteger(mul.getRhs(), delta->second))
      return false;
    auto widened = [](Value from, Value to) {
      if (from.getType().isInteger(64))
        return from == to;
      Operation *cast = to.getDefiningOp();
      return cast &&
             (from.getType().isIndex() ? isa<arith::IndexCastOp>(cast)
                                       : isa<arith::ExtSIOp>(cast)) &&
             cast->getOperand(0) == from;
    };
    auto iteration = mul.getLhs().getDefiningOp<arith::DivUIOp>();
    if (!iteration || !widened(loop.getStep(), iteration.getRhs()))
      return false;
    auto dist = iteration.getLhs().getDefiningOp<arith::SubIOp>();
    return dist && widened(loop.getInductionVar(), dist.getLhs()) &&
           widened(loop.getLowerBound(), dist.getRhs());
  }

  bool matchesControl(Operation *source, Operation *actual) {
    if (source->getNumResults() != actual->getNumResults())
      return false;
    for (auto [old, result] :
         llvm::zip(source->getResults(), actual->getResults()))
      if (workspace.lookupGenerated(old) != result)
        return false;
    // Loop results may be routed through an explicit zero-trip guard.
    if (auto loop = dyn_cast<scf::ForOp>(source)) {
      auto target = cvLoopNeedsZeroTripGuard(loop)
                        ? matchCVGuardedLoop(dyn_cast<scf::IfOp>(actual))
                        : dyn_cast<scf::ForOp>(actual);
      if (!target || target.getInductionVar() !=
                         workspace.lookupGenerated(loop.getInductionVar()))
        return false;
      for (auto [arg, to, init] :
           llvm::zip(loop.getRegionIterArgs(), target.getRegionIterArgs(),
                     loop.getInitArgs())) {
        if (!matchesBinding(arg))
          return false;
        Value mapped = workspace.lookupGenerated(arg);
        if (mapped != to && !matchesRecurrence(arg, init, mapped, target))
          return false;
      }
      actual = target;
    }
    if (source->getName() != actual->getName() ||
        source->getAttrDictionary() != actual->getAttrDictionary() ||
        source->getNumOperands() != actual->getNumOperands() ||
        source->getNumRegions() != actual->getNumRegions())
      return false;
    for (auto [old, value] :
         llvm::zip(source->getOperands(), actual->getOperands()))
      if (!operand(old, value))
        return false;
    for (auto [before, after] :
         llvm::zip(source->getRegions(), actual->getRegions())) {
      if (before.empty() != after.empty())
        return false;
      if (before.empty())
        continue;
      SmallVector<Operation *> nested;
      for (Operation &op : before.front())
        nested.push_back(&op);
      if (!matchesBlock(nested, after.front()))
        return false;
    }
    return true;
  }
};
} // namespace

LogicalResult verifyCVStaticLanes(triton::FuncOp function,
                                  ArrayRef<Operation *> originals,
                                  unsigned originalArgCount, int axis,
                                  int64_t factor) {
  if (function.getNumArguments() != originalArgCount + 3 ||
      !hasProgramGridHiddenExtentArguments(function, 3) ||
      !cvSourceIsSuffix(originals) || !cvSourceIsIsolated(originals))
    return failure();
  Operation *cursor = &function.getBody().front().front();
  auto group = take<triton::GetProgramIdOp>(cursor);
  auto ext = take<arith::ExtSIOp>(cursor);
  auto width = take<arith::ConstantOp>(cursor);
  auto base = take<arith::MulIOp>(cursor);
  if (!group || !ext || !width || !base ||
      ext->getOperand(0) != group.getResult() ||
      base.getLhs() != ext.getResult() || base.getRhs() != width.getResult() ||
      !isGroupBase(base.getResult(), axis, factor))
    return failure();
  for (int64_t lane = 0; lane < factor; ++lane) {
    auto offset = take<arith::ConstantOp>(cursor);
    auto add = take<arith::AddIOp>(cursor);
    auto pid = take<arith::TruncIOp>(cursor);
    if (!offset || !add || !pid || !isInteger(offset.getResult(), lane) ||
        add.getLhs() != base.getResult() ||
        add.getRhs() != offset.getResult() ||
        pid->getOperand(0) != add.getResult() || !pid.getType().isInteger(32))
      return failure();
    StaticLane check{function, originalArgCount, axis, pid.getResult(), {}};
    for (Value arg : function.getArguments())
      check.values.map(arg, arg);
    for (Operation *op : originals.drop_back())
      if (!check.matches(op, cursor))
        return failure();
  }
  auto ret = take<triton::ReturnOp>(cursor);
  if (!ret || ret->getNumOperands() || cursor != originals.front())
    return failure();
  return success();
}

LogicalResult verifyCVBatch(triton::FuncOp function,
                            ArrayRef<Operation *> originals,
                            unsigned originalArgCount, Value lanePids,
                            const BatchRewriteWorkspace &workspace,
                            const CVBatchPlan *batch) {
  if (!workspace.acceptedPlan || !lanePids ||
      !hasProgramGridHiddenExtentArguments(function, 3) ||
      workspace.acceptedPlan->strategy() != BatchStrategy::MatrixBatch ||
      function.getNumArguments() != originalArgCount + 3)
    return failure();
  const auto &plan = *workspace.acceptedPlan;
  for (Value argument : function.getArguments())
    if (workspace.lookupGenerated(argument) != argument)
      return failure();
  MatrixBatch check{function, originalArgCount, lanePids, workspace, plan,
                    batch};
  if (!cvSourceIsIsolated(originals) || !matchesLanePids(lanePids, plan) ||
      !check.matchesBlock(originals, function.getBody().front()))
    return failure();
  return success();
}
} // namespace mlir::triton::cfg
