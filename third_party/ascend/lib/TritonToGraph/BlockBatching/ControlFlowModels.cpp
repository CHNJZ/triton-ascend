// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/CVMemory.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
namespace mlir::triton::cfg {
namespace {

// Accept a positive constant step or num_programs times a positive constant.
// The latter covers cyclic loops such as range(pid, N, num_programs): it is
// not constant, but the grid has at least one program. This is deliberately
// limited to those forms, not a general symbolic positivity proof.
bool provenPositiveStep(Value step) {
  if (step.getDefiningOp<triton::GetNumProgramsOp>())
    return true;
  // Sign extension preserves positive values, so inspect its operand.
  // Casting tl.program_id(0) to tl.int64 can wrap all loop bounds in
  // extsi; those wrappers must not prevent a positivity proof.
  if (auto widened = step.getDefiningOp<arith::ExtSIOp>())
    return provenPositiveStep(widened.getIn());
  if (auto product = step.getDefiningOp<arith::MulIOp>())
    return provenPositiveStep(product.getLhs()) &&
           provenPositiveStep(product.getRhs());
  auto constant = step.getDefiningOp<arith::ConstantOp>();
  auto amount =
      constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
  return amount && !amount.getValue().isNegative() &&
         !amount.getValue().isZero();
}

} // namespace
LogicalResult BatchAnalyzer::analyzeVariation(
    int axis, const llvm::DenseSet<Operation *> &replicatedLoads) {
  workspace.beginVariationScope();
  unsigned budget = 8192;
  auto reject = [&](Operation *op, llvm::StringRef why) {
    if (reason.empty()) {
      reason = why.str();
      operation = op;
    }
    return false;
  };
  auto known = [&](Value v, Operation *op) {
    return workspace.known(v) || reject(op, "VALUE_VARIATION_UNKNOWN");
  };
  auto record = [&](Value v, bool varies) {
    workspace.recordVariation(v, varies);
  };
  auto block = [&](auto &&self, Block &body, unsigned depth) -> bool {
    if (depth > 8)
      return reject(body.getParentOp(), "REGION_DEPTH_EXCEEDED");
    for (Operation &op : body) {
      if (!budget--)
        return reject(&op, "ANALYSIS_BUDGET_EXCEEDED");
      for (Value value : op.getOperands())
        if (!known(value, &op))
          return false;
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        if (workspace.isVarying(branch.getCondition()))
          return reject(&op, "VARYING_CONTROL_CONDITION");
        if (!branch.getThenRegion().hasOneBlock() ||
            (!branch.getElseRegion().empty() &&
             !branch.getElseRegion().hasOneBlock()))
          return reject(&op, "UNSUPPORTED_REGION_SHAPE");
        if (!self(self, branch.getThenRegion().front(), depth + 1))
          return false;
        if (!branch.getElseRegion().empty() &&
            !self(self, branch.getElseRegion().front(), depth + 1))
          return false;
        if (branch.getNumResults()) {
          auto thenYield =
              cast<scf::YieldOp>(branch.getThenRegion().front().back());
          auto elseYield =
              cast<scf::YieldOp>(branch.getElseRegion().front().back());
          for (auto [result, a, b] :
               llvm::zip(branch.getResults(), thenYield.getOperands(),
                         elseYield.getOperands()))
            record(result, workspace.isVarying(a) || workspace.isVarying(b));
        }
        continue;
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        // Delegate program-dependent bounds to the form and coordinate checks
        // in BatchLoopForm.h and BatchLoopSchedule.h. They recognize the
        // supported distributions. Any varying bound or step is owned by gate
        // 0, so accepting it here cannot bypass the later legality checks.
        if (!provenPositiveStep(loop.getStep()))
          return reject(&op, "UNPROVEN_POSITIVE_LOOP_STEP");
        if (loop.getNumRegionIterArgs() > 128)
          return reject(&op, "ANALYSIS_BUDGET_EXCEEDED");
        // A program-axis loop's induction value varies across semantic lanes;
        // an ordinary loop's does not.
        //
        // The rebuilt scf.for still uses scalar bounds and a scalar induction
        // variable. This flag describes its body: lane u processes iv + u*R,
        // so derived indices need a lane axis for the wide-memory bridge.
        // retileBatchLoopBounds computes scalar bounds separately from this
        // map.
        //
        // Use the same criterion as gate 0: any bound or step varies with the
        // selected program axis.
        record(loop.getInductionVar(),
               workspace.isVarying(loop.getLowerBound()) ||
                   workspace.isVarying(loop.getUpperBound()) ||
                   workspace.isVarying(loop.getStep()));
        for (auto [arg, init] :
             llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs()))
          record(arg, workspace.isVarying(init));
        bool stable = false;
        for (unsigned round = 0; round <= loop.getNumRegionIterArgs();
             ++round) {
          if (!self(self, *loop.getBody(), depth + 1))
            return false;
          stable = true;
          auto yield = cast<scf::YieldOp>(loop.getBody()->back());
          for (auto [arg, value] :
               llvm::zip(loop.getRegionIterArgs(), yield.getOperands())) {
            if (workspace.isVarying(value) && !workspace.isVarying(arg)) {
              record(arg, true);
              stable = false;
            }
          }
          if (stable)
            break;
        }
        if (!stable)
          return reject(&op, "LOOP_VARIATION_DID_NOT_CONVERGE");
        for (auto [result, arg] :
             llvm::zip(loop.getResults(), loop.getRegionIterArgs()))
          record(result, workspace.isVarying(arg));
        continue;
      }
      if (isa<triton::ReduceOp, triton::ScanOp>(op))
        for (Value capture : getBatchCombinerCaptures(&op)) {
          if (!known(capture, &op))
            return false;
          if (workspace.isVarying(capture))
            return reject(&op, "UNSUPPORTED_REGION_CAPTURE");
        }
      bool varying = llvm::any_of(
          op.getOperands(), [&](Value v) { return workspace.isVarying(v); });
      if (auto load = dyn_cast<triton::LoadOp>(op);
          load && (load.getIsVolatile() || replicatedLoads.contains(&op)))
        varying = true;
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
        varying = static_cast<int>(pid.getAxis()) == axis;
      for (Value result : op.getResults())
        record(result, varying);
    }
    return true;
  };
  for (Value arg : function.getArguments())
    record(arg, false);
  return success(block(block, function.getBody().front(), 0));
}

std::optional<unsigned> cvAccumulatorSlot(triton::DotOp dot) {
  auto arg = dyn_cast<BlockArgument>(dot.getC());
  if (!arg || !arg.getArgNumber() || arg.getOwner() != dot->getBlock())
    return std::nullopt;
  auto loop = dyn_cast<scf::ForOp>(dot->getParentOp());
  unsigned index = arg.getArgNumber() - 1;
  if (!loop || loop.getYieldedValues()[index] != dot.getResult())
    return std::nullopt;
  return index;
}

// Recognize only K-tile loops with a direct accumulator and a loop-carried
// input pointer. A single step advances every pointer once, not step times.
// No use of the original IV may observe a wrapped value, including the
// increment after the last iteration (scf.for's no-overflow precondition).
static std::optional<int64_t> cvKTripCount(scf::ForOp loop) {
  auto type = dyn_cast<IntegerType>(loop.getInductionVar().getType());
  if (!type || (type.getWidth() != 32 && type.getWidth() != 64) ||
      loop.getUnsignedCmp() || !isa<triton::FuncOp>(loop->getParentOp()))
    return std::nullopt;
  auto lower = loop.getLowerBound().getDefiningOp<arith::ConstantIntOp>();
  auto upper = loop.getUpperBound().getDefiningOp<arith::ConstantIntOp>();
  auto step = loop.getStep().getDefiningOp<arith::ConstantIntOp>();
  if (!lower || !upper || !step || lower.value() != 0 || upper.value() < 0 ||
      step.value() <= 1)
    return std::nullopt;
  int64_t k = upper.value(), tile = step.value();
  int64_t trips = k / tile + (k % tile != 0);
  if (trips > APInt::getSignedMaxValue(type.getWidth()).getSExtValue() / tile)
    return std::nullopt;

  bool advances = false;
  for (auto [index, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (!isa<triton::PointerType>(getElementTypeOrSelf(arg.getType())))
      continue;
    auto recurrence = matchCVPointerRecurrence(loop, index);
    if (!recurrence)
      return std::nullopt;
    advances |=
        recurrence->second && llvm::any_of(arg.getUsers(), [](Operation *op) {
          return isa<triton::LoadOp>(op);
        });
  }
  if (!advances)
    return std::nullopt;
  bool accumulates = false;
  for (auto dot : loop.getBody()->getOps<triton::DotOp>()) {
    auto a = dyn_cast<RankedTensorType>(dot.getA().getType());
    auto b = dyn_cast<RankedTensorType>(dot.getB().getType());
    if (!a || !b || a.getRank() != 2 || b.getRank() != 2 ||
        a.getDimSize(1) != tile || b.getDimSize(0) != tile ||
        !cvAccumulatorSlot(dot))
      return std::nullopt;
    accumulates = true;
  }
  return accumulates ? std::optional<int64_t>(trips) : std::nullopt;
}

bool normalizeCVKLoops(ModuleOp module) {
  bool changed = false;
  IRRewriter rw(module.getContext());
  module.walk([&](scf::ForOp loop) {
    auto trips = cvKTripCount(loop);
    if (!trips)
      return;
    Value iv = loop.getInductionVar(), step = loop.getStep();
    Location loc = loop.getLoc();
    rw.setInsertionPoint(loop);
    auto width = iv.getType().getIntOrFloatBitWidth();
    Value end = rw.create<arith::ConstantIntOp>(loc, *trips, width);
    Value one = rw.create<arith::ConstantIntOp>(loc, 1, width);
    loop.getUpperBoundMutable().assign(end);
    loop.getStepMutable().assign(one);
    if (!iv.use_empty()) {
      rw.setInsertionPointToStart(loop.getBody());
      auto k = rw.create<arith::MulIOp>(loc, iv, step);
      rw.replaceAllUsesExcept(iv, k.getResult(), k);
    }
    changed = true;
  });
  return changed;
}

// A true dot-accumulator/pointer recurrence keeps its original scf.for
// zero-trip semantics. Retain the consumer workaround for invariant or
// unclassified yielded tensors rather than wrapping every CV loop in an if.
static bool cvLoopNeedsZeroTripGuard(scf::ForOp loop) {
  auto recurrent = [&](auto &&self, Value value, Value iterArg,
                       unsigned depth) -> bool {
    if (value == iterArg)
      return true;
    if (depth > 16)
      return false;
    if (auto dot = value.getDefiningOp<triton::DotOp>())
      return dot.getC() == iterArg;
    if (auto pointer = value.getDefiningOp<triton::AddPtrOp>())
      return pointer.getPtr() == iterArg;
    if (auto branch = value.getDefiningOp<scf::IfOp>()) {
      unsigned index = cast<OpResult>(value).getResultNumber();
      for (Region &region : branch->getRegions()) {
        if (!region.hasOneBlock())
          return false;
        Value yielded = region.front().getTerminator()->getOperand(index);
        if (!self(self, yielded, iterArg, depth + 1))
          return false;
      }
      return true;
    }
    return false;
  };
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  for (auto [result, arg, end] : llvm::zip(
           loop.getResults(), loop.getRegionIterArgs(), yield.getOperands())) {
    if (!result.use_empty() && !recurrent(recurrent, end, arg, 0))
      return true;
  }
  return false;
}

LogicalResult
rewriteBatchYield(IRRewriter &rw, scf::YieldOp source,
                  llvm::function_ref<Value(OpOperand &, Type)> bind) {
  auto types = rw.getInsertionBlock()->getParentOp()->getResultTypes();
  if (source.getNumOperands() != types.size())
    return failure();
  SmallVector<Value> slots;
  for (auto [use, type] : llvm::zip_equal(source->getOpOperands(), types)) {
    Value value = bind(use, type);
    if (!value || value.getType() != type)
      return failure();
    slots.push_back(value);
  }
  rw.create<scf::YieldOp>(source.getLoc(), slots);
  return success();
}

// SCF inserts an empty yield for regions without results. The body callback
// will emit the mapped source terminator, even if it has no operands.
static void eraseImplicitYield(IRRewriter &rw, Block &body) {
  if (!body.empty())
    rw.eraseOp(&body.back());
}

Operation *rewriteBatchIf(
    IRRewriter &rw, scf::IfOp source, TypeRange types, Value condition,
    llvm::function_ref<LogicalResult(Block &, Block &)> rewriteRegion) {
  OpBuilder::InsertionGuard guard(rw);
  auto branch = rw.create<scf::IfOp>(source.getLoc(), types, condition,
                                     !source.getElseRegion().empty());
  branch->setAttrs(source->getAttrs());
  for (auto [from, to] :
       llvm::zip(source->getRegions(), branch->getRegions())) {
    if (from.empty())
      continue;
    eraseImplicitYield(rw, to.front());
    if (failed(rewriteRegion(from.front(), to.front())))
      return nullptr;
  }
  return branch.getOperation();
}

Operation *
rewriteBatchFor(IRRewriter &rw, scf::ForOp source, Value lower, Value upper,
                Value step, ValueRange init, bool cv,
                llvm::function_ref<LogicalResult(scf::ForOp)> rewriteBody) {
  OpBuilder::InsertionGuard guard(rw);
  Location loc = source.getLoc();
  scf::IfOp gate;
  // A backend invariant-yield fold can discard the initial value on empty
  // loops. Only wrap loops that need it: moving a CV accumulator through an
  // extra if can force an L0C-to-UB transfer.
  if (!cv || cvLoopNeedsZeroTripGuard(source)) {
    Value nonempty =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lower, upper);
    gate = rw.create<scf::IfOp>(loc, TypeRange(init), nonempty, true);
    for (Region &region : gate->getRegions())
      eraseImplicitYield(rw, region.front());
    rw.setInsertionPointToEnd(&gate.getThenRegion().front());
  }
  auto loop = rw.create<scf::ForOp>(loc, lower, upper, step, init);
  loop->setAttrs(source->getAttrs());
  eraseImplicitYield(rw, *loop.getBody());
  if (failed(rewriteBody(loop)))
    return nullptr;
  if (!gate)
    return loop.getOperation();
  rw.setInsertionPointToEnd(&gate.getThenRegion().front());
  rw.create<scf::YieldOp>(loc, loop.getResults());
  rw.setInsertionPointToEnd(&gate.getElseRegion().front());
  rw.create<scf::YieldOp>(loc, init);
  return gate.getOperation();
}
} // namespace mlir::triton::cfg
