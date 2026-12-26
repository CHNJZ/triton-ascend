// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/CVSpatial.h"
#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::triton::cfg {
namespace {
// Coordinate concatenation, rather than a batch of cloned rank-two dots:
//   [A0; ...; AF-1] B = [A0 B; ...; AF-1 B]
//   A [B0 ... BF-1] = [A B0 ... A BF-1].
// The K dimension/order and every original mask/elementwise operation remain
// unchanged. The guard checks the union of ORIGINAL program memory domains.
// A full group makes that union exactly the enlarged tile's coordinates.
class SpatialBuilder {
  static constexpr int NoMergeDim = CVSpatialAxis::NoMergeDim;

  triton::FuncOp function;
  const CVSpatialPlan &plan;
  const CVSpatialAxis &axisPlan;
  IRRewriter rw;
  IRMapping &mapped;
  llvm::DenseMap<Block *, llvm::DenseMap<std::pair<Value, int>, Value>>
      uniformCaches;

  LogicalResult missingBinding(Operation *op) {
    return op->emitError("missing planned CV operand binding"), failure();
  }
  int dim(Value value) const { return axisPlan.dim(value); }

  Operation *clone(Operation *op, ValueRange operands, Type result = {}) {
    // The same SSA value can feed B and C with different projections.
    // Map by operand position, not by source Value.
    auto copy = rw.clone(*op);
    copy->setOperands(operands);
    if (result)
      copy->getResult(0).setType(result);
    return copy;
  }

  // The source analysis already proved the shape for this use. Only the
  // materialization cache is region-local: siblings do not dominate each other.
  Value widenUniform(Value v, int d, unsigned depth = 0) {
    auto &cache = uniformCaches[rw.getInsertionBlock()];
    auto key = std::make_pair(v, d);
    if (auto it = cache.find(key); it != cache.end())
      return it->second;
    auto use = axisPlan.uniformUses.find(key);
    if (use == axisPlan.uniformUses.end() || depth > 128)
      return {};
    Operation *op = v.getDefiningOp();
    auto type = axisPlan.wider(v.getType(), d);
    Value result;
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto splat =
          cast<DenseElementsAttr>(c.getValue()).getSplatValue<Attribute>();
      result = rw.create<arith::ConstantOp>(
          op->getLoc(), type, DenseElementsAttr::get(type, splat));
    } else if (use->second.repeatSingleton) {
      result =
          rw.create<triton::BroadcastOp>(op->getLoc(), type, mapped.lookup(v));
    } else {
      SmallVector<Value> operands;
      int inputDim = use->second.inputDim;
      for (Value input : op->getOperands()) {
        Value next = inputDim >= 0 && isa<RankedTensorType>(input.getType())
                         ? widenUniform(input, inputDim, depth + 1)
                         : mapped.lookupOrNull(input);
        if (!next)
          return {};
        operands.push_back(next);
      }
      result = clone(op, operands, type)->getResult(0);
    }
    cache[key] = result;
    return result;
  }

  Value materialize(Value old, int d) {
    return d < 0 || dim(old) == d ? mapped.lookupOrNull(old)
                                  : widenUniform(old, d);
  }

  LogicalResult rewriteRegion(Block &source, Block &target) {
    mapped.map(&source, &target);
    rw.setInsertionPointToEnd(&target);
    for (Operation &op : source)
      if (failed(rewrite(&op)))
        return failure();
    return success();
  }

  LogicalResult rewriteLoopBody(scf::ForOp source, scf::ForOp target,
                                ValueRange init) {
    mapped.map(source.getBody()->getArguments(),
               target.getBody()->getArguments());
    if (failed(rewriteRegion(*source.getBody(), *target.getBody())))
      return failure();
    auto it = plan.accumulators.find(source);
    if (it == plan.accumulators.end())
      return success();
    // Check the actual feedback edge while both sets of SSA values are
    // available. A type check cannot distinguish two partial sums.
    for (unsigned slot : it->second) {
      Value update = mapped.lookupOrNull(source.getYieldedValues()[slot]);
      auto dot =
          update ? update.getDefiningOp<triton::DotOp>() : triton::DotOp{};
      if (!dot || target.getInitArgs()[slot] != init[slot] ||
          dot.getC() != target.getRegionIterArgs()[slot] ||
          target.getYieldedValues()[slot] != update)
        return target.emitError("invalid CV accumulator binding at slot ")
                   << slot,
               failure();
    }
    return success();
  }

  LogicalResult rewriteControl(Operation *op) {
    Operation *replacement;
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      SmallVector<Type> types;
      for (Value result : branch.getResults())
        types.push_back(plan.resultType(result));
      replacement = rewriteBatchIf(
          rw, branch, types, mapped.lookup(branch.getCondition()),
          [&](Block &from, Block &to) { return rewriteRegion(from, to); });
    } else {
      auto loop = cast<scf::ForOp>(op);
      SmallVector<Value> init;
      for (OpOperand &use : op->getOpOperands().drop_front(3)) {
        Value next = materialize(use.get(), axisPlan.operandDim(use));
        if (!next)
          return missingBinding(op);
        init.push_back(next);
      }
      replacement = rewriteBatchFor(
          rw, loop, mapped.lookup(loop.getLowerBound()),
          mapped.lookup(loop.getUpperBound()), mapped.lookup(loop.getStep()),
          init, /*cv=*/true, [&](scf::ForOp created) {
            return rewriteLoopBody(loop, created, init);
          });
    }
    if (!replacement)
      return failure();
    mapped.map(op->getResults(), replacement->getResults());
    return success();
  }

  LogicalResult rewrite(Operation *op) {
    auto coordinate = axisPlan.coordinate;
    if (op == coordinate.getOperation()) {
      auto pid = axisPlan.pid;
      int64_t width = axisPlan.tile * axisPlan.factor;
      auto loc = op->getLoc();
      auto t = axisPlan.wider(coordinate.getType(), 0);
      Value step = rw.create<arith::ConstantIntOp>(loc, width, 32);
      Value base =
          rw.create<arith::MulIOp>(loc, mapped.lookup(pid.getResult()), step);
      Value start = rw.create<triton::SplatOp>(loc, t, base);
      Value range = rw.create<triton::MakeRangeOp>(loc, t, 0, width);
      mapped.map(coordinate.getResult(),
                 rw.create<arith::AddIOp>(loc, start, range));
      return success();
    }
    if (auto count = dyn_cast<triton::GetNumProgramsOp>(op)) {
      mapped.map(count.getResult(),
                 function.getArgument(function.getNumArguments() - 3 +
                                      count.getAxisAsInt()));
      return success();
    }
    if (isa<scf::ForOp, scf::IfOp>(op))
      return rewriteControl(op);
    // Apply the same per-use projection verified by SpatialAnalysis.
    // In particular, a mask and a pointer cannot pick different axes.
    if (auto yield = dyn_cast<scf::YieldOp>(op)) {
      auto bind = [&](OpOperand &use, Type) {
        return materialize(use.get(), axisPlan.operandDim(use));
      };
      if (failed(rewriteBatchYield(rw, yield, bind)))
        return missingBinding(op);
      return success();
    }
    int d = isa<triton::StoreOp>(op) ? dim(op->getOperand(0))
            : op->getNumResults()    ? dim(op->getResult(0))
                                     : NoMergeDim;
    if (d == NoMergeDim) {
      rw.clone(*op, mapped);
      return success();
    }
    SmallVector<Value> operands;
    for (OpOperand &use : op->getOpOperands()) {
      Value next = materialize(use.get(), axisPlan.operandDim(use));
      if (!next)
        return missingBinding(op);
      operands.push_back(next);
    }
    Type result =
        op->getNumResults() ? plan.resultType(op->getResult(0)) : Type{};
    if (op->getNumResults() > 1 || (op->getNumResults() && !result))
      return missingBinding(op);
    auto copy = clone(op, operands, result);
    mapped.map(op, copy);
    if (result)
      mapped.map(op->getResult(0), copy->getResult(0));
    return success();
  }

public:
  SpatialBuilder(triton::FuncOp function, const CVSpatialPlan &plan,
                 IRMapping &mapped)
      : function(function), plan(plan), axisPlan(plan.axes.front()),
        rw(function.getContext()), mapped(mapped) {}

  LogicalResult run(ArrayRef<Operation *> originals) {
    auto &entry = function.getBody().front();
    mapped.map(&entry, &entry);
    for (Value arg : function.getArguments())
      mapped.map(arg, arg);
    rw.setInsertionPointToStart(&entry);
    for (Operation *op : originals)
      if (failed(rewrite(op)))
        return failure();
    return success();
  }
};
} // namespace

LogicalResult rewriteSpatialCV(triton::FuncOp function,
                               ArrayRef<Operation *> originals,
                               const CVSpatialPlan &plan, IRMapping &mapped) {
  if (plan.axes.size() != 1)
    return function.emitError("expected one spatial CV axis"), failure();
  return SpatialBuilder(function, plan, mapped).run(originals);
}
} // namespace mlir::triton::cfg
