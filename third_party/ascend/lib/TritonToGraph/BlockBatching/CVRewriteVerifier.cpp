// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/CVRewriteVerifier.h"
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::cfg {
bool cvSourceIsIsolated(ArrayRef<Operation *> originals) {
  if (originals.empty())
    return false;
  Block *block = originals.front()->getBlock();
  llvm::DenseSet<Operation *> source(originals.begin(), originals.end());
  for (Operation *op : originals)
    for (Operation *user : op->getUsers())
      if (!source.contains(block->findAncestorOpInBlock(*user)))
        return false;
  return true;
}

bool cvSourceIsSuffix(ArrayRef<Operation *> originals) {
  if (originals.empty())
    return false;
  // Prefix verifiers stop at the first original. No generated effect may
  // be hidden in or after that suffix.
  Operation *cursor = originals.front();
  for (Operation *op : originals) {
    if (cursor != op)
      return false;
    cursor = cursor->getNextNode();
  }
  return !cursor;
}

scf::ForOp matchCVGuardedLoop(scf::IfOp gate) {
  if (!gate || gate.getThenRegion().empty() || gate.getElseRegion().empty())
    return {};
  auto cmp = gate.getCondition().getDefiningOp<arith::CmpIOp>();
  Block &body = gate.getThenRegion().front();
  Block &empty = gate.getElseRegion().front();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      body.getOperations().size() != 2 || !llvm::hasSingleElement(empty) ||
      !isa<scf::YieldOp>(body.back()) || !isa<scf::YieldOp>(empty.back()))
    return {};
  auto loop = dyn_cast<scf::ForOp>(body.front());
  if (!loop || cmp.getLhs() != loop.getLowerBound() ||
      cmp.getRhs() != loop.getUpperBound() ||
      !llvm::equal(body.back().getOperands(), loop.getResults()) ||
      !llvm::equal(empty.back().getOperands(), loop.getInitArgs()))
    return {};
  return loop;
}

namespace {
// In each region pair effects, dots and control flow in execution order.
// For each operand prove that selecting any original tile from the new value
// computes the old value at pid = group * factor + lane. Pure expressions
// may be duplicated, especially for CSE-shared splats. Check their actual
// def-use edges, independently of the builder's IRMapping.
class SpatialVerifier {
  static constexpr int unchanged = CVSpatialAxis::NoMergeDim;
  const CVSpatialAxis &axis;
  triton::FuncOp candidate;
  IRMapping bindings;
  llvm::DenseSet<std::pair<Value, Value>> checked;
  struct Edge {
    Value from, to;
    int dim;
  };
  SmallVector<Edge> pending;

  static bool ordered(Operation *op) {
    return op->getNumRegions() || op->hasTrait<OpTrait::IsTerminator>() ||
           isa<triton::DotOp, triton::LoadOp, triton::StoreOp,
               triton::GetProgramIdOp>(op) ||
           !isMemoryEffectFree(op);
  }

  bool typeMatches(Value from, Value to, int d) const {
    return d < 0 ? from.getType() == to.getType()
                 : axis.wider(from.getType(), d) == to.getType();
  }

  bool bind(ValueRange before, ValueRange after) {
    if (before.size() != after.size())
      return false;
    for (auto [from, to] : llvm::zip(before, after)) {
      if (!typeMatches(from, to, axis.dim(from)))
        return false;
      bindings.map(from, to);
    }
    return true;
  }

  // At index lane * tile + i this expression must equal
  // (group * factor + lane) * tile + i. K and the other grid axes are
  // checked as ordinary expressions, even when they share the old range.
  bool coordinate(Value to) const {
    auto add = to.getDefiningOp<arith::AddIOp>();
    // The source contract only covers wrapping arithmetic. The rewritten
    // coordinate has a new stride, so a new no-wrap promise needs a proof.
    if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return false;
    auto splat = add.getLhs().getDefiningOp<triton::SplatOp>();
    auto range = add.getRhs().getDefiningOp<triton::MakeRangeOp>();
    int64_t width = axis.factor * axis.tile;
    if (!splat || !range || range.getStart() != 0 || range.getEnd() != width)
      return false;
    auto mul = splat.getSrc().getDefiningOp<arith::MulIOp>();
    auto pid = axis.pid;
    if (!mul || mul.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        mul.getLhs() != bindings.lookupOrNull(pid.getResult()))
      return false;
    auto step = mul.getRhs().getDefiningOp<arith::ConstantIntOp>();
    return step && step.value() == width;
  }

  bool expression(Edge edge) {
    auto [from, to, d] = edge;
    if (!typeMatches(from, to, d) ||
        (axis.dim(from) != unchanged && axis.dim(from) != d))
      return false;
    if (Value bound = bindings.lookupOrNull(from))
      return bound == to;
    if (!checked.insert({from, to}).second)
      return true;
    Operation *op = from.getDefiningOp();
    auto index = axis.coordinate;
    if (op == index.getOperation())
      return coordinate(to);
    Operation *copy = to.getDefiningOp();
    if (!op || !copy || ordered(op) || ordered(copy))
      return false;

    // A singleton introduced by expand_dims may be repeated, but an
    // arbitrary pid-independent vector (for example arange) may not.
    if (d >= 0) {
      if (auto expand = dyn_cast<triton::ExpandDimsOp>(op);
          expand && expand.getAxis() == d) {
        auto broadcast = dyn_cast<triton::BroadcastOp>(copy);
        if (!broadcast)
          return false;
        pending.push_back({from, broadcast.getSrc(), unchanged});
        return true;
      }
      if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        auto other = dyn_cast<arith::ConstantOp>(copy);
        auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
        return other && dense && dense.isSplat() &&
               other.getValue() ==
                   DenseElementsAttr::get(cast<RankedTensorType>(to.getType()),
                                          dense.getSplatValue<Attribute>());
      }
    }
    if (op->getName() != copy->getName() ||
        op->getAttrDictionary() != copy->getAttrDictionary() ||
        op->getNumOperands() != copy->getNumOperands() ||
        cast<OpResult>(from).getResultNumber() !=
            cast<OpResult>(to).getResultNumber())
      return false;
    int srcDim = d;
    if (d >= 0) {
      if (auto expand = dyn_cast<triton::ExpandDimsOp>(op))
        srcDim -= d > expand.getAxis();
      else if (auto trans = dyn_cast<triton::TransOp>(op))
        srcDim = trans.getOrder()[d];
      else if (auto broadcast = dyn_cast<triton::BroadcastOp>(op)) {
        auto src = cast<RankedTensorType>(broadcast.getSrc().getType());
        if (src.getDimSize(d) == 1 && axis.dim(broadcast.getSrc()) < 0)
          srcDim = unchanged;
      } else if (!isa<triton::SplatOp>(op) && !isCVElementwise(op))
        return false;
    }
    for (auto [a, b] : llvm::zip(op->getOperands(), copy->getOperands()))
      pending.push_back(
          {a, b, isa<RankedTensorType>(a.getType()) ? srcDim : unchanged});
    return true;
  }

  bool operation(Operation *source, Operation *target) {
    Operation *inner = target;
    if (auto loop = dyn_cast<scf::ForOp>(source);
        loop && cvLoopNeedsZeroTripGuard(loop)) {
      auto guarded = matchCVGuardedLoop(dyn_cast<scf::IfOp>(target));
      if (!guarded)
        return false;
      inner = guarded;
    }
    if (source->getName() != inner->getName() ||
        source->getAttrDictionary() != inner->getAttrDictionary() ||
        source->getNumOperands() != inner->getNumOperands() ||
        source->getNumRegions() != inner->getNumRegions())
      return false;

    for (OpOperand &use : source->getOpOperands())
      pending.push_back({use.get(), inner->getOperand(use.getOperandNumber()),
                         axis.operandDim(use)});
    while (!pending.empty())
      if (!expression(pending.pop_back_val()))
        return false;
    for (auto [old, next] :
         llvm::zip(source->getRegions(), inner->getRegions())) {
      if (old.getBlocks().size() != next.getBlocks().size())
        return false;
      for (auto [a, b] : llvm::zip(old, next)) {
        SmallVector<Operation *> ops;
        for (Operation &op : a)
          ops.push_back(&op);
        if (!bind(a.getArguments(), b.getArguments()) || !block(ops, b))
          return false;
      }
    }
    return bind(source->getResults(), target->getResults());
  }

  bool block(ArrayRef<Operation *> sources, Block &destination) {
    SmallVector<Operation *> generated;
    for (Operation &op : destination) {
      if (!sources.empty() && &op == sources.front())
        break;
      if (ordered(&op) || isa<triton::GetNumProgramsOp>(op))
        generated.push_back(&op);
    }
    auto next = generated.begin();
    for (Operation *op : sources) {
      if (auto count = dyn_cast<triton::GetNumProgramsOp>(op)) {
        auto arg = candidate.getNumArguments() - 3 + count.getAxisAsInt();
        bindings.map(count.getResult(), candidate.getArgument(arg));
      } else if (ordered(op)) {
        if (next == generated.end() || !operation(op, *next++))
          return false;
      }
    }
    return next == generated.end();
  }

public:
  SpatialVerifier(const CVSpatialAxis &axis, triton::FuncOp candidate)
      : axis(axis), candidate(candidate) {}

  bool run(ArrayRef<Operation *> originals) {
    if (!cvSourceIsSuffix(originals) || !cvSourceIsIsolated(originals) ||
        !hasProgramGridHiddenExtentArguments(candidate, 3))
      return false;
    auto module = candidate->getParentOfType<ModuleOp>();
    auto grid = parseProgramGridTransformContract(
        module->getAttr(kProgramGridTransformsAttr));
    if (failed(grid) || grid->version != 3 || grid->transforms.size() != 1)
      return false;
    auto &transform = grid->transforms.front();
    auto pid = axis.pid;
    if (!pid || pid.getAxisAsInt() != axis.gridAxis ||
        transform.axis != axis.gridAxis || transform.factor != axis.factor ||
        transform.order || transform.persistentCoverage ||
        transform.gridStrideAbiVerified || transform.capToFactor)
      return false;

    Block &target = candidate.getBody().front();
    Block *source = originals.front()->getBlock();
    auto args = source->getArguments();
    if (source == &target)
      args = args.drop_back(3);
    return bind(args, target.getArguments().drop_back(3)) &&
           block(originals, target);
  }
};
} // namespace

LogicalResult verifySpatialCV(const CVSpatialPlan &plan,
                              ArrayRef<Operation *> originals,
                              triton::FuncOp candidate) {
  return success(plan.axes.size() == 1 &&
                 SpatialVerifier(plan.axes.front(), candidate).run(originals));
}
} // namespace mlir::triton::cfg
