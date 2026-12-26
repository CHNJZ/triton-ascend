// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/CVMemory.h"
#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::cfg {
// A constant derivative in the original byte-address expression. The launch
// guard still proves no-wrap and all accessed addresses; this only chooses a
// representation for the same load. Dynamic/unproved strides are not guessed.
static std::optional<int64_t> cvCoordinateStride(BatchExprRef expr, int axis,
                                                 unsigned &budget) {
  using K = BatchExpr;
  if (!expr || !budget)
    return std::nullopt;
  --budget;
  switch (expr->kind) {
  case K::Constant:
  case K::Argument:
  case K::Program:
  case K::ProgramQuotient:
  case K::ProgramRemainder:
  case K::Grid:
  case K::Induction:
    return 0;
  case K::Coordinate:
    return expr->value == axis ? 1 : 0;
  case K::ExtSI:
    return cvCoordinateStride(expr->lhs, axis, budget);
  case K::Add:
  case K::Sub:
  case K::Mul: {
    auto a = cvCoordinateStride(expr->lhs, axis, budget);
    auto b = cvCoordinateStride(expr->rhs, axis, budget);
    if (!a || !b)
      return std::nullopt;
    int64_t result;
    if (expr->kind == K::Mul) {
      if (!*a && !*b)
        return 0;
      if (!*b && expr->rhs->kind == K::Constant &&
          !llvm::MulOverflow(*a, expr->rhs->value, result))
        return result;
      if (!*a && expr->lhs->kind == K::Constant &&
          !llvm::MulOverflow(*b, expr->lhs->value, result))
        return result;
      return std::nullopt;
    }
    bool overflow = expr->kind == K::Add ? llvm::AddOverflow(*a, *b, result)
                                         : llvm::SubOverflow(*a, *b, result);
    return overflow ? std::nullopt : std::optional<int64_t>(result);
  }
  default:
    return std::nullopt;
  }
}

static bool needsCVLoadTranspose(const BatchFacts::Access &fact) {
  if (fact.write || fact.shape.size() != 2)
    return false;
  unsigned budget = 4096;
  auto stride = cvCoordinateStride(fact.byteOffset, 0, budget);
  return stride && *stride == static_cast<int64_t>(fact.bytes);
}

std::optional<std::pair<Value, Value>>
matchCVPointerRecurrence(scf::ForOp loop, unsigned index) {
  Value arg = loop.getRegionIterArgs()[index];
  Value initial = loop.getInitArgs()[index];
  Value next = loop.getYieldedValues()[index];
  if (next == arg)
    return std::make_pair(initial, Value{});
  auto advance = next.getDefiningOp<triton::AddPtrOp>();
  if (!advance || advance.getPtr() != arg ||
      !loop.isDefinedOutsideOfLoop(advance.getOffset()))
    return std::nullopt;
  return std::make_pair(initial, advance.getOffset());
}

// Only an exact, constant-splat addptr backedge qualifies. Unknown or
// conditional updates continue to use the original loop-carried pointer.
static std::optional<int64_t> cvPointerRecurrenceDelta(Value argument,
                                                       Value yielded) {
  if (!isa<triton::PointerType>(getElementTypeOrSelf(argument.getType())))
    return std::nullopt;
  auto update = yielded.getDefiningOp<triton::AddPtrOp>();
  if (!update || update.getPtr() != argument)
    return std::nullopt;
  Value offset = update.getOffset();
  while (Operation *op = offset.getDefiningOp()) {
    if (!isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(op))
      break;
    offset = op->getOperand(0);
  }
  auto constant = offset.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;
  Attribute attr = constant.getValue();
  if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (!dense.isSplat())
      return std::nullopt;
    attr = dense.getSplatValue<Attribute>();
  }
  auto delta = dyn_cast<IntegerAttr>(attr);
  if (!delta || delta.getValue().getBitWidth() > 64)
    return std::nullopt;
  return delta.getValue().getSExtValue();
}

bool isCVProgramDivision(Operation *op, int axis) {
  if (!isa<arith::DivSIOp, arith::RemSIOp>(op))
    return false;
  auto pid = op->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
  return pid && static_cast<int>(pid.getAxis()) == axis;
}

static std::optional<int64_t> cvProgramDivisor(Operation *op) {
  auto constant = op->getOperand(1).getDefiningOp<arith::ConstantOp>();
  auto value =
      constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
  if (!value || !value.getType().isInteger(32))
    return std::nullopt;
  return value.getInt();
}

namespace {
// This is an eligibility proof, distinct from the conservative byte-domain
// proof (which may ignore unknown masks). Never admit a data-loaded predicate
// merely because ignoring it gives an in-bounds rectangular memory footprint.
bool structuredMaskExpr(const BatchExprRef &expr,
                        bool allowUniformInduction = false) {
  if (!expr)
    return true;
  using K = BatchExpr;
  switch (expr->kind) {
  case K::Constant:
  case K::Argument:
  case K::Program:
  case K::ProgramQuotient:
  case K::ProgramRemainder:
  case K::Grid:
  case K::Coordinate:
  case K::True:
  case K::False:
    return true;
  case K::Add:
  case K::Sub:
  case K::Mul:
  case K::ExtSI:
  case K::ExtUI:
  case K::Trunc:
  case K::And:
  case K::SLT:
  case K::ULT:
  case K::EQ:
  case K::MinSI:
  case K::MaxSI:
    return structuredMaskExpr(expr->lhs, allowUniformInduction) &&
           structuredMaskExpr(expr->rhs, allowUniformInduction);
  case K::Induction:
    return allowUniformInduction;
  case K::Unknown:
    return false;
  }
  return false;
}

// The byte-domain summary deliberately ignores predicates it cannot use to
// tighten a footprint (for example a block pointer's signed lower bound).
// That does not make an integer-coordinate predicate data-dependent. For the
// exact rank-two clone path, prove its SSA origin separately while retaining
// the stronger, conservative memory-domain guard. No predicate is rewritten
// or erased, and a device-loaded value cannot enter this grammar.
bool structuredControlMask(Value value, triton::FuncOp function,
                           const BatchRewriteWorkspace &control,
                           unsigned &budget) {
  if (!budget)
    return false;
  --budget;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &function.getBody().front())
      return isa<IntegerType>(arg.getType());
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    return loop && arg == loop.getInductionVar() && !control.isVarying(arg);
  }
  Operation *op = value.getDefiningOp();
  if (!op || !isa<IntegerType>(getElementTypeOrSelf(value.getType())))
    return false;
  if (isa<arith::ConstantOp, triton::GetProgramIdOp, triton::GetNumProgramsOp,
          triton::MakeRangeOp>(op))
    return true;
  if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ExtSIOp,
           arith::ExtUIOp, arith::TruncIOp, arith::CmpIOp, arith::AndIOp,
           arith::OrIOp, arith::XOrIOp, arith::MinSIOp, arith::MaxSIOp,
           arith::DivSIOp, arith::RemSIOp, arith::DivUIOp, arith::RemUIOp,
           triton::SplatOp, triton::ExpandDimsOp, triton::BroadcastOp,
           triton::TransOp, triton::ReshapeOp>(op))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value operand) {
    return structuredControlMask(operand, function, control, budget);
  });
}

// First masked batch-MMA contract: a conjunction of rectangular upper bounds,
// identical for all lanes of the merged program axis. Ragged per-batch bounds
// need a different memory lowering and are deliberately not inferred here.
bool batchUniformExpr(const BatchExprRef &expr, int axis) {
  if (!expr)
    return true;
  using K = BatchExpr;
  if ((expr->kind == K::Program || expr->kind == K::ProgramQuotient ||
       expr->kind == K::ProgramRemainder) &&
      expr->value == axis)
    return false;
  return batchUniformExpr(expr->lhs, axis) && batchUniformExpr(expr->rhs, axis);
}

bool rectangularBatchMask(const BatchExprRef &expr, int axis, unsigned rank) {
  using K = BatchExpr;
  if (!expr || expr->kind == K::True || expr->kind == K::False)
    return true;
  if (!batchUniformExpr(expr, axis))
    return false;
  if (expr->kind == K::And)
    return rectangularBatchMask(expr->lhs, axis, rank) &&
           rectangularBatchMask(expr->rhs, axis, rank);
  if (expr->kind != K::SLT && expr->kind != K::ULT)
    return false;
  // The canonical -1 < coordinate lower bound must be true on the full
  // original box, as checked by the existing byte-domain contract. It is
  // never used to shorten a prefix or to remove the source load mask.
  bool nonnegative = expr->kind == K::SLT && expr->lhs &&
                     expr->lhs->kind == K::Constant && expr->lhs->value == -1;
  unsigned coordinates = 0;
  for (unsigned dim = 0; dim < rank; ++dim) {
    unsigned budget = 4096;
    auto left = cvCoordinateStride(expr->lhs, dim, budget);
    auto right = cvCoordinateStride(expr->rhs, dim, budget);
    if (!left || !right)
      return false;
    if (nonnegative) {
      if (*left || (*right != 0 && *right != 1))
        return false;
      coordinates += *right != 0;
      continue;
    }
    if (*right || (*left != 0 && *left != 1))
      return false;
    coordinates += *left != 0;
  }
  return nonnegative ? coordinates <= 1 : coordinates == 1;
}

bool constantTrueMask(Value mask) {
  auto c = mask.getDefiningOp<arith::ConstantOp>();
  auto dense =
      c ? dyn_cast<DenseIntElementsAttr>(c.getValue()) : DenseIntElementsAttr{};
  return dense && dense.isSplat() && dense.getSplatValue<APInt>().isOne();
}

} // namespace

StringRef validateCVAccesses(const BatchRewriteWorkspace &access,
                             Operation *&diagnosticOp) {
  for (auto [id, fact] : llvm::enumerate(access.facts->accesses()))
    if (fact.deviceAddress) {
      diagnosticOp = access.sourceAccesses()[id];
      return "CV_DEVICE_ADDRESS_NOT_PROVEN";
    }
  return {};
}

StringRef validateCVMasks(triton::FuncOp function,
                          const BatchRewriteWorkspace &access,
                          bool cvControlFlow, unsigned &count,
                          Operation *&diagnosticOp) {
  for (auto [id, fact] : llvm::enumerate(access.facts->accesses())) {
    Value mask;
    if (auto load = dyn_cast<triton::LoadOp>(access.sourceAccesses()[id]))
      mask = load.getMask();
    if (auto store = dyn_cast<triton::StoreOp>(access.sourceAccesses()[id]))
      mask = store.getMask();
    if (!mask || constantTrueMask(mask))
      continue;
    diagnosticOp = access.sourceAccesses()[id];
    if (!fact.mask || !structuredMaskExpr(fact.mask, cvControlFlow)) {
      unsigned budget = 1024;
      if (!cvControlFlow ||
          !structuredControlMask(mask, function, access, budget))
        return "CV_UNSTRUCTURED_MEMORY_MASK";
    }
    if (auto load = dyn_cast<triton::LoadOp>(access.sourceAccesses()[id]);
        load && !isCVZero(load.getOther()))
      return "CV_MASKED_LOAD_REQUIRES_ZERO_OTHER";
    ++count;
  }
  return {};
}

StringRef CVBatchPlan::analyze(const CVLegality &source,
                               ArrayRef<Operation *> validated,
                               const BatchRewriteWorkspace &access,
                               bool cvControlFlow, Operation *&diagnosticOp) {
  if (source.axes.size() != 1)
    return "MULTI_AXIS_PROVENANCE_UNPROVEN";
  auto [axis, factor] = source.axes.front().group;
  loadsToTranspose.clear();
  pointerDeltas.clear();
  divisors.clear();
  // Keep the packaged rank-three backend restriction local to this route.
  // Neither a loop-carried partial sum nor another nonzero C may be reset.
  for (const auto &info : source.dots)
    if (cvControlFlow && !info.zeroAccumulator) {
      diagnosticOp = info.dot;
      return "CV_BATCH_CONTROL_ACCUMULATOR_NOT_VALIDATED";
    }
  // A group that crosses a quotient period needs a discontinuous lane
  // address. The consumer's per-lane assembly before batch MMA is not
  // validated for this path; retain the transactional lane fallback.
  for (Operation *op : validated) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (auto [arg, end] :
           llvm::zip(loop.getRegionIterArgs(), loop.getYieldedValues()))
        if (auto delta = cvPointerRecurrenceDelta(arg, end))
          pointerDeltas.try_emplace(arg, *delta);
    }
    if (!isCVProgramDivision(op, axis))
      continue;
    auto divisor = cvProgramDivisor(op);
    if (!divisor || *divisor <= 0 || *divisor % factor != 0) {
      diagnosticOp = op;
      return "CV_BATCH_QUOTIENT_GROUP_CROSSES_PERIOD";
    }
    divisors.try_emplace(op, *divisor);
  }
  for (auto [id, fact] : llvm::enumerate(access.facts->accesses())) {
    if (!rectangularBatchMask(fact.mask, axis, fact.shape.size())) {
      diagnosticOp = access.sourceAccesses()[id];
      return "CV_BATCH_MASK_RECTANGLE_NOT_PROVEN";
    }
    if (needsCVLoadTranspose(fact))
      loadsToTranspose.insert(access.sourceAccesses()[id]);
  }
  return {};
}

Value rebuildCVPointerRecurrence(Location loc, Value initial, int64_t delta,
                                 scf::ForOp loop, IRRewriter &rewriter) {
  Type ivType = loop.getInductionVar().getType();
  auto integer = dyn_cast<IntegerType>(ivType);
  if (!ivType.isIndex() && (!integer || integer.getWidth() > 64))
    return {};
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(loop.getBody());
  auto asI64 = [&](Value value) -> Value {
    if (ivType.isIndex())
      return rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(),
                                                 value);
    if (integer.getWidth() < 64)
      return rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), value);
    return value;
  };
  Value distance = rewriter.create<arith::SubIOp>(
      loc, asI64(loop.getInductionVar()), asI64(loop.getLowerBound()));
  // The accepted loop has a positive step. Unsigned distance also represents
  // a signed range spanning zero without introducing signed-overflow flags.
  Value iteration =
      rewriter.create<arith::DivUIOp>(loc, distance, asI64(loop.getStep()));
  Value advance = rewriter.create<arith::ConstantIntOp>(loc, delta, 64);
  Value displacement = rewriter.create<arith::MulIOp>(loc, iteration, advance);
  // Repeated i32 addptr deltas are sign-extended for each pointer addition.
  // Accumulate in i64, not i32: truncating the total could change an address
  // after crossing 2 Gi elements even though each individual delta fits i32.
  if (auto tensor = dyn_cast<RankedTensorType>(initial.getType()))
    displacement = rewriter.create<triton::SplatOp>(
        loc, RankedTensorType::get(tensor.getShape(), rewriter.getI64Type()),
        displacement);
  return rewriter.create<triton::AddPtrOp>(loc, initial.getType(), initial,
                                           displacement);
}

namespace {
// Reindex a pure address/predicate DAG, not a tensor-of-pointers transpose sent
// to the memory converter. Expand-dimension axes are permuted with their
// coordinates. A failed construction is discarded by the transactional outer
// rewrite.
Value permuteAddress(Value value, ArrayRef<int32_t> order, IRRewriter &rewriter,
                     unsigned &budget) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type)
    return value;
  if (type.getRank() != static_cast<int>(order.size()) || !budget)
    return {};
  --budget;
  if (llvm::all_of(llvm::enumerate(order), [](auto entry) {
        return entry.index() == static_cast<unsigned>(entry.value());
      }))
    return value;
  Operation *op = value.getDefiningOp();
  if (!op || op->getNumResults() != 1)
    return {};
  SmallVector<int64_t> shape;
  for (int axis : order)
    shape.push_back(type.getDimSize(axis));
  auto target = RankedTensorType::get(shape, type.getElementType());
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (!dense || !dense.isSplat())
      return {};
    return rewriter.create<arith::ConstantOp>(op->getLoc(), target,
                                              dense.reshape(target));
  }
  if (auto trans = dyn_cast<triton::TransOp>(op)) {
    SmallVector<int32_t> composed;
    for (int axis : order)
      composed.push_back(trans.getOrder()[axis]);
    return permuteAddress(trans.getSrc(), composed, rewriter, budget);
  }
  SmallVector<Value> operands;
  NamedAttrList attrs(op->getAttrs());
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
    int oldAxis = expand.getAxis();
    SmallVector<int32_t> sourceOrder;
    for (auto [index, axis] : llvm::enumerate(order)) {
      if (axis == oldAxis)
        attrs.set("axis", rewriter.getI32IntegerAttr(index));
      else
        sourceOrder.push_back(axis - (axis > oldAxis));
    }
    operands.push_back(
        permuteAddress(expand.getSrc(), sourceOrder, rewriter, budget));
  } else {
    auto name = op->getName().getStringRef();
    if (name != "tt.splat" && name != "tt.broadcast" && name != "tt.addptr" &&
        name != "arith.addi" && name != "arith.subi" && name != "arith.muli" &&
        name != "arith.divsi" && name != "arith.remsi" &&
        name != "arith.extsi" && name != "arith.extui" &&
        name != "arith.trunci" && name != "arith.cmpi" && name != "arith.andi")
      return {};
    for (Value operand : op->getOperands())
      operands.push_back(permuteAddress(operand, order, rewriter, budget));
  }
  if (llvm::any_of(operands, [](Value operand) { return !operand; }))
    return {};
  OperationState state(op->getLoc(), op->getName());
  state.addOperands(operands);
  state.addTypes(target);
  state.addAttributes(attrs.getAttrs());
  return rewriter.create(state)->getResult(0);
}
} // namespace

// A per-lane transpose assembled by insert_slice before batch MMA is not
// supported by the packaged backend. Load the contiguous batch first, then
// transpose the two matrix axes once. Keep the leading lane axis fixed.
BatchResult<CVTransposedLoad>
rewriteTransposedCVLoad(triton::LoadOp load, RankedTensorType type,
                        llvm::function_ref<Value(Value, RankedTensorType)> lift,
                        IRRewriter &rewriter) {
  using Result = BatchResult<CVTransposedLoad>;
  auto decline = [](StringRef reason) {
    return Result::decline({reason.str(), "rewrite", {}, {}, {}, {}});
  };
  if (load.getIsVolatile())
    return decline("CV_BATCH_VOLATILE_TRANSPOSE_NOT_VALIDATED");

  constexpr int32_t order[] = {0, 2, 1};
  unsigned budget = 4096;
  auto materialize = [&](Value operand) -> Value {
    if (!operand)
      return {};
    auto element = getElementTypeOrSelf(operand.getType());
    auto target = RankedTensorType::get(type.getShape(), element);
    Value lifted = lift(operand, target);
    return lifted ? permuteAddress(lifted, order, rewriter, budget) : Value{};
  };
  Value ptr = materialize(load.getPtr());
  if (!ptr)
    return decline("CV_BATCH_LOAD_LAYOUT_NOT_PROVEN");
  Value mask = materialize(load.getMask());
  Value other = materialize(load.getOther());
  if ((load.getMask() && !mask) || (load.getOther() && !other))
    return decline("CV_BATCH_MASK_LAYOUT_NOT_PROVEN");

  auto loaded = rewriter.create<triton::LoadOp>(
      load.getLoc(), ptr, mask, other, load.getBoundaryCheck(),
      load.getPadding(), load.getCache(), load.getEvict(), false);
  auto restored = rewriter.create<triton::TransOp>(
      load.getLoc(), type, loaded, rewriter.getDenseI32ArrayAttr(order));
  return Result::success({loaded, restored.getResult()});
}
} // namespace mlir::triton::cfg
