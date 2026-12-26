// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/CVMemory.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>

namespace mlir::triton::cfg {
bool isCVZero(Value value) {
  // Stock block-pointer normalization materializes scalar zero + tt.splat,
  // whereas the frontend usually emits a dense zero. Recognize both exact
  // representations without accepting NaN, nonzero, or device-loaded other.
  if (auto splat =
          value ? value.getDefiningOp<triton::SplatOp>() : triton::SplatOp{})
    value = splat.getSrc();
  auto c =
      value ? value.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp{};
  if (c) {
    if (auto scalar = dyn_cast<FloatAttr>(c.getValue()))
      return scalar.getValue().isZero();
    if (auto scalar = dyn_cast<IntegerAttr>(c.getValue()))
      return scalar.getValue().isZero();
    if (auto integer = dyn_cast<DenseIntElementsAttr>(c.getValue()))
      return integer.isSplat() && integer.getSplatValue<APInt>().isZero();
  }
  auto dense =
      c ? dyn_cast<DenseFPElementsAttr>(c.getValue()) : DenseFPElementsAttr{};
  return dense && dense.isSplat() && dense.getSplatValue<APFloat>().isZero();
}

BatchVariation CVAxisDependencies::get(Value value) const {
  auto it = values.find(value);
  return it == values.end() ? BatchVariation::Unknown : it->second;
}

CVAxisRole CVAxisDependencies::classify(triton::DotOp dot) const {
  auto a = get(dot.getA()), b = get(dot.getB());
  if (a == BatchVariation::Unknown || b == BatchVariation::Unknown)
    return CVAxisRole::Unknown;
  if (a == b)
    return a == BatchVariation::Varying ? CVAxisRole::Independent
                                        : CVAxisRole::Invariant;
  return a == BatchVariation::Varying ? CVAxisRole::M : CVAxisRole::N;
}

void CVLegality::recordAxis(CVGroupAxis group,
                            const BatchRewriteWorkspace &control) {
  axes.push_back({group, control.snapshotVariation()});
}

StringRef CVLegality::validateLoops(ArrayRef<Operation *> operations,
                                    Operation *&diagnosticOp) const {
  // All original lanes must agree on the loop bounds and iteration order.
  for (Operation *op : operations)
    if (auto loop = dyn_cast<scf::ForOp>(op))
      for (const auto &axis : axes)
        for (Value bound :
             {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()})
          if (axis.get(bound) != BatchVariation::Uniform) {
            diagnosticOp = op;
            return "CV_VARYING_LOOP_BOUND";
          }
  return {};
}

static std::optional<CVDotInput>
traceDotInput(Value value, const BatchRewriteWorkspace &access) {
  std::array<int32_t, 2> axes{0, 1};
  for (unsigned budget = 4096; budget; --budget) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    Operation *op = value.getDefiningOp();
    if (!type || type.getRank() != 2 || !op)
      return std::nullopt;
    if (isa<triton::LoadOp>(op)) {
      auto &ids = access.sourceIDsByOp();
      auto it = ids.find(op);
      if (it == ids.end())
        return std::nullopt;
      return CVDotInput{it->second, axes};
    }
    if (auto trans = dyn_cast<triton::TransOp>(op)) {
      for (auto &axis : axes)
        axis = trans.getOrder()[axis];
      value = trans.getSrc();
    } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
      value = op->getOperand(0);
    } else {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

void CVLegality::collectDots(ArrayRef<Operation *> operations,
                             const BatchRewriteWorkspace &access) {
  dots.clear();
  integer = false;
  for (Operation *op : operations) {
    auto dot = dyn_cast<triton::DotOp>(op);
    if (!dot)
      continue;
    integer |= cast<RankedTensorType>(dot.getA().getType())
                   .getElementType()
                   .isSignlessInteger(8);
    // A missing trace only rules out consumers that need a direct load
    // origin. Cloned lanes and spatial projection have their own proofs.
    auto &info = dots.emplace_back(CVDotInfo{
        dot,
        {traceDotInput(dot.getA(), access), traceDotInput(dot.getB(), access)},
        {},
        isCVZero(dot.getC()),
        cvAccumulatorSlot(dot)});
    for (const auto &axis : axes)
      info.roles.push_back(axis.classify(dot));
  }
}

StringRef CVLegality::validateDots(bool hasControlFlow,
                                   Operation *&diagnosticOp) const {
  // Runtime grid ABI is still single-axis, even if we collected both axes.
  if (axes.size() != 1)
    return "MULTI_AXIS_PROVENANCE_UNPROVEN";
  for (const auto &info : dots) {
    auto dot = info.dot;
    auto role = info.roles.front();
    auto acc = axes.front().get(dot.getC());
    if (role == CVAxisRole::Unknown || acc == BatchVariation::Unknown) {
      diagnosticOp = dot;
      return "VALUE_VARIATION_UNKNOWN";
    }
    if (!hasControlFlow && role != CVAxisRole::M && role != CVAxisRole::N &&
        acc == BatchVariation::Uniform && !info.zeroAccumulator) {
      diagnosticOp = dot;
      return "CV_SHARED_ACCUMULATOR_NOT_VALIDATED";
    }
  }
  return {};
}

bool CVLegality::requiresSpatial() const {
  // Preserve the main branch's route for invariant operands. The spatial
  // proof will reject a dot with no concatenated dimension.
  return llvm::any_of(dots, [&](const CVDotInfo &info) {
    return llvm::any_of(info.roles, [](CVAxisRole role) {
      return role != CVAxisRole::Independent;
    });
  });
}

bool isCVElementwise(Operation *op) {
  auto desc = lookupBatchOp(op->getName().getStringRef());
  return desc &&
         (desc->model == BatchModel::Elementwise ||
          desc->model == BatchModel::IndexCast || isa<triton::AddPtrOp>(op));
}

StringRef validateCVDot(triton::DotOp dot) {
  auto a = cast<RankedTensorType>(dot.getA().getType());
  auto b = cast<RankedTensorType>(dot.getB().getType());
  auto c = cast<RankedTensorType>(dot.getC().getType());
  if (a.getRank() != 2 || b.getRank() != 2 || c.getRank() != 2)
    return "CV_REQUIRES_RANK_TWO_DOT";
  auto element = a.getElementType();
  bool floatingDot = (element.isF16() || element.isBF16() || element.isF32()) &&
                     c.getElementType().isF32();
  bool integerDot =
      element.isSignlessInteger(8) && c.getElementType().isSignlessInteger(32);
  if (!(floatingDot || integerDot) || b.getElementType() != element ||
      dot.getType() != c)
    return "CV_UNSUPPORTED_DOT_TYPE";
  return {};
}

// Describe which original load coordinates feed dot M/K and K/N. The launch
// proof permits output tails only: no observed result may consume an undefined
// reduction lane from the packaged masked batch-DMA implementation.
std::optional<llvm::json::Object>
CVLegality::maskContract(const BatchRewriteWorkspace &access) const {
  if (dots.size() != 1)
    return std::nullopt;
  using A = llvm::json::Array;
  A inputs, outputs;
  for (auto [operand, input] : llvm::enumerate(dots.front().inputs)) {
    if (!input)
      return std::nullopt;
    inputs.push_back(
        llvm::json::Object{{"access", input->accessID},
                           {"operand", static_cast<int64_t>(operand)},
                           {"axes", A{input->axes[0], input->axes[1]}}});
  }
  for (auto [id, fact] : llvm::enumerate(access.facts->accesses())) {
    if (!fact.write)
      continue;
    auto store = dyn_cast<triton::StoreOp>(access.sourceAccesses()[id]);
    if (!store)
      return std::nullopt;
    outputs.push_back(static_cast<int64_t>(id));
  }
  if (outputs.empty())
    return std::nullopt;
  return llvm::json::Object{{"version", 1},
                            {"inputs", std::move(inputs)},
                            {"outputs", std::move(outputs)}};
}

int CVSpatialAxis::dim(Value v) const {
  auto it = expanded.find(v);
  return it == expanded.end() ? NoMergeDim : it->second;
}

int CVSpatialAxis::operandDim(OpOperand &use) const {
  Value value = use.get();
  if (!isa<RankedTensorType>(value.getType()))
    return NoMergeDim;
  Operation *op = use.getOwner();
  unsigned index = use.getOperandNumber();
  if (auto dot = dyn_cast<triton::DotOp>(op)) {
    // M grows A and C; N grows B and C. Never project the K dimension.
    int d = dim(dot.getResult());
    return index == 2 || static_cast<int>(index) == d ? d : NoMergeDim;
  }
  if (isa<triton::LoadOp, triton::StoreOp>(op))
    return dim(op->getOperand(0)); // ptr, mask, other and store value
  if (isa<scf::ForOp>(op) && index >= 3)
    return dim(op->getResult(index - 3));
  if (isa<scf::YieldOp>(op))
    return dim(op->getParentOp()->getResult(index));
  if (isa<triton::ExpandDimsOp, triton::TransOp, triton::BroadcastOp>(op))
    return dim(value);
  return op->getNumResults() ? dim(op->getResult(0)) : NoMergeDim;
}

Type CVSpatialPlan::resultType(Value value) const {
  Type type = value.getType();
  for (const auto &axis : axes) {
    int dimension = axis.dim(value);
    if (dimension >= 0)
      type = axis.wider(type, dimension);
  }
  return type;
}

RankedTensorType CVSpatialAxis::wider(Type old, int d) const {
  auto t = dyn_cast<RankedTensorType>(old);
  if (!t || d < 0 || d >= t.getRank())
    return {};
  SmallVector<int64_t> shape(t.getShape());
  shape[d] *= factor; // caller's tensor budget already bounds this product
  return RankedTensorType::get(shape, t.getElementType());
}

// Follow every input, including the mask and fill value of a load. Mark
// values when visited so common subexpressions and backedges are linear.
static bool dependsOnCVProduct(SmallVectorImpl<Value> &pending,
                               scf::ForOp commonLoop = {}) {
  llvm::DenseSet<Value> seen;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (commonLoop && arg.getOwner() == commonLoop.getBody() &&
          arg.getArgNumber()) {
        unsigned slot = arg.getArgNumber() - 1;
        pending.push_back(commonLoop.getInitArgs()[slot]);
        pending.push_back(commonLoop.getYieldedValues()[slot]);
      }
      continue;
    }
    Operation *producer = value.getDefiningOp();
    if (isa<triton::DotOp>(producer) || producer->getNumRegions())
      return true;
    llvm::append_range(pending, producer->getOperands());
  }
  return false;
}

// CombineDotAdd can turn f(dot0) + dot1 into dot1(A, B, f(dot0)). Only
// recognize a straight-line group whose original products are independent,
// all start at zero and at least one can participate in this fold. This
// information never authorizes changing a normalized operand or its order.
unsigned countCVProductsBeforeCombine(ModuleOp module) {
  auto funcs = module.getOps<triton::FuncOp>();
  if (!llvm::hasSingleElement(funcs) ||
      !(*funcs.begin()).getBody().hasOneBlock())
    return 0;
  SmallVector<Value> inputs;
  bool canFold = false;
  for (Operation &op : (*funcs.begin()).getBody().front()) {
    if (op.getNumRegions() || isa<triton::CallOp>(op))
      return 0;
    auto dot = dyn_cast<triton::DotOp>(op);
    if (!dot)
      continue;
    if (!isCVZero(dot.getC()))
      return 0;
    inputs.push_back(dot.getA());
    inputs.push_back(dot.getB());
    canFold |= dot->hasOneUse() &&
               isa<arith::AddFOp, arith::AddIOp>(*dot->user_begin());
  }
  unsigned count = inputs.size() / 2;
  return canFold && count > 1 && !dependsOnCVProduct(inputs) ? count : 0;
}

namespace {
// Start from the inputs, not the users of a product. This admits an arbitrary
// shared pointwise epilogue and read-only fanout, while following dependencies
// through casts, address arithmetic, mask operands and load fill values.
StringRef checkSpatialDotGroup(const CVLegality &facts,
                               const BatchFacts &memory,
                               unsigned sourceProducts) {
  if (facts.dots.size() == 1)
    return {};
  // A branch in the epilogue does not make the products loop-carried.
  // Require the same entry block or the same immediate, top-level loop.
  Block *block = facts.dots.front().dot->getBlock();
  auto commonLoop = dyn_cast<scf::ForOp>(block->getParentOp());
  if (!isa<triton::FuncOp>(block->getParentOp()) &&
      (!commonLoop || !isa<triton::FuncOp>(commonLoop->getParentOp())))
    return "CV_SPATIAL_DOT_RECURRENCE_NOT_PROVEN";
  SmallVector<Value> pending;
  for (const auto &info : facts.dots) {
    auto dot = info.dot;
    if (dot->getBlock() != block)
      return "CV_SPATIAL_DOT_RECURRENCE_NOT_PROVEN";
    pending.push_back(dot.getA());
    pending.push_back(dot.getB());
    if (commonLoop) {
      // The first supported group of recurrences has one loop and one
      // distinct zero-initialized iter_arg per product. Skip exactly its own
      // backedge. Any use as a matrix still follows the loop-carried value.
      if (!info.accumulatorSlot)
        return "CV_SPATIAL_DOT_RECURRENCE_NOT_PROVEN";
      // A consumer can incorrectly share the first product between two
      // non-zero initializations. Keep the existing independent-lane path
      // until distinct non-zero accumulators are supported downstream.
      if (!isCVZero(commonLoop.getInitArgs()[*info.accumulatorSlot]))
        return "CV_SPATIAL_MULTIDOT_NONZERO_INIT";
      continue;
    }
    // C may now encode a post-product sum. A and B must always pass
    // dependency analysis, even with evidence from the original program.
    if (facts.dots.size() != sourceProducts)
      pending.push_back(dot.getC());
  }
  if (commonLoop)
    llvm::append_range(pending, commonLoop->getOperands().take_front(3));
  if (dependsOnCVProduct(pending, commonLoop))
    return "CV_SPATIAL_DOT_DEPENDENCY";

  auto direction = facts.dots.front().roles.front();
  if (direction != CVAxisRole::M && direction != CVAxisRole::N)
    return "CV_SPATIAL_DOT_AXIS_NOT_PROVEN";
  for (const auto &info : facts.dots)
    if (info.roles.front() != direction)
      return "CV_SPATIAL_MIXED_AXES";

  // No ordering proof is available for a write followed by a reload via
  // the same argument. Aliasing between distinct arguments is still checked
  // by the existing byte-domain guard, including every output.
  llvm::DenseSet<int> destinations;
  for (const auto &access : memory.accesses())
    if (access.write && !destinations.insert(access.root).second)
      return "UNPROVEN_MEMORY_NONINTERFERENCE";
  for (const auto &access : memory.accesses())
    if (!access.write && destinations.contains(access.root))
      return "UNPROVEN_MEMORY_NONINTERFERENCE";
  return {};
}

class SpatialAnalysis {
  static constexpr int NoMergeDim = CVSpatialAxis::NoMergeDim;
  CVSpatialAxis projection;
  const CVLegality &facts;
  ArrayRef<Operation *> nested;
  std::string &reason;

  int dim(Value value) const { return projection.dim(value); }
  LogicalResult reject(llvm::StringRef why) {
    reason = why.str();
    return failure();
  }

  LogicalResult findCoordinate() {
    auto &pid = projection.pid;
    auto &coordinate = projection.coordinate;
    auto &tile = projection.tile;
    for (Operation *op : nested) {
      if (auto p = dyn_cast<triton::GetProgramIdOp>(op);
          p && p.getAxisAsInt() == projection.gridAxis) {
        if (pid)
          return reject("CV_SPATIAL_MULTIPLE_PROGRAM_IDS");
        pid = p;
      }
    }
    if (!pid)
      return reject("CV_SPATIAL_COORDINATE_NOT_PROVEN");
    llvm::DenseSet<Operation *> prefix{pid.getOperation()};
    for (Operation *op : nested) {
      auto add = dyn_cast<arith::AddIOp>(op);
      if (!add)
        continue;
      for (unsigned side = 0; side != 2; ++side) {
        auto s = add->getOperand(side).getDefiningOp<triton::SplatOp>();
        auto r = add->getOperand(1 - side).getDefiningOp<triton::MakeRangeOp>();
        auto mul =
            s ? s.getSrc().getDefiningOp<arith::MulIOp>() : arith::MulIOp{};
        if (!mul || !r || r.getStart() != 0)
          continue;
        Value c = mul.getLhs() == pid.getResult()   ? mul.getRhs()
                  : mul.getRhs() == pid.getResult() ? mul.getLhs()
                                                    : Value{};
        auto constant = c ? c.getDefiningOp<arith::ConstantIntOp>()
                          : arith::ConstantIntOp{};
        if (!constant || constant.value() != r.getEnd())
          continue;
        if (coordinate)
          return reject("CV_SPATIAL_MULTIPLE_COORDINATES");
        coordinate = add;
        tile = r.getEnd();
        prefix.insert(mul.getOperation());
        prefix.insert(s.getOperation());
      }
    }
    if (!coordinate || tile <= 0 || projection.factor <= 1 ||
        tile > (1 << 20) / projection.factor)
      return reject("CV_SPATIAL_COORDINATE_NOT_PROVEN");
    // No pid-dependent scalar bias, indirect batch offset, side effect, or
    // second interpretation of this pid may escape the recognized chain.
    for (Operation *op : prefix)
      for (Operation *user : op->getUsers())
        if (user != coordinate.getOperation() && !prefix.contains(user))
          return reject("CV_SPATIAL_PROGRAM_USE_NOT_PROVEN");
    return success();
  }

  // Infer one concatenated dimension through SSA and region recurrences
  // BEFORE rewriting. Joining init/yield at a loop is a monotone fixed point:
  // a uniform zero init may feed a lane-varying accumulator on later trips.
  // It must therefore be widened even on the first (or zero) iteration.
  LogicalResult inferDimensions() {
    auto &expanded = projection.expanded;
    auto coordinate = projection.coordinate;
    expanded[coordinate.getResult()] = 0;
    bool changed = false;
    auto mark = [&](Value value, int d) -> LogicalResult {
      if (d < 0)
        return success();
      if (!projection.wider(value.getType(), d))
        return reject("CV_SPATIAL_SCALAR_RESULT_NOT_SUPPORTED");
      int old = dim(value);
      if (old >= 0 && old != d)
        return reject("CV_SPATIAL_MIXED_AXES");
      if (old < 0) {
        expanded[value] = d;
        changed = true;
      }
      return success();
    };
    auto join = [&](ValueRange values, int &d) -> LogicalResult {
      for (Value value : values)
        if (dim(value) >= 0) {
          if (d >= 0 && d != dim(value))
            return reject("CV_SPATIAL_MIXED_AXES");
          d = dim(value);
        }
      return success();
    };
    for (unsigned iteration = 0; iteration != 64; ++iteration) {
      changed = false;
      for (Operation *op : nested) {
        if (op == coordinate.getOperation() || isa<scf::YieldOp>(op))
          continue;
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          if (dim(loop.getLowerBound()) >= 0 ||
              dim(loop.getUpperBound()) >= 0 || dim(loop.getStep()) >= 0)
            return reject("CV_SPATIAL_VARYING_CONTROL");
          auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
          for (auto [init, arg, end, result] :
               llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                         yield.getOperands(), loop.getResults())) {
            int d = NoMergeDim;
            if (failed(join({init, arg, end, result}, d)) ||
                failed(mark(arg, d)) || failed(mark(result, d)))
              return failure();
          }
          continue;
        }
        if (auto branch = dyn_cast<scf::IfOp>(op)) {
          if (dim(branch.getCondition()) >= 0)
            return reject("CV_SPATIAL_VARYING_CONTROL");
          for (auto [i, result] : llvm::enumerate(branch.getResults())) {
            int d = dim(result);
            for (Region &region : branch->getRegions())
              if (!region.empty()) {
                Value end = region.front().getTerminator()->getOperand(i);
                if (failed(join({end}, d)))
                  return failure();
              }
            if (failed(mark(result, d)))
              return failure();
          }
          continue;
        }
        if (auto dot = dyn_cast<triton::DotOp>(op)) {
          int a = dim(dot.getA()), b = dim(dot.getB());
          if (a < 0 && b < 0)
            continue; // An outer recurrence may become known next iteration.
          if (!((a == 0 && b == NoMergeDim) || (a == NoMergeDim && b == 1)))
            return reject("CV_SPATIAL_DOT_AXIS_NOT_PROVEN");
          int d = a == 0 ? 0 : 1;
          if (dim(dot.getC()) >= 0 && dim(dot.getC()) != d)
            return reject("CV_SPATIAL_ACCUMULATOR_AXIS_NOT_PROVEN");
          if (failed(mark(dot.getResult(), d)))
            return failure();
          continue;
        }
        int d = NoMergeDim;
        if (failed(join(op->getOperands(), d)))
          return failure();
        if (d < 0)
          continue;
        if (auto expand = dyn_cast<triton::ExpandDimsOp>(op))
          d += expand.getAxis() <= d;
        else if (auto trans = dyn_cast<triton::TransOp>(op)) {
          auto order = trans.getOrder();
          d = std::find(order.begin(), order.end(), d) - order.begin();
        } else if (auto broadcast = dyn_cast<triton::BroadcastOp>(op)) {
          if (cast<RankedTensorType>(broadcast.getSrc().getType())
                  .getDimSize(d) != broadcast.getType().getDimSize(d))
            return reject("CV_SPATIAL_BROADCAST_AXIS_NOT_PROVEN");
        } else if (!(isCVElementwise(op) ||
                     isa<triton::LoadOp, triton::StoreOp>(op)))
          return reject("CV_SPATIAL_OPERATION_NOT_SUPPORTED");
        for (Value result : op->getResults())
          if (failed(mark(result, d)))
            return failure();
      }
      if (!changed)
        return success();
    }
    return reject("CV_SPATIAL_RECURRENCE_BUDGET_EXCEEDED");
  }

  // Independence from pid does not prove that a value can be repeated
  // within a tile. In particular, never extend an independent K range.
  bool planUniform(Value value, int d, unsigned depth = 0) {
    auto key = std::make_pair(value, d);
    if (projection.uniformUses.count(key))
      return true;
    Operation *op = value.getDefiningOp();
    if (!op || dim(value) >= 0 || depth > 128 ||
        !projection.wider(value.getType(), d))
      return false;
    CVSpatialAxis::UniformUse use;
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
      if (!dense || !dense.isSplat())
        return false;
    } else if (auto b = dyn_cast<triton::BroadcastOp>(op)) {
      if (cast<RankedTensorType>(b.getSrc().getType()).getDimSize(d) != 1)
        use.inputDim = d;
    } else if (auto e = dyn_cast<triton::ExpandDimsOp>(op)) {
      if (d == e.getAxis())
        use.repeatSingleton = true;
      else
        use.inputDim = d - (d > e.getAxis());
    } else if (auto t = dyn_cast<triton::TransOp>(op)) {
      use.inputDim = t.getOrder()[d];
    } else if (!isa<triton::SplatOp>(op)) {
      if (!isCVElementwise(op) || op->getNumResults() != 1)
        return false;
      for (Value input : op->getOperands())
        if (auto type = dyn_cast<RankedTensorType>(input.getType());
            type && type.getShape() !=
                        cast<RankedTensorType>(value.getType()).getShape())
          return false;
      use.inputDim = d;
    }
    if (use.inputDim >= 0)
      for (Value input : op->getOperands())
        if (isa<RankedTensorType>(input.getType()) &&
            !planUniform(input, use.inputDim, depth + 1))
          return false;
    projection.uniformUses.try_emplace(key, use);
    return true;
  }

  LogicalResult validateUses(Operation *op) {
    if (op == projection.coordinate.getOperation())
      return success();
    for (OpOperand &use : op->getOpOperands()) {
      const int d = projection.operandDim(use);
      int actual = dim(use.get());
      if (actual == d)
        continue;
      if (actual >= 0)
        return reject("CV_SPATIAL_MIXED_AXES");
      if (planUniform(use.get(), d))
        continue;
      if (isa<scf::ForOp>(op))
        return reject("CV_SPATIAL_UNIFORM_INIT_NOT_PROVEN");
      if (isa<scf::YieldOp>(op))
        return reject("CV_SPATIAL_UNIFORM_YIELD_NOT_PROVEN");
      return reject("CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN");
    }
    return success();
  }

  LogicalResult validateProjection() {
    for (const auto &info : facts.dots) {
      auto dot = info.dot;
      int d = dim(dot.getResult());
      if (d == NoMergeDim ||
          info.roles.front() != (d == 0 ? CVAxisRole::M : CVAxisRole::N))
        return reject("CV_SPATIAL_DOT_AXIS_NOT_PROVEN");
    }
    for (Operation *op : nested) {
      if (auto store = dyn_cast<triton::StoreOp>(op);
          store && dim(store.getPtr()) == NoMergeDim)
        return reject("CV_SPATIAL_STORE_NOT_CONCATENATED");
      if (auto load = dyn_cast<triton::LoadOp>(op);
          load && (dim(load.getPtr()) != dim(load.getResult()) ||
                   (load.getIsVolatile() && dim(load.getPtr()) == NoMergeDim)))
        return reject("CV_SPATIAL_LOAD_AXIS_NOT_PROVEN");
      if (failed(validateUses(op)))
        return failure();
    }
    return success();
  }

public:
  SpatialAnalysis(const CVLegality &facts, ArrayRef<Operation *> operations,
                  std::string &reason)
      : facts(facts), nested(operations), reason(reason) {
    static_cast<CVGroupAxis &>(projection) = facts.axes.front().group;
  }

  FailureOr<CVSpatialPlan> run() {
    if (failed(findCoordinate()) || failed(inferDimensions()) ||
        failed(validateProjection()))
      return failure();
    CVSpatialPlan plan;
    plan.direction = facts.dots.front().roles.front();
    for (const auto &info : facts.dots)
      if (info.accumulatorSlot)
        plan.accumulators[info.dot->getParentOp()].push_back(
            *info.accumulatorSlot);
    plan.axes.push_back(std::move(projection));
    return plan;
  }
};
} // namespace

BatchResult<CVRewritePlan>
analyzeCVLegality(triton::FuncOp function, ArrayRef<Operation *> operations,
                  BatchRewriteWorkspace &workspace, CVGroupAxis group,
                  const BatchRequest &request, bool controlFlow,
                  StringRef staticReason, BatchRewriteReport &report) {
  using Result = BatchResult<CVRewritePlan>;
  auto batchMatmul = request.cvBatchMatmul;
  Operation *diagnosticOp = operations.back();
  auto decline = [&](StringRef why) {
    return Result::decline(
        snapshotBatchDiagnostic(diagnosticOp, "analysis", why));
  };

  CVLegality facts;
  facts.recordAxis(group, workspace);
  if (controlFlow)
    if (auto why = facts.validateLoops(operations, diagnosticOp); !why.empty())
      return decline(why);
  if (auto why = validateCVAccesses(workspace, diagnosticOp); !why.empty())
    return decline(why);
  report.cvMode = "independent_batch_v1";
  facts.collectDots(operations, workspace);
  if (auto why = facts.validateDots(controlFlow, diagnosticOp); !why.empty())
    return decline(why);

  // Preserve the original-domain obligations and rejection diagnostics.
  // Only a successful finalizer can turn these into an executable guard.
  if (failed(planBatchMemoryEffects(function.getBody().front(), workspace,
                                    diagnosticOp)))
    return decline("UNPROVEN_MEMORY_NONINTERFERENCE");
  auto guard = encodeBatchPendingGuard(
      *workspace.facts, workspace.pendingEffects,
      workspace.pendingTerminalReads, group.gridAxis, group.factor);
  if (!guard)
    return Result::error(snapshotBatchDiagnostic(function, "analysis",
                                                 "invalid pending CV guard"));
  report.guardJSON = std::move(*guard);
  CVRewritePlan plan;
  plan.integer = facts.integer;
  report.cvLowering = "batched_matmul";
  if (auto why = validateCVMasks(function, workspace, controlFlow,
                                 report.structuredMasks, diagnosticOp);
      !why.empty())
    return decline(why);

  // A failed strategy proof leaves the source intact. Select the existing
  // per-program clone here, without collecting memory and variation twice.
  // Straight-line groups have no such fallback for a failed spatial proof.
  auto cannotFuse = [&](StringRef why) {
    if (!controlFlow)
      return decline(why);
    CVRewritePlan lanes;
    lanes.strategy = BatchStrategy::MatrixStaticLanes;
    lanes.fusionRejection = why.str();
    return Result::success(std::move(lanes));
  };
  if (!staticReason.empty())
    return cannotFuse(staticReason);
  if (facts.requiresSpatial()) {
    diagnosticOp = function;
    if (auto why = checkSpatialDotGroup(facts, *workspace.facts,
                                        request.cvSourceProducts);
        !why.empty())
      return cannotFuse(why);
    std::string reason;
    auto spatial = SpatialAnalysis(facts, operations, reason).run();
    if (failed(spatial))
      return cannotFuse(reason);
    plan.strategy = BatchStrategy::MatrixSpatial;
    plan.spatial = std::move(*spatial);
    return Result::success(std::move(plan));
  }

  if (controlFlow && !batchMatmul.value_or(false))
    return cannotFuse("CV_LOOP_BATCH_MATMUL_DISABLED");

  // The stock consumer cannot lower int8 -> int32 rank-three MMA.
  if (facts.integer) {
    if (controlFlow)
      return cannotFuse("CV_INTEGER_BATCH_MATMUL_UNAVAILABLE");
    plan.strategy = BatchStrategy::MatrixStaticLanes;
    return Result::success(std::move(plan));
  }
  bool batchMMA = batchMatmul.value_or(false);
  std::optional<llvm::json::Object> contract;
  int axis = facts.axes.front().group.gridAxis;
  if (!batchMatmul.has_value() && !controlFlow && !report.structuredMasks &&
      llvm::none_of(operations, [&](Operation *op) {
        return isCVProgramDivision(op, axis);
      })) {
    contract = facts.maskContract(workspace);
    batchMMA = contract.has_value();
  }
  if (batchMMA) {
    if (auto why = plan.batch.emplace().analyze(facts, operations, workspace,
                                                controlFlow, diagnosticOp);
        !why.empty())
      return cannotFuse(why);
    if (!contract)
      contract = facts.maskContract(workspace);
    if (!contract)
      return cannotFuse("CV_MASKED_DOT_COORDINATES_NOT_PROVEN");
    plan.batch->maskContract = std::move(*contract);
  } else if (report.structuredMasks) {
    plan.strategy = BatchStrategy::MatrixStaticLanes;
  }
  return Result::success(std::move(plan));
}
} // namespace mlir::triton::cfg
