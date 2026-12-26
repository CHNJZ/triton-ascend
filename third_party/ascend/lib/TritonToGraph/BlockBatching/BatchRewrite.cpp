// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/BatchFactsJSON.h"
#include "TritonToGraph/BlockBatching/BatchLayoutPlan.h"
#include "TritonToGraph/BlockBatching/BatchLoopForm.h"
#include "TritonToGraph/BlockBatching/BatchLoopLegality.h"
#include "TritonToGraph/BlockBatching/BatchLoopTransform.h"
#include "TritonToGraph/BlockBatching/BatchMemoryRewriter.h"
#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/BatchPlan.h"
#include "TritonToGraph/BlockBatching/BatchRangeAnalysis.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "TritonToGraph/BlockBatching/CVMemory.h"
#include "TritonToGraph/BlockBatching/CVSpatial.h"
#include "TritonToGraph/BlockBatching/ControlFlowModels.h"
#include "TritonToGraph/BlockBatching/ElementwiseModels.h"
#include "TritonToGraph/BlockBatching/MemoryModels.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/BlockBatching/ShapeModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include <functional>
#include <optional>

namespace mlir::triton::cfg {
namespace {
Type scalar(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.getElementType();
  return type;
}

bool supportedType(Type type, unsigned indexBits = 0) {
  if (auto tensor = dyn_cast<RankedTensorType>(type)) {
    if (tensor.getEncoding() || !tensor.hasStaticShape())
      return false;
    int64_t elements = 1;
    for (int64_t extent : tensor.getShape()) {
      if (extent <= 0 || extent > (1 << 20) / elements)
        return false;
      elements *= extent;
    }
    type = tensor.getElementType();
    if (type.isIndex())
      return false; // Tensor index needs a separate legal representation.
  }
  if (type.isIndex())
    return indexBits == 64;
  if (auto ptr = dyn_cast<triton::PointerType>(type)) {
    if (ptr.getAddressSpace() != 1)
      return false;
    type = ptr.getPointeeType();
  }
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth() == 1 || integer.getWidth() == 8 ||
           integer.getWidth() == 32 || integer.getWidth() == 64;
  return type.isF16() || type.isBF16() || type.isF32();
}

bool hasByteType(Type type) {
  type = scalar(type);
  if (auto ptr = dyn_cast<triton::PointerType>(type))
    type = ptr.getPointeeType();
  return type.isInteger(8);
}
bool byteOperationSupported(Operation *op, bool cv) {
  bool usesByte = llvm::any_of(op->getOperandTypes(), hasByteType) ||
                  llvm::any_of(op->getResultTypes(), hasByteType);
  if (!usesByte)
    return true;
  auto name = op->getName().getStringRef();
  // Integer CV keeps the original signedness, bit width, K reduction and
  // loop recurrence. These are lane-wise operations, not byte host ABI or
  // a new cross-lane reduction. Existing control/effect/attribute proofs
  // still apply; in particular nsw/nuw arithmetic is not admitted.
  if (cv &&
      (isa<scf::ForOp, scf::IfOp, scf::YieldOp, triton::DotOp>(op) ||
       name == "arith.extsi" || name == "arith.extui" ||
       name == "arith.trunci" || name == "arith.addi" || name == "arith.subi" ||
       name == "arith.muli" || name == "arith.andi" || name == "arith.ori" ||
       name == "arith.xori"))
    return true;
  if (name == "tt.bitcast") {
    if (isBatchBoolToByteCast(op)) {
      // Only the frontend's explicit, byte-stored bool load contract is
      // admitted. Arbitrary ptr<i1> arithmetic is not assigned a byte size.
      return llvm::all_of(op->getUsers(), [](Operation *user) {
        return isBatchNormalizedBoolLoad(user);
      });
    }
    auto source =
        dyn_cast<triton::PointerType>(scalar(op->getOperand(0).getType()));
    auto result =
        dyn_cast<triton::PointerType>(scalar(op->getResult(0).getType()));
    return source && result && source.getPointeeType().isInteger(8) &&
           result.getPointeeType().isInteger(8);
  }
  return name == "arith.constant" || name == "arith.cmpi" ||
         name == "arith.select" || name == "tt.splat" || name == "tt.unsplat" ||
         name == "tt.expand_dims" || name == "tt.broadcast" ||
         name == "tt.reshape" || name == "tt.trans" || name == "tt.join" ||
         name == "tt.split" || name == "tt.addptr" || name == "tt.load" ||
         name == "tt.store";
}
bool attrsSupported(Operation *op) {
  const auto *descriptor = lookupBatchOp(op->getName().getStringRef());
  return descriptor && succeeded(verifyBatchAttributes(op, *descriptor));
}

// axis=None reductions flatten even rank-one inputs with allow_reorder.
// Choosing identity is legal; carrying that permission into the lifted type
// would instead permit permutations across independent program lanes.
void normalizeIdentityReductionReshapes(triton::FuncOp function) {
  SmallVector<triton::ReshapeOp> identities;
  function.walk([&](triton::ReshapeOp reshape) {
    auto type = dyn_cast<RankedTensorType>(reshape.getType());
    if (!type || type.getRank() != 1 || type.getEncoding() ||
        !type.hasStaticShape() || type != reshape.getSrc().getType() ||
        !reshape.getAllowReorder() || reshape->hasAttr("efficient_layout") ||
        !attrsSupported(reshape) || !reshape->hasOneUse())
      return;
    auto reduce = dyn_cast<triton::ReduceOp>(*reshape->getUsers().begin());
    if (reduce && reduce.getAxis() == 0)
      identities.push_back(reshape);
  });
  for (auto reshape : identities) {
    reshape.getResult().replaceAllUsesWith(reshape.getSrc());
    reshape.erase();
  }
}

// A second sandbox may only implement the specific fallback that triggered it.
struct CVRetry {
  BatchStrategy only;
  StringRef reason;
};

// All handles here refer to one private sandbox. Record the target of each
// original access before erasing anything. Static lanes append one complete
// set per program, using the clone's independent IRMapping.
struct BatchRewriter {
  ModuleOp module;
  triton::FuncOp function;
  const BatchRequest &request;
  BatchRewriteWorkspace &workspace;
  BatchRewriteReport &report;
  ArrayRef<Operation *> originals;
  ArrayRef<Operation *> validated;
  unsigned originalArgCount;
  scf::ForOp programLoopOp{};
  SmallVector<MatrixEffect, 0> effects{};
  Value group{};
  std::optional<BatchDiagnostic> refusal{};

  LogicalResult decline(Operation *op, StringRef why) {
    refusal = snapshotBatchDiagnostic(op, "rewrite", why);
    return failure();
  }
  FailureOr<BatchRewriteReport> failureReport() {
    if (!refusal)
      return failure();
    applyBatchDiagnostic(report, *refusal);
    return report;
  }

  LogicalResult emitLanes(const CVBatchPlan *cvBatch);
  LogicalResult clonePrograms();
  LogicalResult rewriteCV(const CVRewritePlan &cv);
  LogicalResult finish(bool checkClosure);

  void recordEffects(const IRMapping &mapped) {
    for (Operation *source : workspace.sourceAccesses())
      effects.push_back({mapped.lookupOrNull(source),
                         mapped.lookupOrNull(source->getBlock())});
  }
};

// Retain rank-two masked lowering. There is no new tensor lane axis and no
// speculative memory access: clone the complete original body, including
// uniform regions and their loop-carried values, independently for each lane
// with p = group * F + lane. The dispatcher proves full groups, and the
// original access guard proves bounds, no overflow and disjoint effects.
LogicalResult BatchRewriter::clonePrograms() {
  int axis = workspace.acceptedPlan->axis();
  int64_t factor = request.factor;
  IRRewriter rewriter(module.getContext());
  rewriter.setInsertionPointToStart(&function.getBody().front());
  auto loc = function.getLoc();
  Operation *pidSource = nullptr;
  function.walk([&](triton::GetProgramIdOp pid) {
    if (!pidSource && static_cast<int>(pid.getAxis()) == axis)
      pidSource = pid;
  });
  if (!pidSource)
    return module.emitError("missing validated CV program axis"), failure();
  Value group = rewriter.clone(*pidSource)->getResult(0);
  Value group64 =
      rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), group);
  Value f = rewriter.create<arith::ConstantIntOp>(loc, factor, 64);
  Value base = rewriter.create<arith::MulIOp>(loc, group64, f);
  for (int64_t lane = 0; lane < factor; ++lane) {
    Value l = rewriter.create<arith::ConstantIntOp>(loc, lane, 64);
    Value p64 = rewriter.create<arith::AddIOp>(loc, base, l);
    Value p = rewriter.create<arith::TruncIOp>(loc, rewriter.getI32Type(), p64);
    IRMapping mapping;
    mapping.map(&function.getBody().front(), &function.getBody().front());
    for (Value arg : function.getArguments())
      mapping.map(arg, arg);
    for (Operation *op : originals) {
      if (isa<triton::ReturnOp>(op))
        continue;
      if (auto pid = dyn_cast<triton::GetProgramIdOp>(op);
          pid && static_cast<int>(pid.getAxis()) == axis) {
        mapping.map(pid.getResult(), p);
        continue;
      }
      if (auto count = dyn_cast<triton::GetNumProgramsOp>(op)) {
        mapping.map(count.getResult(),
                    function.getArgument(originalArgCount +
                                         static_cast<int>(count.getAxis())));
        continue;
      }
      Operation *copy = rewriter.clone(*op, mapping);
      // clone() also clones nested regions. Remap their program/grid queries
      // as well: the physical group ID / shortened launch grid is never an
      // original program coordinate. Other axes retain their original IDs.
      SmallVector<Operation *> queries;
      copy->walk([&](Operation *nested) {
        if (auto pid = dyn_cast<triton::GetProgramIdOp>(nested);
            pid && static_cast<int>(pid.getAxis()) == axis) {
          pid.getResult().replaceAllUsesWith(p);
          queries.push_back(nested);
        } else if (auto count = dyn_cast<triton::GetNumProgramsOp>(nested)) {
          count.getResult().replaceAllUsesWith(function.getArgument(
              originalArgCount + static_cast<int>(count.getAxis())));
          queries.push_back(nested);
        }
      });
      for (Operation *query : queries)
        rewriter.eraseOp(query);
    }
    recordEffects(mapping);
  }
  rewriter.clone(*originals.back()); // single original void return
  return success();
}

// Launch extents of the three device grid dimensions, recorded by the backend
// when the launch site used a static grid tuple. Empty when the grid is only
// known at launch time, which leaves axis selection exactly as it was.
SmallVector<int64_t, 3> staticGridExtents(ModuleOp module) {
  SmallVector<int64_t, 3> extents;
  auto hint = module->getAttrOfType<ArrayAttr>("hacc.block_batching_grid");
  if (!hint || hint.size() != 3)
    return extents;
  for (Attribute entry : hint) {
    auto value = dyn_cast<IntegerAttr>(entry);
    if (!value || value.getInt() < 1)
      return {};
    extents.push_back(value.getInt());
  }
  return extents;
}
} // namespace

// Publishing is separate from rewriting: no unverified intermediate report
// can supply an executable guard. All strategies use this one codec sink.
static LogicalResult
publishBatchAppliedRewrite(ModuleOp module,
                           BatchResult<BatchAppliedRewrite> applied,
                           BatchRewriteReport &report) {
  if (!applied.hasValue())
    return module.emitError(applied.diagnostic().reason), failure();
  auto encoded = encodeBatchGuard(std::move(applied).takeValue());
  if (!encoded.hasValue())
    return module.emitError(encoded.diagnostic().reason), failure();
  report.guardJSON = std::move(encoded).takeValue();
  report.status = "REWRITTEN";
  report.reason = "";
  return success();
}

static LogicalResult rewriteVvSequentialIterations(
    ModuleOp module, triton::FuncOp function, scf::ForOp scheduledLoop,
    std::shared_ptr<const BatchPlan> plan, BatchRewriteWorkspace &workspace,
    unsigned originalArgCount, BatchRewriteReport &report) {
  report.vvLowering = "sequential_iterations_v1";
  report.selectedAxis = plan->axis();
  report.laneWidth = plan->factor();
  report.layoutJSON = serializeBatchLayouts(plan->layouts());
  markVvAggregations(function);
  if (failed(markBatchEffects(workspace.sourceAccesses())))
    return module.emitError("missing source VV effect"), failure();
  workspace.invalidateSource();
  if (failed(groupBatchLoopIterations(scheduledLoop, plan->factor())))
    return failure();
  if (failed(finalizeVvComputation(function, report.computationJSON, true,
                                   plan->factor())))
    return failure();
  Builder builder(module.getContext());
  module->setAttr("hacc.block_mapping_owner",
                  builder.getStringAttr("block_batching"));
  function->setAttr("hacc.block_mapping_owner",
                    builder.getStringAttr("block_batching"));
  // No program-grid transform or hidden extent arguments: program IDs,
  // original loop strides and terminal recurrence slots keep their ABI.
  if (failed(verify(module)))
    return failure();
  auto applied = BatchRewriteFinalizer::sequentialIterations(module, plan,
                                                             originalArgCount);
  return publishBatchAppliedRewrite(module, std::move(applied), report);
}

static LogicalResult
finalizeVvProgramLanes(ModuleOp module, std::shared_ptr<const BatchPlan> plan,
                       BatchRewriteWorkspace &workspace, Value group,
                       unsigned originalArgCount, bool semanticOnly,
                       BatchRewriteReport &report) {
  if (failed(markBatchEffects(workspace.semanticAccesses)))
    return module.emitError("missing generated VV effect"), failure();
  auto layoutResults = initialBatchLayoutResults(plan->layouts());
  if (!semanticOnly && failed(BatchMemoryRewriter::rewriteViews(
                           module, workspace, plan->layouts(), layoutResults,
                           workspace.semanticAccesses, group, originalArgCount,
                           plan->axis(), plan->factor())))
    return failure();
  // Inner layout transactions may replace the entire generated body.
  workspace.invalidateGenerated();
  report.layoutJSON =
      serializeBatchLayoutResults(plan->layouts(), layoutResults);
  auto applied = BatchRewriteFinalizer::programLanes(
      module, plan, originalArgCount, std::move(layoutResults));
  return publishBatchAppliedRewrite(module, std::move(applied), report);
}

// Preserve the existing launch extension schema. Eligibility is already
// known here. These fields do not participate in deciding what is legal.
static LogicalResult describeCVRewrite(CVRewritePlan &cv, bool controlFlow,
                                       BatchRewriteReport &report) {
  auto guard = llvm::json::parse(report.guardJSON);
  if (!guard) {
    llvm::consumeError(guard.takeError());
    return failure();
  }
  auto *object = guard->getAsObject();
  if (!object)
    return failure();
  StringRef semantics = "independent_batch";
  if (cv.spatial) {
    semantics = "spatial_concatenation";
    report.cvMode = "spatial_concat_v1";
    report.cvLowering = cv.spatial->direction == CVAxisRole::M
                            ? "m_concat_matmul"
                            : "n_concat_matmul";
    if (controlFlow)
      report.cvLowering += "_uniform_control";
  } else if (cv.strategy == BatchStrategy::MatrixStaticLanes) {
    semantics = "original_program_clone";
    if (controlFlow) {
      report.cvLowering = "static_uniform_control_lanes_v1";
      (*object)["cv_loop_fusion_rejection"] = cv.fusionRejection;
    } else if (cv.integer) {
      report.cvLowering = "static_integer_lanes_v1";
      (*object)["cv_integer_contract"] =
          llvm::json::Object{{"version", 1},
                             {"input_bits", 8},
                             {"accumulator_bits", 32},
                             {"lane_semantics", "original_program_clone"},
                             {"dot_rank", 2}};
    } else {
      report.cvLowering = "static_masked_lanes_v1";
    }
  } else if (cv.batch) {
    (*object)["cv_mask_contract"] = std::move(cv.batch->maskContract);
    report.cvLowering = controlFlow ? "rank3_uniform_control_batch_v1"
                                    : "rank3_masked_batch_v1";
  }
  if (controlFlow)
    (*object)["cv_control_flow_contract"] = llvm::json::Object{
        {"version", 1},
        {"lane_semantics", semantics.str()},
        {"uniform_bounds", true},
        {"dot_rank", cv.batch ? 3 : 2},
        {"for_count", static_cast<int64_t>(report.operations["scf.for"])},
        {"if_count", static_cast<int64_t>(report.operations["scf.if"])}};
  report.guardJSON = llvm::formatv("{0}", *guard).str();
  return success();
}

static FailureOr<BatchRewriteReport>
rewriteImpl(ModuleOp module, BatchRequest request,
            BatchRewriteWorkspace &workspace,
            std::optional<CVRetry> retry = std::nullopt) {
  if (!request.isValid())
    return failure();
  BatchRewriteReport report;
  unsigned indexBits = getBatchIndexBitWidth(module);
  Operation *diagnosticOp = module.getOperation();
  auto reject = [&](llvm::StringRef reason) -> FailureOr<BatchRewriteReport> {
    setBatchDiagnostic(report, diagnosticOp, reason);
    return report;
  };
  if (request.factor == 1) {
    report.status = "DISABLED";
    report.reason = "DISABLED";
    return report;
  }
  if (request.factor > 64)
    return reject("FACTOR_EXCEEDS_LANE_CAPACITY");
  if (!request.cv)
    report.vvLowering = "vector_lanes_v1";
  if (request.cv && !llvm::isPowerOf2_64(request.factor))
    return reject("CV_FACTOR_REQUIRES_POWER_OF_TWO");
  // Memory-view folding is a VV optimization with a different proof. Do not
  // apply it across matrix operand dimensions in this first CV implementation.
  if (request.cv)
    request.semanticOnly = true;
  if (module->hasAttr("hacc.block_mapping_owner") ||
      module->hasAttr(kProgramGridTransformsAttr) ||
      module->hasAttr("hacc.coalesce_factor"))
    return reject("ALREADY_MAPPED");
  for (Operation &op : *module.getBody())
    if (!isa<triton::FuncOp>(op))
      return reject("UNSUPPORTED_MODULE_OPERATION");
  triton::FuncOp function;
  for (auto f : module.getOps<triton::FuncOp>()) {
    diagnosticOp = f.getOperation();
    if (function || !f.isPublic())
      return reject("EXPECTED_SINGLE_PUBLIC_ENTRY");
    // Early returns lower to cf.cond_br and create multiple body blocks.
    // Distinguish this from multiple public entry points: Liger llama4_rope,
    // cross_entropy and grpo_loss each have one entry but can have this CFG.
    // Reject the form with a diagnostic that identifies the actual cause.
    if (f.getBody().getBlocks().size() != 1)
      return reject("MULTI_BLOCK_ENTRY_BODY");
    function = f;
  }
  if (!function || function.getFunctionType().getNumResults())
    return reject("UNSUPPORTED_ENTRY_SIGNATURE");
  for (Value arg : function.getArguments())
    if (isa<RankedTensorType>(arg.getType()) || arg.getType().isIndex() ||
        arg.getType().isInteger(8) || !supportedType(arg.getType(), indexBits))
      return reject("UNSUPPORTED_ENTRY_SIGNATURE");
  if (function->hasAttr("hacc.block_mapping_owner"))
    return reject("ALREADY_MAPPED");
  if (auto attr = function->getAttr("auto_blockify_size")) {
    auto size = dyn_cast<IntegerAttr>(attr);
    if (!size || size.getInt() != 1)
      return reject("G0_MAPPING_CONFLICT");
  }
  std::string normalizationReason;
  if (failed(normalizeBatchMemory(module, diagnosticOp, normalizationReason)))
    return reject(normalizationReason);
  normalizeIdentityReductionReshapes(function);
  report.computationJSON = describeBatchComputation(function);
  auto &block = function.getBody().front();
  SmallVector<Operation *> originals;
  bool axes[3] = {};
  SmallVector<Operation *> validated;
  bool regionBudgetExceeded = false;
  std::function<void(Block &, unsigned)> collect = [&](Block &body,
                                                       unsigned depth) {
    if (depth > 8 || validated.size() > 8192) {
      regionBudgetExceeded = true;
      return;
    }
    for (Operation &op : body) {
      validated.push_back(&op);
      if (isa<scf::IfOp, scf::ForOp>(op))
        for (Region &region : op.getRegions())
          for (Block &nested : region)
            collect(nested, depth + 1);
    }
  };
  for (Operation &op : block)
    originals.push_back(&op);
  collect(block, 0);
  if (regionBudgetExceeded)
    return reject("REGION_DEPTH_EXCEEDED");
  bool cvControlFlow = request.cv && llvm::any_of(validated, [](Operation *op) {
                         return isa<scf::ForOp, scf::IfOp>(op);
                       });
  for (Operation *operation : validated) {
    Operation &op = *operation;
    diagnosticOp = &op;
    auto name = op.getName().getStringRef();
    ++report.operations[name.str()];
    if (name.starts_with("tt.atomic") || name == "tt.print" ||
        name == "tt.assert")
      return reject("UNSUPPORTED_EFFECT");
    if (name == "tt.call")
      return reject("UNSUPPORTED_CALL");
    const auto *descriptor = lookupBatchOp(name);
    if (!descriptor)
      return reject("UNSUPPORTED_BATCH_OP");
    if (!descriptor->implemented)
      return reject(descriptor->specLevel == 'B' ? "BASIC_OP_NOT_IMPLEMENTED"
                                                 : "UNSUPPORTED_BATCH_OP");
    if (auto dot = dyn_cast<triton::DotOp>(op)) {
      if (!request.cv)
        return reject("CV_OPT_IN_REQUIRED");
      if (auto reason = validateCVDot(dot); !reason.empty())
        return reject(reason);
    }
    if (!attrsSupported(&op))
      return reject(name == "tt.extern_elementwise"
                        ? "UNSUPPORTED_EXTERNAL_FUNCTION"
                        : "UNSUPPORTED_OPERATION_ATTRIBUTE");
    if (!byteOperationSupported(&op, request.cv))
      return reject("UNSUPPORTED_BYTE_OPERATION");
    if (name == "tt.reshape" && op.hasAttr("allow_reorder"))
      return reject("CROSS_LANE_REORDER");
    if (name == "tt.reshape" && op.hasAttr("efficient_layout"))
      return reject("UNSUPPORTED_LAYOUT_HINT");
    for (Type t : op.getOperandTypes())
      if (!supportedType(t, indexBits))
        return reject(t.isIndex() ? "INDEX_LAYOUT_NOT_PROVEN"
                                  : "UNSUPPORTED_TYPE_OR_RANK");
    for (Type t : op.getResultTypes()) {
      if (!supportedType(t, indexBits))
        return reject(t.isIndex() ? "INDEX_LAYOUT_NOT_PROVEN"
                                  : "UNSUPPORTED_TYPE_OR_RANK");
      if (auto tensor = dyn_cast<RankedTensorType>(t))
        if (tensor.getNumElements() >
            static_cast<int64_t>((1 << 20) / request.factor))
          return reject("TENSOR_SHAPE_BUDGET_EXCEEDED");
    }
    if (name == "tt.bitcast")
      if (isa<triton::PointerType>(scalar(op.getOperand(0).getType())) !=
          isa<triton::PointerType>(scalar(op.getResult(0).getType())))
        return reject("UNSUPPORTED_POINTER_BITCAST");
    if (auto pid = dyn_cast<triton::GetProgramIdOp>(op)) {
      int axis = static_cast<int>(pid.getAxis());
      if (axis < 0 || axis > 2)
        return reject("INVALID_PROGRAM_AXIS");
      axes[axis] = true;
    }
    if (auto count = dyn_cast<triton::GetNumProgramsOp>(op)) {
      int axis = static_cast<int>(count.getAxis());
      if (axis < 0 || axis > 2)
        return reject("INVALID_PROGRAM_AXIS");
    }
    if (isa<triton::ReduceOp, triton::ScanOp>(op)) {
      std::string reason;
      Operation *failedOp = nullptr;
      if (failed(verifyBatchReduction(&op, reason, failedOp))) {
        diagnosticOp = failedOp;
        return reject(reason);
      }
      // VV currently preserves each original program's one-dimensional scan
      // domain (including singleton shape variants). Other scan domains need
      // a separate lowering contract; do not force them through a new axis or
      // a wider column layout merely because their memory can be structured.
      if (!request.cv && isa<triton::ScanOp>(op) &&
          !hasBatchIndependentScanDomain(
              cast<RankedTensorType>(op.getOperand(0).getType()),
              op.getAttrOfType<IntegerAttr>("axis").getInt()))
        return reject("VV_SCAN_DOMAIN_NOT_SUPPORTED");
      op.walk([&](Operation *nested) {
        if (nested != &op)
          ++report.operations[nested->getName().getStringRef().str()];
      });
    } else if (op.getNumRegions() && !isa<scf::IfOp, scf::ForOp>(op))
      return reject("BASIC_CONTROL_FLOW_NOT_IMPLEMENTED");
  }
  BatchAnalyzer analyzer(function, indexBits, workspace);
  if (!request.cv) {
    auto aggregation = analyzer.analyzeAggregation();
    if (!aggregation.hasValue()) {
      if (aggregation.status() == decltype(aggregation)::Status::InternalError)
        return module.emitError(aggregation.diagnostic().reason), failure();
      diagnosticOp = analyzer.operation;
      return reject(analyzer.reason);
    }
  }
  if (request.cv && !report.operations.count("tt.dot"))
    return reject("CV_DOT_REQUIRED");
  // The runtime guard proves every original axis. Prefer the first used axis
  // for deterministic row batching; column masks spanning [F,D] need a more
  // general non-rectangular mask lowering and can still be requested
  // explicitly.
  int axis = request.axis;
  if (axis < 0) {
    // A VV axis is useful whenever ceil(G/F) < G, including G < F and
    // partial final groups. CV still requires full groups. Static hints let
    // auto selection skip singleton tiling axes before choosing a row axis.
    SmallVector<int64_t, 3> extents = staticGridExtents(module);
    for (int i = 0; i < 3; ++i)
      if (axes[i] &&
          (extents.empty() || (request.cv ? (extents[i] >= request.factor &&
                                             extents[i] % request.factor == 0)
                                          : extents[i] > 1))) {
        axis = i;
        break;
      }
    // Keep a deterministic choice when no useful static axis is available;
    // the runtime dispatcher reports why this launch uses the baseline.
    if (axis < 0)
      for (int i = 0; i < 3; ++i)
        if (axes[i]) {
          axis = i;
          break;
        }
  }
  if (axis < 0)
    return reject("NO_PROGRAM_AXIS");
  if (!axes[axis])
    return reject("UNUSED_BATCH_AXIS");
  auto &facts = workspace.facts;
  auto &plan = workspace.acceptedPlan;
  auto &access = workspace;
  auto collected = analyzer.collect(cvControlFlow, diagnosticOp);
  if (!collected.hasValue()) {
    const auto &first = collected.diagnostic();
    if (collected.status() == decltype(collected)::Status::InternalError) {
      module.emitError(first.reason);
      return failure();
    }
    applyBatchDiagnostic(report, first);
    return report;
  }
  facts = std::move(collected).takeValue();
  ArrayRef<BatchLoopFact> loopFacts = facts->loops();
  auto &replicatedLoads = workspace.replicatedLoads;
  if (request.axis < 0 && !request.cv && !request.semanticOnly) {
    // Prefer a proven contiguous column region. Do not replace an axis that
    // can form a complete group with a shorter column axis: that would leave
    // lanes unused in every group. Unknown grids, tails on all available axes
    // and explicitly requested axes retain their established behavior.
    SmallVector<int64_t, 3> extents = staticGridExtents(module);
    for (int candidate = 0; candidate < 3; ++candidate)
      if (axes[candidate] && (extents.empty() || extents[candidate] > 1) &&
          (extents.empty() || extents[candidate] >= request.factor ||
           extents[axis] < request.factor) &&
          BatchMemoryRewriter::probeColumnRegion(function, access, candidate,
                                                 request.factor)) {
        axis = candidate;
        break;
      }
  }
  report.guardJSON = llvm::formatv("{0}", batchEffectsJSON(*facts)).str();
  for (auto [id, fact] : llvm::enumerate(access.facts->accesses()))
    if (fact.deviceAddress)
      replicatedLoads.insert(access.sourceAccesses()[id]);
  const auto &control = workspace;
  if (failed(analyzer.analyzeVariation(axis, replicatedLoads))) {
    diagnosticOp = analyzer.operation;
    return reject(analyzer.reason);
  }
  auto acceptPlan = [&](BatchStrategy strategy,
                        std::optional<BatchLogicalAxis> logicalAxis,
                        SmallVector<BatchLayoutPlan, 0> layouts = {}) {
    auto accepted = BatchPlan::createChecked(
        facts, axis, request.factor, strategy, logicalAxis, std::move(layouts),
        std::move(workspace.pendingEffects),
        std::move(workspace.pendingTerminalReads));
    if (!accepted.hasValue()) {
      module.emitError(accepted.diagnostic().reason);
      return false;
    }
    plan = std::move(accepted).takeValue();
    return true;
  };
  const unsigned originalArgCount = function.getNumArguments();
  BatchRewriter rewriter{module, function,  request,   workspace,
                         report, originals, validated, originalArgCount};
  if (request.cv) {
    StringRef staticReason =
        retry && retry->only == BatchStrategy::MatrixStaticLanes ? retry->reason
                                                                 : StringRef{};
    auto analysis = analyzeCVLegality(function, validated, workspace,
                                      {axis, request.factor}, request,
                                      cvControlFlow, staticReason, report);
    if (!analysis.hasValue()) {
      if (analysis.status() == decltype(analysis)::Status::InternalError)
        return module.emitError(analysis.diagnostic().reason), failure();
      applyBatchDiagnostic(report, analysis.diagnostic());
      return report;
    }
    auto cv = std::move(analysis).takeValue();
    if (retry && cv.strategy != retry->only)
      return reject(retry->reason);
    // CV analysis has proved uniform loop bounds. Program-axis retiming
    // and sequential-iteration scheduling below are VV-only.
    if (cv.strategy == BatchStrategy::MatrixStaticLanes &&
        validated.size() > 8192 / request.factor)
      return reject("CV_STATIC_LANE_CODE_SIZE_EXCEEDED");
    if (failed(describeCVRewrite(cv, cvControlFlow, report)))
      return module.emitError("invalid pending CV guard"), failure();
    SmallVector<BatchLayoutPlan, 0> layouts;
    if (cv.strategy == BatchStrategy::MatrixBatch)
      layouts = planBatchLayouts(access, axis, request.factor);
    if (!acceptPlan(cv.strategy, std::nullopt, std::move(layouts)))
      return failure();
    if (failed(rewriter.rewriteCV(cv)))
      return rewriter.failureReport();
    return report;
  }
  // Gate 0: allow at most one program-axis loop, directly at function top
  // level.
  auto form = checkBatchLoopForm(
      function, [&](Value value) { return control.isVarying(value); });
  if (!form.hasValue()) {
    applyBatchDiagnostic(report, form.diagnostic());
    return report;
  }
  scf::ForOp programLoopOp = std::move(form).takeValue();
  // Gate 1: normalize coordinates using the function-level facts for the
  // loop ID accepted by gate 0.
  const BatchLoopFact *programLoop = nullptr;
  if (programLoopOp) {
    // Reuse the analysis traversal; IDs also index the serialized loop facts.
    auto id = access.loopID(programLoopOp.getOperation());
    if (!id)
      return module.emitError("missing validated batch source loop"), failure();
    for (const auto &fact : loopFacts)
      if (fact.id == *id)
        programLoop = &fact;
    if (!programLoop) {
      // A loop accepted by gate 0 has no fact entry only if it has no memory
      // accesses. Batching that loop offers no benefit; conservatively reject
      // it.
      diagnosticOp = programLoopOp;
      return reject("LOOP_WITHOUT_MEMORY_ACCESS");
    }
  }
  auto legality = isSafeToBatchLoop(programLoop, axis);
  if (!legality.hasValue()) {
    diagnosticOp = programLoopOp;
    return reject(legality.diagnostic().reason);
  }

  auto logicalAxis = std::move(legality).takeValue();

  if (failed(planBatchMemoryEffects(block, access, diagnosticOp)))
    return reject("UNPROVEN_MEMORY_NONINTERFERENCE");
  workspace.pendingGuardAxis = axis;
  // The same fact/coordinate/legality pipeline handles a single uniform
  // in-program loop as well as the existing cyclic program-axis loop.
  scf::ForOp scheduledLoop = programLoopOp;
  const BatchLoopFact *scheduledFact = programLoop;
  auto scheduledAxis = logicalAxis;
  if (!scheduledLoop && loopFacts.size() == 1 &&
      report.operations.count("scf.for") &&
      report.operations.at("scf.for") == 1) {
    function.walk([&](scf::ForOp loop) {
      if (loop->getParentOp() == function.getOperation() &&
          !control.isVarying(loop.getLowerBound()) &&
          !control.isVarying(loop.getUpperBound()) &&
          !control.isVarying(loop.getStep()))
        scheduledLoop = loop;
    });
    if (scheduledLoop) {
      scheduledFact = &loopFacts.front();
      auto scheduled = isSafeToBatchLoop(scheduledFact, axis);
      scheduledAxis = scheduled.hasValue() ? std::move(scheduled).takeValue()
                                           : std::nullopt;
    }
  }
  auto loopLowering = selectBatchLoopLowering(
      scheduledFact, scheduledAxis ? &*scheduledAxis : nullptr, request.factor);
  if (!request.semanticOnly &&
      loopLowering == BatchSchedule::SequentialIterations) {
    if (validated.size() > 8192 / request.factor)
      return reject("LOOP_GROUP_CODE_SIZE_EXCEEDED");
    if (!acceptPlan(BatchStrategy::SequentialLoop, scheduledAxis))
      return failure();
    if (failed(rewriteVvSequentialIterations(module, function, scheduledLoop,
                                             plan, workspace, originalArgCount,
                                             report)))
      return failure();
    return report;
  }
  markVvAggregations(function);
  rewriter.programLoopOp = programLoopOp;
  auto proposedLayouts = planBatchLayouts(access, axis, request.factor);
  if (!acceptPlan(BatchStrategy::VectorLanes, scheduledAxis,
                  std::move(proposedLayouts)))
    return failure();
  ArrayRef<BatchLayoutPlan> layouts = plan->layouts();
  report.layoutJSON = serializeBatchLayouts(layouts);
  // Extend the existing pointwise memory-view requirement to a proved
  // uniform loop. Mere presence of scf.for is not a refusal: the loop facts
  // must show no recurrence, and every independent row access must remain
  // unbridged inside that same loop. Reductions and other layouts retain
  // their established paths.
  if (scheduledFact && !scheduledFact->carriesValues && plan->logicalAxis() &&
      plan->logicalAxis()->distribution == BatchLogicalAxis::Blocked &&
      batchLoopBoundsAreLaneUniform(*scheduledFact, axis) &&
      !report.operations.count("scf.if") &&
      !report.operations.count("tt.reduce") &&
      !report.operations.count("tt.scan") &&
      !report.operations.count("tt.dot") && !layouts.empty() &&
      llvm::all_of(layouts, [&](const BatchLayoutPlan &layout) {
        const auto &fact = access.facts->accesses()[layout.accessID];
        return layout.action == BatchLayoutPlan::Keep &&
               layout.reason == "ALREADY_STRUCTURED" &&
               layout.maskClass == "independent_axes" && !fact.deviceAddress &&
               !fact.isVolatile && !fact.shape.empty() &&
               llvm::count_if(fact.shape,
                              [](int64_t size) { return size != 1; }) <= 1 &&
               fact.loopIDs.size() == 1 &&
               fact.loopIDs.front() == scheduledFact->id;
      })) {
    diagnosticOp = scheduledLoop;
    return reject("LOOP_POINTWISE_MEMORY_VIEW_REQUIRED");
  }
  // Every access inside a program-axis loop requires a proved layout.
  //
  // Without such a loop, Keep is safe: generic lane widening handles the
  // access by lifting program-derived values into lane tensors. Retiling a
  // program-axis loop makes its induction variable a shared scalar, so the
  // layout bridge must reconstruct each lane's program-dependent address.
  // Keeping an unmodified access could make all lanes read the same location.
  // Check linearMemoryView, not only action: a PROVEN_* access with this bit
  // unset is still skipped by BatchMemoryView.
  //
  // Complete this check before mutating IR. After rewriting starts, original
  // operations are erased and fact operation handles are cleared; rejecting
  // then would lose diagnostic locations and leave a partial rewrite.
  if (programLoopOp && plan->logicalAxis())
    for (const auto &plan : layouts)
      if (!access.facts->accesses()[plan.accessID].loopIDs.empty() &&
          !plan.linearMemoryView) {
        diagnosticOp = access.sourceAccesses()[plan.accessID];
        return reject("LOOP_ACCESS_NOT_PROVEN");
      }
  report.selectedAxis = axis;
  report.laneWidth = request.factor;
  if (failed(addProgramGridHiddenExtentArguments(function, 3)))
    return reject("HIDDEN_ARGUMENT_CONFLICT");
  if (failed(rewriter.emitLanes(nullptr)))
    return rewriter.failureReport();
  if (failed(rewriter.finish(/*checkClosure=*/true)) ||
      failed(finalizeVvProgramLanes(module, plan, workspace, rewriter.group,
                                    originalArgCount, request.semanticOnly,
                                    report)))
    return failure();
  return report;
}

LogicalResult BatchRewriter::rewriteCV(const CVRewritePlan &cv) {
  const auto &plan = workspace.acceptedPlan;
  report.layoutJSON = serializeBatchLayouts(plan->layouts());
  report.selectedAxis = plan->axis();
  report.laneWidth = plan->factor();
  if (failed(addProgramGridHiddenExtentArguments(function, 3)))
    return decline(function, "HIDDEN_ARGUMENT_CONFLICT");
  if (cv.spatial) {
    IRMapping mapped;
    if (failed(rewriteSpatialCV(function, originals, *cv.spatial, mapped)))
      return failure();
    recordEffects(mapped);
  } else if (plan->strategy() == BatchStrategy::MatrixStaticLanes) {
    if (failed(clonePrograms()))
      return failure();
  } else if (failed(emitLanes(cv.batch ? &*cv.batch : nullptr))) {
    return failure();
  }
  if (failed(finish(plan->strategy() == BatchStrategy::MatrixBatch)))
    return failure();

  // The marker is owned by the compiler and must follow the strict attribute
  // check. Source IR cannot use it to opt into a different consumer.
  if (cv.batch)
    module.walk([&](triton::DotOp dot) {
      dot->setAttr("tt.cv_batch_full_mkn", UnitAttr::get(module.getContext()));
    });
  // CV always uses the original semantic memory view.
  auto layouts = initialBatchLayoutResults(plan->layouts());
  if (plan->strategy() == BatchStrategy::MatrixBatch)
    report.layoutJSON = serializeBatchLayoutResults(plan->layouts(), layouts);
  return publishBatchAppliedRewrite(
      module,
      BatchRewriteFinalizer::matrixLanes(module, plan, originalArgCount,
                                         report.guardJSON, effects,
                                         std::move(layouts)),
      report);
}

LogicalResult BatchRewriter::emitLanes(const CVBatchPlan *cvBatch) {
  auto &block = function.getBody().front();
  const auto &plan = workspace.acceptedPlan;
  int axis = plan->axis();
  const auto &control = workspace;
  Operation *diagnosticOp = function;
  IRMapping matrixRegions;
  const auto &accessIDs = workspace.sourceIDsByOp();
  auto &semanticAccesses = workspace.semanticAccesses;
  semanticAccesses.resize(workspace.facts->accesses().size(), nullptr);
  const int64_t lanes = plan->factor();

  IRRewriter rewriter(module.getContext());
  rewriter.setInsertionPointToStart(&block);
  Location loc = function.getLoc();
  auto i32 = rewriter.getI32Type();
  auto i64 = rewriter.getI64Type();
  auto lane32 = RankedTensorType::get({lanes}, i32);
  auto lane64 = RankedTensorType::get({lanes}, i64);
  auto constant = [&](Type t, int64_t n) -> Value {
    TypedAttr attr = rewriter.getIntegerAttr(scalar(t), n);
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      attr = DenseElementsAttr::get(tensor, attr);
    return rewriter.create<arith::ConstantOp>(loc, t, attr);
  };
  Operation *pidSource = nullptr;
  for (auto *op : validated)
    if (auto pid = dyn_cast<triton::GetProgramIdOp>(op);
        pid && static_cast<int>(pid.getAxis()) == axis) {
      pidSource = op;
      break;
    }
  if (!pidSource)
    return module.emitError("missing validated batch program axis"), failure();
  group = rewriter.clone(*pidSource)->getResult(0);
  // First original program ID covered by the folded group. Program-axis
  // loop bounds substitute this shared scalar for pid; the layout bridge
  // reconstructs the lane-specific program terms.
  Value folded =
      rewriter.create<arith::MulIOp>(loc, group, constant(i32, request.factor));
  Value group64 = rewriter.create<arith::ExtSIOp>(loc, i64, group);
  Value lane = rewriter.create<triton::MakeRangeOp>(loc, lane32, 0, lanes);
  Value laneExt = rewriter.create<arith::ExtSIOp>(loc, lane64, lane);
  Value base64 = rewriter.create<arith::MulIOp>(loc, group64,
                                                constant(i64, request.factor));
  Value baseVec = rewriter.create<triton::SplatOp>(loc, lane64, base64);
  Value p64 = rewriter.create<arith::AddIOp>(loc, baseVec, laneExt);
  Value g64 = rewriter.create<arith::ExtSIOp>(
      loc, i64, function.getArgument(originalArgCount + axis));
  Value gVec = rewriter.create<triton::SplatOp>(loc, lane64, g64);
  // Lane storage is exactly F, including non-power-of-two factors. Only the
  // final original-grid group has newly inactive lanes.
  Value live =
      rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, p64, gVec);
  // A nonempty launch guarantees group*F <= G-1 <= INT32_MAX.
  // Keep the lane range affine so normal strided memory lowering can recover
  // contiguous columns. Inactive lanes may wrap in ordinary integer ops (no
  // poison flags are admitted), but every varying memory effect is live-masked.
  Value base32 = rewriter.create<arith::TruncIOp>(loc, i32, base64);
  Value base32Vec = rewriter.create<triton::SplatOp>(loc, lane32, base32);
  Value pid = rewriter.create<arith::AddIOp>(loc, base32Vec, lane);
  for (Value arg : function.getArguments())
    workspace.bindGenerated(arg, arg, false);
  auto liftedType = [&](Type t) -> RankedTensorType {
    SmallVector<int64_t> shape{lanes};
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      llvm::append_range(shape, tensor.getShape());
    return RankedTensorType::get(shape, scalar(t));
  };
  // Reuse only within the current insertion block. A value materialized in
  // one if arm must never be reused in its sibling or after the join.
  llvm::DenseMap<Block *, llvm::DenseMap<std::pair<Value, Type>, Value>>
      liftedValues;
  llvm::DenseMap<Block *, llvm::DenseMap<Type, Value>> liveMasks;
  auto lift = [&](Value old, RankedTensorType target) -> Value {
    auto binding = workspace.generatedBinding(old);
    Value value = binding.value;
    // Callers have checked the operation operands, captures, or derived
    // pointer offsets before issuing an IR create with this value.
    if (!value)
      return {};
    if (value.getType() == target)
      return value;
    auto &cache = liftedValues[rewriter.getInsertionBlock()];
    auto key = std::make_pair(old, Type(target));
    if (auto found = cache.find(key); found != cache.end())
      return found->second;
    auto tensor = dyn_cast<RankedTensorType>(value.getType());
    if (!tensor) {
      Value result = rewriter.create<triton::SplatOp>(loc, target, value);
      cache[key] = result;
      return result;
    }
    while (cast<RankedTensorType>(value.getType()).getRank() <
           target.getRank()) {
      int axis = binding.varying
                     ? cast<RankedTensorType>(value.getType()).getRank()
                     : 0;
      value = rewriter.create<triton::ExpandDimsOp>(loc, value, axis);
    }
    if (value.getType() != target)
      value = rewriter.create<triton::BroadcastOp>(loc, target, value);
    cache[key] = value;
    return value;
  };
  auto liveFor = [&](RankedTensorType target) -> Value {
    auto maskType =
        RankedTensorType::get(target.getShape(), rewriter.getI1Type());
    if (request.cv)
      return rewriter.create<arith::ConstantOp>(
          loc, maskType, DenseElementsAttr::get(maskType, true));
    auto &cache = liveMasks[rewriter.getInsertionBlock()];
    if (auto found = cache.find(maskType); found != cache.end())
      return found->second;
    Value mask = live;
    while (cast<RankedTensorType>(mask.getType()).getRank() < target.getRank())
      mask = rewriter.create<triton::ExpandDimsOp>(
          loc, mask, cast<RankedTensorType>(mask.getType()).getRank());
    if (mask.getType() != maskType)
      mask = rewriter.create<triton::BroadcastOp>(loc, maskType, mask);
    cache[maskType] = mask;
    return mask;
  };
  auto liftAccess = [&](Value sourcePtr, Value sourceMask,
                        RankedTensorType type) {
    Value ptr =
        lift(sourcePtr, RankedTensorType::get(type.getShape(),
                                              scalar(sourcePtr.getType())));
    // CV groups are complete. Only VV needs a separate live-lane mask.
    Value mask = request.cv ? Value{} : liveFor(type);
    if (sourceMask) {
      auto maskType =
          RankedTensorType::get(type.getShape(), rewriter.getI1Type());
      Value original = lift(sourceMask, maskType);
      mask =
          mask ? rewriter.create<arith::AndIOp>(loc, mask, original) : original;
    }
    return std::make_pair(ptr, mask);
  };
  bool invalidBinding = false;
  auto bindingError = [&](llvm::StringRef why) -> LogicalResult {
    invalidBinding = true;
    diagnosticOp->emitError(why);
    return failure();
  };
  auto requiredRemap = [&](Value source) {
    Value generated = workspace.lookupGenerated(source);
    if (!generated)
      invalidBinding = true;
    return generated;
  };
  auto rejectRewrite = [&](llvm::StringRef reason) -> LogicalResult {
    return decline(diagnosticOp, reason);
  };
  std::function<LogicalResult(Block &, Block *)> rewriteBody;
  rewriteBody = [&](Block &source, Block *target) -> LogicalResult {
    if (request.cv)
      matrixRegions.map(&source, target ? target : &source);
    SmallVector<Operation *> sourceOps;
    if (!target)
      llvm::append_range(sourceOps, originals);
    else
      for (Operation &original : source)
        sourceOps.push_back(&original);
    for (Operation *op : sourceOps) {
      if (target)
        rewriter.setInsertionPointToEnd(target);
      else
        rewriter.setInsertionPoint(op);
      diagnosticOp = op;
      loc = op->getLoc();
      if (auto oldPid = dyn_cast<triton::GetProgramIdOp>(op);
          oldPid && static_cast<int>(oldPid.getAxis()) == axis) {
        workspace.bindGenerated(op->getResult(0), pid, true);
        continue;
      }
      if (auto programs = dyn_cast<triton::GetNumProgramsOp>(op)) {
        workspace.bindGenerated(
            op->getResult(0),
            function.getArgument(originalArgCount +
                                 static_cast<unsigned>(programs.getAxis())),
            false);
        continue;
      }
      for (Value operand : op->getOperands())
        if (!workspace.lookupGenerated(operand))
          return bindingError("VALUE_MAPPING_MISSING");
      if (auto yield = dyn_cast<scf::YieldOp>(op)) {
        auto bind = [&](OpOperand &use, Type type) -> Value {
          Value value = workspace.lookupGenerated(use.get());
          if (value.getType() != type && isa<RankedTensorType>(type))
            value = lift(use.get(), cast<RankedTensorType>(type));
          return value;
        };
        if (failed(rewriteBatchYield(rewriter, yield, bind)))
          return rejectRewrite("REGION_YIELD_TYPE_MISMATCH");
        continue;
      }
      if (isa<scf::IfOp, scf::ForOp>(op)) {
        SmallVector<Type> resultTypes;
        for (Value result : op->getResults())
          resultTypes.push_back(control.isVarying(result)
                                    ? Type(liftedType(result.getType()))
                                    : result.getType());
        Operation *replacement = nullptr;
        if (auto branch = dyn_cast<scf::IfOp>(op)) {
          replacement = rewriteBatchIf(
              rewriter, branch, resultTypes,
              workspace.lookupGenerated(branch.getCondition()),
              [&](Block &from, Block &to) { return rewriteBody(from, &to); });
        } else {
          auto loop = cast<scf::ForOp>(op);
          // Do not reuse the ordinary value map for these bounds: pid becomes a
          // lane tensor in the new body, but scf.for requires scalar bounds.
          // Retiling substitutes scalar group*F; the layout bridge reconstructs
          // the differences between lanes.
          Value lower, upper, stride;
          if (loop == programLoopOp) {
            auto retiled = retileBatchLoopBounds(
                rewriter, loop, *plan->logicalAxis(), pidSource->getResult(0),
                folded, requiredRemap);
            if (invalidBinding)
              return bindingError("VALUE_MAPPING_MISSING");
            if (!retiled.hasValue())
              return rejectRewrite(retiled.diagnostic().reason);
            auto bounds = std::move(retiled).takeValue();
            lower = bounds[0];
            upper = bounds[1];
            stride = bounds[2];
          } else {
            lower = workspace.lookupGenerated(loop.getLowerBound());
            upper = workspace.lookupGenerated(loop.getUpperBound());
            stride = workspace.lookupGenerated(loop.getStep());
          }
          SmallVector<Value> init;
          for (auto [value, type] : llvm::zip(loop.getInitArgs(), resultTypes))
            init.push_back(value.getType() == type &&
                                   !workspace.generatedBinding(value).varying
                               ? workspace.lookupGenerated(value)
                           : isa<RankedTensorType>(type)
                               ? lift(value, cast<RankedTensorType>(type))
                               : workspace.lookupGenerated(value));
          auto rewriteLoop = [&](scf::ForOp created) -> LogicalResult {
            if (loop == programLoopOp) {
              // Lane u processes row iv + u*R, where R is the row spacing
              // between original programs.
              //
              // Do not use axis.chunk: it is always 1 for blocked distribution,
              // not the row spacing. Gate 1 proved lower = p*R for both
              // distributions, so obtain R as lower(p=1) - lower(p=0) without
              // adding a fact field.
              OpBuilder::InsertionGuard guard(rewriter);
              // Compute row spacing once, outside the loop.
              rewriter.setInsertionPoint(created);
              auto at = [&](int64_t p) {
                auto bounds = retileBatchLoopBounds(
                    rewriter, loop, *plan->logicalAxis(),
                    pidSource->getResult(0), constant(i32, p), requiredRemap);
                return bounds.hasValue() ? std::move(bounds).takeValue()[0]
                                         : Value{};
              };
              Value atZero = at(0), atOne = at(1);
              if (invalidBinding)
                return bindingError("VALUE_MAPPING_MISSING");
              if (!atZero || !atOne)
                return rejectRewrite("LOOP_RETILING_FAILED");
              Value rows = rewriter.create<arith::SubIOp>(loc, atOne, atZero);
              rewriter.setInsertionPointToStart(created.getBody());
              // The induction variable may be i64 after
              // tl.program_id(0).cast(tl.int64), while tt.make_range produces
              // i32 lane IDs. Match their widths before forming iv + u*R, or
              // the rewritten IR will fail verification.
              Type rowType = created.getInductionVar().getType();
              auto rowInt = dyn_cast<IntegerType>(rowType);
              if (!rowInt || rowInt.getWidth() < 32)
                return rejectRewrite("LOOP_RETILING_FAILED");
              auto rowVec = RankedTensorType::get({lanes}, rowType);
              Value laneIndex =
                  rowInt.getWidth() == 32
                      ? lane
                      : rewriter.create<arith::ExtSIOp>(loc, rowVec, lane)
                            .getResult();
              Value laneRows = rewriter.create<arith::MulIOp>(
                  loc, laneIndex,
                  rewriter.create<triton::SplatOp>(loc, rowVec, rows));
              Value base = rewriter.create<triton::SplatOp>(
                  loc, rowVec, created.getInductionVar());
              workspace.bindGenerated(
                  loop.getInductionVar(),
                  rewriter.create<arith::AddIOp>(loc, base, laneRows), true);
            } else
              workspace.bindGenerated(loop.getInductionVar(),
                                      created.getInductionVar(), false);
            for (auto [from, to, initial, yielded] : llvm::zip(
                     loop.getRegionIterArgs(), created.getRegionIterArgs(),
                     loop.getInitArgs(), loop.getYieldedValues())) {
              Value mapped = to;
              if (cvBatch) {
                auto delta = cvBatch->pointerDeltas.find(from);
                if (delta != cvBatch->pointerDeltas.end()) {
                  Value base = workspace.lookupGenerated(initial);
                  if (base.getType() != to.getType())
                    base = lift(initial, cast<RankedTensorType>(to.getType()));
                  if (Value affine = rebuildCVPointerRecurrence(
                          yielded.getLoc(), base, delta->second, created,
                          rewriter))
                    mapped = affine;
                }
              }
              workspace.bindGenerated(from, mapped, control.isVarying(from));
            }
            return rewriteBody(*loop.getBody(), created.getBody());
          };
          replacement = rewriteBatchFor(rewriter, loop, lower, upper, stride,
                                        init, request.cv, rewriteLoop);
        }
        if (!replacement)
          return failure();
        for (auto [old, result] :
             llvm::zip(op->getResults(), replacement->getResults()))
          workspace.bindGenerated(old, result, control.isVarying(old));
        continue;
      }
      bool var = op->getNumResults()
                     ? control.isVarying(op->getResult(0))
                     : llvm::any_of(op->getOperands(), [&](Value value) {
                         return control.isVarying(value);
                       });
      if (isa<triton::ReduceOp, triton::ScanOp>(op))
        for (Value capture : getBatchCombinerCaptures(op)) {
          if (!workspace.lookupGenerated(capture))
            return bindingError("VALUE_MAPPING_MISSING");
          if (workspace.generatedBinding(capture).varying)
            return rejectRewrite("UNSUPPORTED_REGION_CAPTURE");
        }
      if (var &&
          (llvm::any_of(op->getOperandTypes(),
                        [](Type type) { return scalar(type).isIndex(); }) ||
           llvm::any_of(op->getResultTypes(),
                        [](Type type) { return scalar(type).isIndex(); })))
        return rejectRewrite("VARYING_INDEX_NOT_IMPLEMENTED");
      // Every store must be lane-exclusive. The original-domain host proof also
      // checks axes not batched by this request.
      if (isa<triton::StoreOp>(op) && !var)
        return rejectRewrite("UNIFORM_STORE");
      Operation *replacement = nullptr;
      if (int64_t divisor = cvBatch ? cvBatch->divisors.lookup(op) : 0) {
        // p = g*F + u, 0 <= u < F, H > 0 and F divides H. Therefore
        // floor(p/H) = floor(g*F/H), p%H = (g*F)%H + u. The full-group
        // grid contract bounds p by INT32_MAX, so signed arithmetic cannot
        // wrap. Keep the quotient scalar and the remainder unit-strided;
        // tensor div/rem would hide that stride and force per-lane DMA loops.
        // Original byte-domain/mask proofs remain in original coordinates.
        Value period = constant(i32, divisor);
        if (isa<arith::DivSIOp>(op)) {
          Value quotient = rewriter.create<arith::DivSIOp>(loc, folded, period);
          replacement = rewriter.create<triton::SplatOp>(loc, lane32, quotient);
        } else {
          Value remainder =
              rewriter.create<arith::RemSIOp>(loc, folded, period);
          Value start =
              rewriter.create<triton::SplatOp>(loc, lane32, remainder);
          replacement = rewriter.create<arith::AddIOp>(loc, start, lane);
        }
      } else if (auto intToPtr = dyn_cast<triton::IntToPtrOp>(op)) {
        auto pointer =
            dyn_cast<triton::PointerType>(scalar(intToPtr.getType()));
        unsigned bytes =
            pointer ? pointer.getPointeeType().getIntOrFloatBitWidth() / 8 : 0;
        auto plan = getBatchPointerPlan(intToPtr.getSrc(), bytes);
        if (!plan || scalar(plan->base.getType()) != pointer)
          return rejectRewrite("POINTER_ROUNDTRIP_NOT_LOWERABLE");
        Type resultType =
            var ? Type(liftedType(intToPtr.getType())) : intToPtr.getType();
        auto tensor = dyn_cast<RankedTensorType>(resultType);
        auto integerType =
            tensor ? Type(RankedTensorType::get(tensor.getShape(), i64))
                   : Type(i64);
        auto mapped = [&](Value value, Type type) -> Value {
          if (!workspace.lookupGenerated(value))
            return {};
          return isa<RankedTensorType>(type)
                     ? lift(value, cast<RankedTensorType>(type))
                     : workspace.lookupGenerated(value);
        };
        Value base = mapped(plan->base, resultType);
        if (!base)
          return bindingError("VALUE_MAPPING_MISSING");
        Value offset = constant(integerType, 0);
        for (auto [delta, subtract] : plan->byteOffsets) {
          Value value = mapped(delta, integerType);
          if (!value)
            return bindingError("VALUE_MAPPING_MISSING");
          if (value.getType() != integerType)
            return rejectRewrite("POINTER_ROUNDTRIP_NOT_LOWERABLE");
          // Divisibility is proven on the original expression. The runtime
          // guard proves its signed range and the complete byte-address
          // provenance.
          Value elements = rewriter.create<arith::DivSIOp>(
              loc, value, constant(integerType, bytes));
          if (subtract)
            offset = rewriter.create<arith::SubIOp>(loc, offset, elements);
          else
            offset = rewriter.create<arith::AddIOp>(loc, offset, elements);
        }
        replacement =
            rewriter.create<triton::AddPtrOp>(loc, resultType, base, offset);
      } else if (!var || isa<triton::ReturnOp>(op)) {
        auto captures = op->getNumRegions() ? getBatchCombinerCaptures(op)
                                            : SmallVector<Value>{};
        auto operands = workspace.cloneOperands(op, captures);
        if (!operands)
          return bindingError("VALUE_MAPPING_MISSING");
        replacement = rewriter.clone(*op, *operands);
      } else if (auto splat = dyn_cast<triton::SplatOp>(op)) {
        Value result = lift(splat.getSrc(), liftedType(splat.getType()));
        workspace.bindGenerated(splat.getResult(), result, true);
        continue;
      } else if (lookupBatchOp(op->getName().getStringRef())->model ==
                 BatchModel::Shape) {
        auto operands = workspace.cloneOperands(op);
        if (!operands)
          return bindingError("VALUE_MAPPING_MISSING");
        if (isa<triton::JoinOp>(op))
          for (Value operand : op->getOperands())
            operands->map(operand,
                          lift(operand, liftedType(operand.getType())));
        SmallVector<Type> results;
        for (Type type : op->getResultTypes())
          results.push_back(liftedType(type));
        replacement = rewriteBatchShape(op, results, *operands, rewriter);
      } else if (isa<triton::ReduceOp, triton::ScanOp>(op)) {
        SmallVector<Value> inputs;
        for (Value source : op->getOperands())
          inputs.push_back(lift(source, liftedType(source.getType())));
        SmallVector<Type> results;
        for (Type type : op->getResultTypes())
          results.push_back(liftedType(type));
        auto captures = getBatchCombinerCaptures(op);
        auto operands = workspace.cloneOperands(op, captures);
        if (!operands)
          return bindingError("VALUE_MAPPING_MISSING");
        replacement =
            rewriteBatchReduction(op, inputs, results, *operands, rewriter);
      } else if (isa<triton::DotOp>(op)) {
        // Each operand has its own shape: [F,M,K], [F,K,N], [F,M,N].
        // Broadcast uniform operands (including Acc) only along F. Never
        // concatenate F with K or change precision/accumulation attributes.
        SmallVector<Value> inputs;
        for (Value input : op->getOperands())
          inputs.push_back(lift(input, liftedType(input.getType())));
        OperationState state(loc, op->getName());
        state.addOperands(inputs);
        state.addTypes(liftedType(op->getResult(0).getType()));
        state.addAttributes(op->getAttrs());
        replacement = rewriter.create(state);
      } else if (auto load = dyn_cast<triton::LoadOp>(op)) {
        auto type = liftedType(load.getType());
        if (cvBatch && type.getRank() == 3) {
          auto id = accessIDs.find(op);
          if (id == accessIDs.end())
            return rejectRewrite("CV_BATCH_LOAD_ACCESS_MISSING");
          if (cvBatch->loadsToTranspose.contains(op)) {
            auto transposed =
                rewriteTransposedCVLoad(load, type, lift, rewriter);
            if (!transposed.hasValue())
              return rejectRewrite(transposed.diagnostic().reason);
            auto [accessOp, value] = std::move(transposed).takeValue();
            workspace.bindGenerated(load.getResult(), value, true);
            semanticAccesses[id->second] = accessOp;
            continue;
          }
        }
        auto [ptr, mask] = liftAccess(load.getPtr(), load.getMask(), type);
        Value other =
            load.getOther()
                ? lift(load.getOther(), type)
                : rewriter.create<arith::ConstantOp>(
                      loc, type,
                      DenseElementsAttr::get(
                          type, rewriter.getZeroAttr(type.getElementType())));
        replacement = rewriter.create<triton::LoadOp>(
            loc, ptr, mask, mask ? other : Value{}, load.getBoundaryCheck(),
            load.getPadding(), load.getCache(), load.getEvict(),
            load.getIsVolatile());
        if (auto marker = load->getAttr("was_bool_to_int8"))
          replacement->setAttr("was_bool_to_int8", marker);
      } else if (auto store = dyn_cast<triton::StoreOp>(op)) {
        auto type = liftedType(store.getValue().getType());
        auto [ptr, mask] = liftAccess(store.getPtr(), store.getMask(), type);
        replacement = rewriter.create<triton::StoreOp>(
            loc, ptr, lift(store.getValue(), type), mask,
            store.getBoundaryCheck(), store.getCache(), store.getEvict());
      } else {
        if (op->getNumResults() != 1)
          return rejectRewrite("UNSUPPORTED_RESULT_SCHEMA");
        const auto *descriptor = lookupBatchOp(op->getName().getStringRef());
        if (!descriptor || (descriptor->model != BatchModel::Elementwise &&
                            op->getName().getStringRef() != "tt.addptr" &&
                            op->getName().getStringRef() != "tt.ptr_to_int" &&
                            op->getName().getStringRef() != "tt.int_to_ptr"))
          return rejectRewrite("BASIC_OP_NOT_IMPLEMENTED");
        SmallVector<int64_t> shape =
            llvm::to_vector(liftedType(op->getResult(0).getType()).getShape());
        SmallVector<Value> lifted;
        for (Value operand : op->getOperands())
          lifted.push_back(
              lift(operand,
                   RankedTensorType::get(shape, scalar(operand.getType()))));
        Value mask;
        if (needsBatchActiveMask(op, *descriptor))
          mask = liveFor(liftedType(op->getResult(0).getType()));
        auto safe = prepareBatchElementwiseOperands(op, *descriptor, lifted,
                                                    mask, loc, rewriter);
        if (failed(safe))
          return bindingError("missing active mask for an inactive lane");
        replacement = rewriteBatchElementwise(
            op, *descriptor, *safe, liftedType(op->getResult(0).getType()), loc,
            rewriter);
      }
      if (auto found = accessIDs.find(op); found != accessIDs.end())
        semanticAccesses[found->second] = replacement;
      for (auto [old, result] :
           llvm::zip(op->getResults(), replacement->getResults())) {
        Type expected = var ? Type(liftedType(old.getType())) : old.getType();
        if (result.getType() != expected)
          return bindingError("VALUE_MAPPING_TYPE_MISMATCH");
        workspace.bindGenerated(old, result, var);
      }
    }
    return success();
  };
  if (failed(rewriteBody(block, nullptr))) {
    if (invalidBinding)
      refusal.reset();
    return failure();
  }
  if (request.cv) {
    for (auto [source, target] :
         llvm::zip_equal(workspace.sourceAccesses(), semanticAccesses))
      effects.push_back(
          {target, matrixRegions.lookupOrNull(source->getBlock())});
    semanticAccesses.clear();
    return success();
  }
  // Verify effect correspondence while the original operations still exist.
  // Sharing changes dynamic multiplicity only under its emitted proof; every
  // source effect still owns exactly one generated operation at this stage.
  for (auto [id, fact] : llvm::enumerate(workspace.facts->accesses())) {
    Operation *generated = semanticAccesses[id];
    if (!generated ||
        generated->getName() != workspace.sourceAccesses()[id]->getName())
      return module.emitError("missing or invalid planned memory effect"),
             failure();
    if (auto load = dyn_cast<triton::LoadOp>(generated)) {
      auto source = cast<triton::LoadOp>(workspace.sourceAccesses()[id]);
      if (load.getCache() != source.getCache() ||
          load.getEvict() != source.getEvict() ||
          load.getIsVolatile() != source.getIsVolatile())
        return module.emitError("planned load policy changed"), failure();
    }
  }
  return success();
}

LogicalResult BatchRewriter::finish(bool checkClosure) {
  const auto &plan = workspace.acceptedPlan;
  IRRewriter rewriter(module.getContext());
  if (request.cv) {
    Block &entry = function.getBody().front();
    llvm::DenseSet<Operation *> source(originals.begin(), originals.end());
    auto referencesSource = [&](Operation *user) {
      return !source.contains(entry.findAncestorOpInBlock(*user));
    };
    // A missed remap can also leak a region argument or a nested result.
    // Inspect uses while every source definition is still live.
    for (Operation *root : originals) {
      auto escaped = root->walk([&](Operation *op) {
        if (llvm::any_of(op->getUsers(), referencesSource))
          return WalkResult::interrupt();
        for (Region &region : op->getRegions())
          for (Block &body : region)
            for (Value arg : body.getArguments())
              if (llvm::any_of(arg.getUsers(), referencesSource))
                return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (escaped.wasInterrupted())
        return root->emitError("generated CV code references the original IR"),
               failure();
    }
  }
  // All layout facts are owned expressions. Drop original operation handles
  // before erasing source IR; only the generated semantic side table survives.
  workspace.invalidateSource();
  for (auto *op : llvm::reverse(originals))
    rewriter.eraseOp(op);
  if (!request.cv &&
      failed(finalizeVvComputation(function, report.computationJSON, false,
                                   request.factor)))
    return failure();
  ProgramGridTransformContract contract;
  contract.version = 3;
  contract.transforms.push_back(
      {0, plan->axis(), plan->factor(), false, false});
  if (failed(setProgramGridTransformContract(module, contract)))
    return module.emitError(
               "block batching generated an invalid grid contract"),
           failure();
  module->setAttr("hacc.block_mapping_owner",
                  rewriter.getStringAttr("block_batching"));
  function->setAttr("hacc.block_mapping_owner",
                    rewriter.getStringAttr("block_batching"));
  if (!checkClosure)
    return success();
  if (failed(verify(module)))
    return module.emitError("block batching generated invalid TTIR"), failure();
  auto closure = module.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    const auto *descriptor = lookupBatchOp(name);
    if (!descriptor || !descriptor->implemented ||
        (descriptor->model != BatchModel::Structural && !attrsSupported(op))) {
      op->emitError("GENERATED_OP_CLOSURE_INVALID");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (closure.wasInterrupted())
    return failure();
  return success();
}
namespace {
// Both entry points rewrite a private sandbox; they differ only in whether
// a successful result is committed.
FailureOr<BatchRewriteReport>
rewriteInSandbox(ModuleOp module, BatchRequest request, bool commit) {
  OwningOpRef<ModuleOp> sandbox(module.clone());
  BatchRewriteWorkspace workspace;
  auto result = rewriteImpl(sandbox.get(), request, workspace);
  if (request.cv && succeeded(result) && result->status == "REJECTED") {
    // A rejected pointer recurrence may be an exactly normalizable K loop.
    // A recoverable *emission* refusal can still use the original per-program
    // control flow. Internal errors never enter either retry.
    bool normalizeK = result->reason == "UNKNOWN_POINTER_ROOT";
    bool cloneLanes = workspace.acceptedPlan &&
                      workspace.acceptedPlan->strategy() !=
                          BatchStrategy::MatrixStaticLanes &&
                      (result->operations.count("scf.for") ||
                       result->operations.count("scf.if"));
    if (normalizeK || cloneLanes) {
      OwningOpRef<ModuleOp> fresh(module.clone());
      if (normalizeK && !normalizeCVKLoops(*fresh))
        return result;
      BatchRewriteWorkspace next;
      CVRetry retry{normalizeK ? BatchStrategy::MatrixSpatial
                               : BatchStrategy::MatrixStaticLanes,
                    result->reason};
      auto attempt = rewriteImpl(*fresh, request, next, retry);
      if (failed(attempt))
        return failure();
      // A failed normalization retains the original eligibility diagnostic.
      if (!normalizeK || attempt->status == "REWRITTEN") {
        sandbox = std::move(fresh);
        result = std::move(attempt);
      }
    }
  }
  if (!request.cv && succeeded(result) && result->status != "REWRITTEN" &&
      workspace.pendingGuardAxis) {
    const auto &plan = workspace.acceptedPlan;
    auto diagnostic =
        plan ? encodeBatchPendingGuard(plan->facts(), plan->effects(),
                                       plan->terminalReads(), plan->axis(),
                                       plan->factor())
             : encodeBatchPendingGuard(
                   *workspace.facts, workspace.pendingEffects,
                   workspace.pendingTerminalReads, *workspace.pendingGuardAxis,
                   request.factor);
    if (!diagnostic)
      return failure();
    result->guardJSON = std::move(*diagnostic);
  }
  if (commit && succeeded(result) && result->status == "REWRITTEN") {
    ModuleOp candidate = sandbox.get();
    module->setAttrs(candidate->getAttrs());
    module.getBodyRegion().takeBody(candidate.getBodyRegion());
  }
  return result;
}
} // namespace

FailureOr<BatchRewriteReport> rewriteBlockBatching(ModuleOp module,
                                                   BatchRequest request) {
  return rewriteInSandbox(module, request, /*commit=*/true);
}

FailureOr<BatchRewriteReport> probeBlockBatching(ModuleOp module,
                                                 BatchRequest request) {
  return rewriteInSandbox(module, request, /*commit=*/false);
}
} // namespace mlir::triton::cfg
