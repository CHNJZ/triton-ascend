// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_CV_LEGALITY_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_CV_LEGALITY_H

#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace mlir::triton::cfg {
// The caller supplies a group. Analysis must never choose an axis or factor.
struct CVGroupAxis {
  int gridAxis = -1;
  int64_t factor = 1;
};

// These are dependency signatures, not permission to widen a tensor. A
// flattened pid can, for example, feed both sides through different div/rem
// expressions. In that case only independent execution is considered today.
enum class CVAxisRole { Unknown, Invariant, Independent, M, N };

struct CVAxisDependencies {
  CVGroupAxis group;
  llvm::DenseMap<Value, BatchVariation> values;
  BatchVariation get(Value value) const;
  CVAxisRole classify(triton::DotOp dot) const;
};

// One use of a source load. The same access may supply A and B with different
// permutations. axes maps the dot operand dimensions to the load dimensions.
struct CVDotInput {
  unsigned accessID;
  std::array<int32_t, 2> axes;
};

// DirectRecurrence means C is an iter_arg and the same slot yields this
// dot. Proving tile order and K coverage is a separate requirement.
enum class CVAccumulatorKind { Zero, DirectRecurrence, Other };

struct CVDotInfo {
  triton::DotOp dot;
  std::array<std::optional<CVDotInput>, 2> inputs;
  SmallVector<CVAxisRole, 2> roles; // Same order as CVLegality::axes.
  CVAccumulatorKind accumulator;
};

// Source facts live in the sandbox. Keep the per-axis maps separate even if
// the same SSA value is expanded along different dimensions in each map.
struct CVLegality {
  SmallVector<CVAxisDependencies, 2> axes;
  SmallVector<CVDotInfo, 1> dots;
  bool integer = false;

  // Called immediately after BatchAnalyzer::analyzeVariation for this axis.
  void recordAxis(CVGroupAxis group, const BatchRewriteWorkspace &control);
  StringRef validateLoops(ArrayRef<Operation *> operations,
                          Operation *&diagnosticOp) const;
  // Collect every use before applying the current single-axis restrictions.
  void collectDots(ArrayRef<Operation *> operations,
                   const BatchRewriteWorkspace &access);
  StringRef validateDots(bool hasControlFlow, Operation *&diagnosticOp) const;
  bool requiresSpatial() const;
  std::optional<llvm::json::Object>
  maskContract(const BatchRewriteWorkspace &access) const;
};

// Each phase consumes immutable source facts. Keep strategy selection and
// launch metadata construction in BatchRewrite.
StringRef validateCVDot(triton::DotOp dot);
bool isCVZero(Value value);
bool isCVElementwise(Operation *op);

// Store the SSA projection per logical axis. In particular a result that
// grows along both M and N can have different tensor dimensions in each map.
struct CVSpatialAxis : CVGroupAxis {
  static constexpr int NoMergeDim = -1;
  int64_t tile = 0;
  triton::GetProgramIdOp pid;
  arith::AddIOp coordinate;
  llvm::DenseMap<Value, int> expanded;

  // A shared value may need different shapes at different uses (e.g. B
  // and C of the same dot). Record the input dimension to widen for each
  // requested output dimension. NoMergeDim preserves every input.
  struct UniformUse {
    int inputDim = NoMergeDim;
    bool repeatSingleton = false;
  };
  llvm::DenseMap<std::pair<Value, int>, UniformUse> uniformUses;

  // No recorded dimension does not imply uniformity within an original tile.
  int dim(Value value) const;
  // The operand position matters for CSE-shared values, including a single
  // source tensor used as both B and the accumulator of a dot.
  int operandDim(OpOperand &use) const;
  RankedTensorType wider(Type old, int dimension) const;
};

// Borrows source ops in the private sandbox only. Never publish this plan as
// a launch contract or access its SSA handles after erasing the originals.
struct CVSpatialPlan {
  llvm::SmallVector<CVSpatialAxis, 2> axes;
  SmallVector<triton::DotOp, 1> dots;
  Type resultType(Value value) const;
};

// Only a one-axis plan may be lowered. Cross-check spatial dimensions
// against the independently collected operand dependencies.
FailureOr<CVSpatialPlan> analyzeSpatialCV(triton::FuncOp function,
                                          const CVLegality &facts,
                                          std::string &reason);
// Entry point for checking just the spatial coordinate proof.
FailureOr<CVSpatialPlan> analyzeSpatialCV(triton::FuncOp function, int gridAxis,
                                          int64_t factor, std::string &reason);
} // namespace mlir::triton::cfg
#endif
