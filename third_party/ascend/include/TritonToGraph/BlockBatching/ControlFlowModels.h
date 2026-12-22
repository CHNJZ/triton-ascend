// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_CONTROL_FLOW_MODELS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_CONTROL_FLOW_MODELS_H
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <string>
namespace mlir::triton::cfg {
// A true dot-accumulator/pointer recurrence keeps its original scf.for
// zero-trip semantics. Retain the consumer workaround for invariant or
// unclassified yielded tensors rather than wrapping every CV loop in an if.
bool cvLoopNeedsZeroTripGuard(scf::ForOp loop);

// The caller maps operands and rebuilds each body, including its source yield.
// These helpers own the region structure and return the op defining the final
// results (the outer if for a guarded loop), or nullptr on a body failure.
Operation *rewriteBatchIf(
    IRRewriter &rw, scf::IfOp source, TypeRange types, Value condition,
    llvm::function_ref<LogicalResult(Block &, Block &)> rewriteRegion);
Operation *
rewriteBatchFor(IRRewriter &rw, scf::ForOp source, Value lower, Value upper,
                Value step, ValueRange init, bool guardZeroTrip,
                llvm::function_ref<LogicalResult(scf::ForOp)> rewriteBody);
} // namespace mlir::triton::cfg
#endif
