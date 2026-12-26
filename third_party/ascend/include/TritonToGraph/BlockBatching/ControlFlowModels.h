// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_CONTROL_FLOW_MODELS_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_CONTROL_FLOW_MODELS_H
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>
#include <string>
namespace mlir::triton::cfg {
// The dot consumes and produces the same position of the enclosing loop.
std::optional<unsigned> cvAccumulatorSlot(triton::DotOp dot);

// Only called on a fresh, rejected CV candidate. Re-run all source analyses
// after changing a non-unit K induction variable to a unit trip counter.
bool normalizeCVKLoops(ModuleOp module);

// Bind slots in source order, checking the actual target region result types.
LogicalResult
rewriteBatchYield(IRRewriter &rw, scf::YieldOp source,
                  llvm::function_ref<Value(OpOperand &, Type)> bind);

// The caller maps operands and rebuilds each body, including its source yield.
// These helpers own the region structure and return the op defining the final
// results (the outer if for a guarded loop), or nullptr on a body failure.
Operation *rewriteBatchIf(
    IRRewriter &rw, scf::IfOp source, TypeRange types, Value condition,
    llvm::function_ref<LogicalResult(Block &, Block &)> rewriteRegion);
Operation *
rewriteBatchFor(IRRewriter &rw, scf::ForOp source, Value lower, Value upper,
                Value step, ValueRange init, bool cv,
                llvm::function_ref<LogicalResult(scf::ForOp)> rewriteBody);
} // namespace mlir::triton::cfg
#endif
