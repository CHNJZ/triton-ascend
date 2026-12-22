// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_CV_MEMORY_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_CV_MEMORY_H

#include "TritonToGraph/BlockBatching/BatchResult.h"
#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <cstdint>
#include <optional>

namespace mlir::triton::cfg {
StringRef validateCVAccesses(const BatchRewriteWorkspace &access,
                             Operation *&diagnosticOp);
StringRef validateCVMasks(triton::FuncOp function,
                          const BatchRewriteWorkspace &access,
                          bool hasControlFlow, unsigned &count,
                          Operation *&diagnosticOp);
bool isCVProgramDivision(Operation *op, int axis);

// Derived from the original IR only for the rank-three lowering. Keep the
// access layout and loop recurrences separate from the shared dot facts.
struct CVBatchPlan {
  llvm::DenseSet<Operation *> loadsToTranspose;
  llvm::DenseMap<Value, int64_t> pointerDeltas;
  llvm::DenseMap<Operation *, int64_t> divisors;

  StringRef analyze(const CVLegality &source, ArrayRef<Operation *> operations,
                    const BatchRewriteWorkspace &access, bool hasControlFlow,
                    Operation *&diagnosticOp);
};

Value rebuildCVPointerRecurrence(Location loc, Value initial, int64_t delta,
                                 scf::ForOp loop, IRRewriter &rewriter);

// The load owns the memory effect. Its users consume the restored value.
struct CVTransposedLoad {
  triton::LoadOp access;
  Value value;
};

BatchResult<CVTransposedLoad>
rewriteTransposedCVLoad(triton::LoadOp load, RankedTensorType type,
                        llvm::function_ref<Value(Value, RankedTensorType)> lift,
                        IRRewriter &rewriter);
} // namespace mlir::triton::cfg
#endif
