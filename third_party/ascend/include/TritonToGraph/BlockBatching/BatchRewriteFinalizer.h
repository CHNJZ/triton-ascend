// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_REWRITE_FINALIZER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_REWRITE_FINALIZER_H
#include "TritonToGraph/BlockBatching/BatchRewriteResult.h"
#include "TritonToGraph/BlockBatching/BatchRewriteWorkspace.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
namespace mlir::triton::cfg {
LogicalResult markBatchEffects(ArrayRef<Operation *> effects);
void copyBatchEffectIdentity(Operation *source, Operation *target);
// CV preserves source access order within each copy of the program. The
// expected block comes from the source region mapping, independently of the
// insertion point of the emitted load/store. Never serialize these handles.
struct MatrixEffect {
  Operation *operation;
  Block *block;
};
class BatchRewriteFinalizer {
public:
  static BatchResult<BatchAppliedRewrite>
  programLanes(ModuleOp module, std::shared_ptr<const BatchPlan> plan,
               unsigned originalArgCount,
               SmallVector<BatchLayoutResult, 0> layouts);
  static BatchResult<BatchAppliedRewrite>
  sequentialIterations(ModuleOp module, std::shared_ptr<const BatchPlan> plan,
                       unsigned originalArgCount);
  static BatchResult<BatchAppliedRewrite>
  matrixLanes(ModuleOp module, std::shared_ptr<const BatchPlan> plan,
              unsigned originalArgCount, StringRef matrixGuard,
              ArrayRef<MatrixEffect> matrixEffects,
              SmallVector<BatchLayoutResult, 0> layouts = {});

private:
  static BatchResult<BatchAppliedRewrite> createChecked(
      ModuleOp module, std::shared_ptr<const BatchPlan> plan,
      unsigned originalArgCount, SmallVector<BatchLayoutResult, 0> layouts,
      BatchVerification verification, BatchSchedule schedule,
      StringRef matrixGuard, ArrayRef<MatrixEffect> matrixEffects = {});
};
} // namespace mlir::triton::cfg
#endif
