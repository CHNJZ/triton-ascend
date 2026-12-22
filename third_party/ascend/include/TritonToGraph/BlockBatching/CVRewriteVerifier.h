// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_CV_REWRITE_VERIFIER_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_CV_REWRITE_VERIFIER_H

#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::triton::cfg {
struct CVBatchPlan;

// Recognize exactly "lb < ub ? for(..., init) : init", including both yields.
scf::ForOp matchCVGuardedLoop(scf::IfOp gate);

// Generated operations must not retain results that are about to be erased.
bool cvSourceIsIsolated(ArrayRef<Operation *> originals);
// Spatial and static-lane builders emit the candidate before the source.
// The batch-MMA builder interleaves the two graphs instead.
bool cvSourceIsSuffix(ArrayRef<Operation *> originals);

// Check the generated SSA graph while the source values in plan are live.
// In the sandbox, originals are still a suffix of the candidate entry block.
LogicalResult verifySpatialCV(const CVSpatialPlan &plan,
                              ArrayRef<Operation *> originals,
                              triton::FuncOp candidate);

// Run inside the sandbox, while both the source and generated SSA graphs
// exist. No references to the candidate are retained across the transaction.
LogicalResult verifyCVStaticLanes(triton::FuncOp function,
                                  ArrayRef<Operation *> originals,
                                  unsigned originalArgCount, int axis,
                                  int64_t factor);
LogicalResult verifyCVBatch(triton::FuncOp function,
                            ArrayRef<Operation *> originals,
                            unsigned originalArgCount, Value lanePids,
                            const BatchRewriteWorkspace &workspace,
                            const CVBatchPlan *batch);
} // namespace mlir::triton::cfg
#endif
