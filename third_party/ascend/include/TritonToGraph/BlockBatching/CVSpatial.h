// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_CV_SPATIAL_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_CV_SPATIAL_H
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg {
struct CVSpatialPlan;
// Emit the widened program without erasing the originals. The caller records
// the effect bindings from mapped before retiring the source IR.
LogicalResult rewriteSpatialCV(triton::FuncOp function,
                               ArrayRef<Operation *> originals,
                               const CVSpatialPlan &plan, IRMapping &mapped);
} // namespace mlir::triton::cfg
#endif
