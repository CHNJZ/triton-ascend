// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/BatchRewriteFinalizer.h"
#include "TritonToGraph/BlockBatching/CVLegality.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/MemoryBuffer.h"
#include "gtest/gtest.h"

namespace mlir::triton::cfg {
namespace {
// Check the dependency layer independently of coordinate recognition.
// A/B use opposite axes, while the second dot couples both inputs to X.
TEST(CVLegalityTest, KeepsEachAxisAndDotSeparate) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, triton::TritonDialect>();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      tt.func public @dependencies() {
        %x = tt.get_program_id x : i32
        %y = tt.get_program_id y : i32
        %a0 = arith.sitofp %x : i32 to f32
        %b0 = arith.sitofp %y : i32 to f32
        %a = tt.splat %a0 : f32 -> tensor<4x4xf32>
        %b = tt.splat %b0 : f32 -> tensor<4x4xf32>
        %c = arith.constant dense<0.0> : tensor<4x4xf32>
        %d = tt.dot %a, %b, %c : tensor<4x4xf32> * tensor<4x4xf32> -> tensor<4x4xf32>
        %e = tt.dot %a, %a, %c : tensor<4x4xf32> * tensor<4x4xf32> -> tensor<4x4xf32>
        tt.return
      }
    })mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto function = *module->getOps<triton::FuncOp>().begin();
  SmallVector<triton::DotOp> dots;
  function.walk([&](triton::DotOp dot) { dots.push_back(dot); });
  ASSERT_EQ(dots.size(), 2u);
  BatchRewriteWorkspace workspace;
  BatchAnalyzer analyzer(function, 32, workspace);
  CVLegality facts;
  CVAxisDependencies missing;
  EXPECT_EQ(missing.classify(dots[0]), CVAxisRole::Unknown);
  for (int axis : {0, 1}) {
    ASSERT_TRUE(succeeded(analyzer.analyzeVariation(axis)));
    facts.recordAxis({axis, 2}, workspace);
  }
  SmallVector<Operation *> operations{dots[0].getOperation(),
                                      dots[1].getOperation()};
  facts.collectDots(operations, workspace);
  ASSERT_EQ(facts.dots.size(), 2u);
  EXPECT_EQ(facts.dots[0].roles[0], CVAxisRole::M);
  EXPECT_EQ(facts.dots[0].roles[1], CVAxisRole::N);
  EXPECT_EQ(facts.dots[1].roles[0], CVAxisRole::Independent);
  EXPECT_EQ(facts.dots[1].roles[1], CVAxisRole::Invariant);
  workspace.beginVariationScope();
  EXPECT_EQ(facts.axes[0].get(dots[0].getResult()), BatchVariation::Varying);
  EXPECT_EQ(facts.axes[1].get(dots[0].getResult()), BatchVariation::Varying);
  CVSpatialPlan plan;
  plan.axes.resize(2);
  auto &m = plan.axes[0], &n = plan.axes[1];
  m.factor = 2;
  n.factor = 4;
  auto result = dots[0].getResult();
  m.expanded[result] = 0;
  n.expanded[result] = 1;
  EXPECT_EQ(plan.resultType(result),
            RankedTensorType::get({8, 16}, Float32Type::get(&context)));
  auto uses = dots[0]->getOpOperands();
  EXPECT_EQ(m.operandDim(uses[0]), 0);
  EXPECT_EQ(m.operandDim(uses[1]), CVSpatialAxis::NoMergeDim);
  EXPECT_EQ(n.operandDim(uses[0]), CVSpatialAxis::NoMergeDim);
  EXPECT_EQ(n.operandDim(uses[1]), 1);
  EXPECT_EQ(m.operandDim(uses[2]), 0);
  EXPECT_EQ(n.operandDim(uses[2]), 1);
  // The current grid contract must never accept both axes at once.
  Operation *diagnostic = nullptr;
  EXPECT_EQ(facts.validateDots(false, diagnostic),
            "MULTI_AXIS_PROVENANCE_UNPROVEN");
}

TEST(CVLegalityTest, TracksSharedTransposedInputAndAccumulatorBackedge) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, scf::SCFDialect,
                      triton::TritonDialect>();
  auto file = llvm::MemoryBuffer::getFile(CV_TEST_IR);
  ASSERT_TRUE(file);
  auto text = (*file)
                  ->getBuffer()
                  .split("//--- cv-batch-loop.mlir")
                  .second.split("//---")
                  .first;
  auto module = parseSourceString<ModuleOp>(text.str(), &context);
  ASSERT_TRUE(module);
  auto entry = *module->getOps<triton::FuncOp>().begin();
  BatchRewriteWorkspace workspace;
  SmallVector<Operation *> operations;
  entry.walk([&](Operation *op) {
    operations.push_back(op);
    if (isa<triton::LoadOp>(op))
      workspace.recordAccess(op);
  });
  CVLegality facts;
  facts.collectDots(operations, workspace);
  ASSERT_EQ(facts.dots.size(), 1u);
  const auto &info = facts.dots.front();
  ASSERT_TRUE(info.inputs[0] && info.inputs[1]);
  EXPECT_EQ(info.inputs[0]->accessID, info.inputs[1]->accessID);
  EXPECT_EQ(info.inputs[0]->axes, (std::array<int32_t, 2>{0, 1}));
  EXPECT_EQ(info.inputs[1]->axes, (std::array<int32_t, 2>{1, 0}));
  EXPECT_EQ(info.accumulatorSlot, 0u);
  EXPECT_FALSE(info.zeroAccumulator);

  // Reading an iter_arg alone is insufficient if the result is not fed back.
  auto dot = info.dot;
  dot->getBlock()->getTerminator()->setOperand(0, dot.getC());
  facts.collectDots(operations, workspace);
  EXPECT_FALSE(facts.dots.front().accumulatorSlot);
}

// Make well-typed edits to a real rewrite. MLIR verification alone accepts
// these, but the finalizer must refuse to publish the modified program.
class CVEffectTest : public ::testing::TestWithParam<const char *> {
protected:
  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  std::shared_ptr<const BatchPlan> plan;
  SmallVector<MatrixEffect> bindings;
  unsigned argCount = 0;
  std::string guard;

  auto finalize() {
    return BatchRewriteFinalizer::matrixLanes(*module, plan, argCount, guard,
                                              bindings);
  }

  void SetUp() override {
    context.loadDialect<arith::ArithDialect, scf::SCFDialect,
                        triton::TritonDialect>();
    auto file = llvm::MemoryBuffer::getFile(CV_TEST_IR);
    ASSERT_TRUE(file);
    auto text =
        (*file)->getBuffer().split(GetParam()).second.split("//---").first;
    module = parseSourceString<ModuleOp>(text.str(), &context);
    ASSERT_TRUE(module);
    auto function = *module->getOps<triton::FuncOp>().begin();
    argCount = function.getNumArguments();
    BatchRewriteWorkspace workspace;
    BatchAnalyzer analyzer(function, 32, workspace);
    auto source = analyzer.collect(true, function);
    ASSERT_TRUE(source.hasValue());
    auto facts = std::move(source).takeValue();
    SmallVector<BatchEffectObligation, 0> obligations;
    for (unsigned id = 0; id < facts->accesses().size(); ++id)
      obligations.push_back(
          {id, BatchEffectRule::SupportedEffect, BatchEffectProof::ByteDomain});
    auto strategy = StringRef(GetParam()).contains("batch-loop")
                        ? BatchStrategy::MatrixStaticLanes
                        : BatchStrategy::MatrixSpatial;
    auto accepted = BatchPlan::createChecked(facts, 0, 2, strategy, {}, {},
                                             std::move(obligations), {});
    ASSERT_TRUE(accepted.hasValue());
    plan = std::move(accepted).takeValue();
    auto result = rewriteBlockBatching(*module, {2, 0, true, true, true});
    ASSERT_TRUE(succeeded(result));
    ASSERT_EQ(result->status, "REWRITTEN");
    guard = result->guardJSON;
    module->walk([&](Operation *op) {
      if (isa<triton::LoadOp, triton::StoreOp>(op))
        bindings.push_back({op, op->getBlock()});
    });
    auto applied = finalize();
    ASSERT_TRUE(applied.hasValue());
    auto mapping = std::move(applied).takeValue();
    ASSERT_EQ(mapping.effects().size(), facts->accesses().size());
    for (auto &effect : mapping.effects())
      EXPECT_EQ(effect.generatedIDs.size(),
                strategy == BatchStrategy::MatrixStaticLanes ? 2u : 1u);
  }

  void expectError() {
    ASSERT_TRUE(succeeded(verify(*module)));
    auto result = finalize();
    EXPECT_EQ(result.status(), decltype(result)::Status::InternalError);
  }
};

TEST_P(CVEffectTest, ExtraStore) {
  auto store = cast<triton::StoreOp>(bindings.back().operation);
  OpBuilder builder(store);
  builder.clone(*store);
  expectError();
}

TEST_P(CVEffectTest, MissingStore) {
  cast<triton::StoreOp>(bindings.back().operation).erase();
  expectError();
}

TEST_P(CVEffectTest, LostBinding) {
  bindings.pop_back();
  expectError();
}

TEST_P(CVEffectTest, ExchangedEffects) {
  std::swap(bindings[0], bindings[1]);
  expectError();
}

TEST_P(CVEffectTest, WrongRegion) {
  auto *load = bindings.front().operation;
  ASSERT_TRUE(isa<triton::LoadOp>(load));
  auto *parent = load->getParentOp();
  ASSERT_TRUE((isa<scf::IfOp, scf::ForOp>(parent)));
  // Hoist the loop-invariant mask and padding together with the read.
  while (load->getPrevNode())
    load->getBlock()->front().moveBefore(parent);
  load->moveBefore(parent);
  expectError();
}

TEST_P(CVEffectTest, WrongGrid) {
  ProgramGridTransformContract contract;
  contract.version = 3;
  contract.transforms.push_back({0, 0, 4, false, false});
  ASSERT_TRUE(succeeded(setProgramGridTransformContract(*module, contract)));
  expectError();
}

INSTANTIATE_TEST_SUITE_P(SpatialAndStatic, CVEffectTest,
                         ::testing::Values("//--- cv-spatial-loop.mlir",
                                           "//--- cv-batch-loop.mlir"));
} // namespace
} // namespace mlir::triton::cfg
