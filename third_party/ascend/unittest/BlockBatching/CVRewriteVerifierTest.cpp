// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "TritonToGraph/BlockBatching/CVRewriteVerifier.h"
#include "TritonToGraph/BlockBatching/BatchAnalyzer.h"
#include "TritonToGraph/BlockBatching/CVSpatial.h"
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
  EXPECT_EQ(info.accumulator, CVAccumulatorKind::DirectRecurrence);

  // Reading an iter_arg alone is insufficient if the result is not fed back.
  auto dot = info.dot;
  dot->getBlock()->getTerminator()->setOperand(0, dot.getC());
  facts.collectDots(operations, workspace);
  EXPECT_EQ(facts.dots.front().accumulator, CVAccumulatorKind::Other);
}

class CVRewriteVerifierTest : public ::testing::TestWithParam<const char *> {
protected:
  MLIRContext context;
  OwningOpRef<ModuleOp> source, target;
  SmallVector<Operation *> originals;
  CVSpatialPlan plan;
  triton::FuncOp candidate;
  triton::DotOp dot;
  triton::StoreOp store;
  arith::CmpIOp mask;

  void SetUp() override {
    context.loadDialect<arith::ArithDialect, scf::SCFDialect,
                        triton::TritonDialect>();
    auto file = llvm::MemoryBuffer::getFile(CV_TEST_IR);
    ASSERT_TRUE(file) << file.getError().message();
    std::string section =
        std::string("//--- cv-spatial-") + GetParam() + ".mlir";
    StringRef text =
        (*file)->getBuffer().split(section).second.split("//---").first;
    ASSERT_FALSE(text.empty()) << section;
    source = parseSourceString<ModuleOp>(text.str(), &context);
    ASSERT_TRUE(source);
    ASSERT_FALSE(source->getOps<triton::FuncOp>().empty());
    rewrite();
  }

  void rewrite() {
    originals.clear();
    auto entry = *source->getOps<triton::FuncOp>().begin();
    for (Operation &op : entry.getBody().front())
      originals.push_back(&op);

    // Keep source SSA values alive independently of the destructive rewrite.
    std::string reason, lowering;
    auto analysis = analyzeSpatialCV(entry, 0, 2, reason);
    ASSERT_TRUE(succeeded(analysis)) << reason;
    plan = std::move(*analysis);
    target = source->clone();
    candidate = *target->getOps<triton::FuncOp>().begin();
    auto candidatePlan = analyzeSpatialCV(candidate, 0, 2, reason);
    ASSERT_TRUE(succeeded(candidatePlan)) << reason;
    ASSERT_TRUE(succeeded(
        rewriteSpatialCV(*target, candidate, *candidatePlan, lowering, reason)))
        << reason;
    candidate.walk([&](triton::DotOp op) { dot = op; });
    candidate.walk([&](triton::StoreOp op) { store = op; });
    candidate.walk([&](arith::CmpIOp op) {
      if (isa<RankedTensorType>(op.getType()))
        mask = op;
    });
    ASSERT_TRUE(dot && store && mask);
    ASSERT_TRUE(succeeded(verifySpatialCV(plan, originals, candidate)));
  }

  void expectSemanticFailure() {
    ASSERT_TRUE(succeeded(verify(*target)));
    EXPECT_TRUE(failed(verifySpatialCV(plan, originals, candidate)));
  }
};

TEST_P(CVRewriteVerifierTest, IncludesOutOfBoundsElement) {
  mask.setPredicate(arith::CmpIPredicate::sle);
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, ReusesOriginalTileStride) {
  auto coordinate = mask.getLhs().getDefiningOp<arith::AddIOp>();
  ASSERT_TRUE(coordinate);
  auto start = coordinate.getLhs().getDefiningOp<triton::SplatOp>();
  ASSERT_TRUE(start);
  auto base = start.getSrc().getDefiningOp<arith::MulIOp>();
  ASSERT_TRUE(base);
  auto step = base.getRhs().getDefiningOp<arith::ConstantOp>();
  ASSERT_TRUE(step);
  step->setAttr("value",
                Builder(&context).getI32IntegerAttr(plan.axes.front().tile));
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, AddsOverflowPromiseToCoordinate) {
  auto coordinate = mask.getLhs().getDefiningOp<arith::AddIOp>();
  ASSERT_TRUE(coordinate);
  auto flags = arith::IntegerOverflowFlagsAttr::get(
      &context, arith::IntegerOverflowFlags::nsw);
  coordinate->setAttr("overflowFlags", flags);
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, ChangesMaskedLoadPadding) {
  // Add a masked load to the widened operand. Only change its fallback
  // value in the candidate, keeping the address, mask and dot intact.
  unsigned input = plan.axes.front().dim(plan.dots.front().getResult());
  auto load =
      plan.dots.front()->getOperand(input).getDefiningOp<triton::LoadOp>();
  auto output = dyn_cast<triton::StoreOp>(originals.back()->getPrevNode());
  ASSERT_TRUE(load && output && output.getMask());
  OpBuilder builder(load);
  Value zero = builder.create<arith::ConstantOp>(
      load.getLoc(), builder.getZeroAttr(load.getType()));
  load.getMaskMutable().assign(output.getMask());
  load.getOtherMutable().assign(zero);
  ASSERT_TRUE(succeeded(verify(*source)));
  ASSERT_NO_FATAL_FAILURE(rewrite());
  auto copy = dot->getOperand(input).getDefiningOp<triton::LoadOp>();
  ASSERT_TRUE(copy && copy.getOther());
  builder.setInsertionPoint(copy);
  auto type = cast<RankedTensorType>(copy.getType());
  Value one = builder.create<arith::ConstantOp>(
      copy.getLoc(), DenseElementsAttr::get(type, builder.getF32FloatAttr(1)));
  copy.getOtherMutable().assign(one);
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, UsesWrongOriginalGridExtent) {
  // Make the bound consume the original X extent. All three hidden grid
  // arguments have identical types, so mixing them up is structurally valid.
  arith::CmpIOp bound;
  source->walk([&](arith::CmpIOp op) {
    if (isa<RankedTensorType>(op.getType()))
      bound = op;
  });
  ASSERT_TRUE(bound);
  auto limit = bound.getRhs().getDefiningOp<triton::SplatOp>();
  ASSERT_TRUE(limit);
  OpBuilder builder(limit);
  Value size = builder.create<triton::GetNumProgramsOp>(
      limit.getLoc(), triton::ProgramIDDim::X);
  limit->setOperand(0, size);
  ASSERT_NO_FATAL_FAILURE(rewrite());
  auto copy = mask.getRhs().getDefiningOp<triton::SplatOp>();
  ASSERT_TRUE(copy);
  unsigned gridX = candidate.getNumArguments() - 3;
  ASSERT_EQ(copy.getSrc(), candidate.getArgument(gridX));
  copy->setOperand(0, candidate.getArgument(gridX + 1));
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, SubstitutesDotInputWithAccumulator) {
  // The widened input and accumulator have identical types in these kernels.
  unsigned input = plan.axes.front().dim(plan.dots.front().getResult());
  dot->setOperand(input, dot.getC());
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, ChangesDotPrecision) {
  dot.setInputPrecision(triton::InputPrecision::TF32);
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, DropsDotResult) {
  if (auto loop = dot->getParentOfType<scf::ForOp>())
    loop.getBody()->getTerminator()->setOperand(0, dot.getC());
  else
    store->setOperand(1, dot.getC());
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, WritesToInputBuffer) {
  auto pointer = store.getPtr().getDefiningOp<triton::AddPtrOp>();
  ASSERT_TRUE(pointer);
  auto root = pointer.getPtr().getDefiningOp<triton::SplatOp>();
  ASSERT_TRUE(root);
  root->setOperand(0, candidate.getArgument(0));
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, AddsUnmatchedStore) {
  OpBuilder builder(store);
  builder.clone(*store.getOperation());
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, HidesAnExtraLoadAmongOriginals) {
  auto entry = *source->getOps<triton::FuncOp>().begin();
  OpBuilder builder(originals.back());
  builder.create<triton::LoadOp>(entry.getLoc(), entry.getArgument(0),
                                 triton::CacheModifier::NONE,
                                 triton::EvictionPolicy::NORMAL, false);
  ASSERT_TRUE(succeeded(verify(*source)));
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, PlanAndGridDisagreeWithSourcePid) {
  auto contract = parseProgramGridTransformContract(
      (*target)->getAttr(kProgramGridTransformsAttr));
  ASSERT_TRUE(succeeded(contract));
  ASSERT_EQ(contract->transforms.size(), 1u);
  plan.axes.front().gridAxis = 1;
  contract->transforms.front().axis = 1;
  ASSERT_TRUE(succeeded(setProgramGridTransformContract(*target, *contract)));
  expectSemanticFailure();
}

TEST_P(CVRewriteVerifierTest, ChangesGridFactor) {
  auto contract = parseProgramGridTransformContract(
      (*target)->getAttr(kProgramGridTransformsAttr));
  ASSERT_TRUE(succeeded(contract));
  ASSERT_EQ(contract->transforms.size(), 1u);
  contract->transforms.front().factor = 4;
  ASSERT_TRUE(succeeded(setProgramGridTransformContract(*target, *contract)));
  expectSemanticFailure();
}

INSTANTIATE_TEST_SUITE_P(Spatial, CVRewriteVerifierTest,
                         ::testing::Values("m", "n", "loop"));
} // namespace
} // namespace mlir::triton::cfg
