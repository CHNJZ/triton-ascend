#include "ir_trace.h"

#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::triton {
namespace {
class IRTraceInstrumentation final : public PassInstrumentation {
public:
  explicit IRTraceInstrumentation(IRTraceCallback callback)
      : callback(std::move(callback)) {}

  void runAfterPass(Pass *pass, Operation *op) override {
    callback(pass, op, /*failed=*/false);
  }

  void runAfterPassFailed(Pass *pass, Operation *op) override {
    callback(pass, op, /*failed=*/true);
  }

private:
  IRTraceCallback callback;
};
} // namespace

void addIRTraceInstrumentation(PassManager &pm, IRTraceCallback callback) {
  pm.addInstrumentation(
      std::make_unique<IRTraceInstrumentation>(std::move(callback)));
}
} // namespace mlir::triton
