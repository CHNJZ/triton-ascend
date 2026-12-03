#pragma once

#include <functional>

namespace mlir {
class Operation;
class Pass;
class PassManager;

namespace triton {
using IRTraceCallback = std::function<void(Pass *, Operation *, bool failed)>;
void addIRTraceInstrumentation(PassManager &pm, IRTraceCallback callback);
} // namespace triton
} // namespace mlir
