#include "dual_shared.hpp"

extern "C" {
__attribute__((section(".bss.dual_shared"), aligned(32), used)) DualShared g_dual;
}
