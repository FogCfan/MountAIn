// Primitives propres au cœur : barrière, nettoyage et invalidation du cache de données par plage.
// Sur le M55 : CMSIS (SCB_*DCache_by_Addr, plage alignée sur 32 octets) ; sur l'hôte : rien (le test hôte vérifie la
// logique des compteurs, pas le cache).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__arm__) && !defined(DUAL_HOST)
#include "RTE_Components.h"
#include CMSIS_device_header
namespace dual::port {
inline void barrier() { __DSB(); }
inline void clean(const void* p, size_t n) {
    SCB_CleanDCache_by_Addr(const_cast<void*>(p), static_cast<int32_t>(n));
}
inline void invalidate(const void* p, size_t n) {
    SCB_InvalidateDCache_by_Addr(const_cast<void*>(p), static_cast<int32_t>(n));
}
}  // namespace dual::port
#else
namespace dual::port {
inline void barrier() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline void clean(const void*, size_t) {}
inline void invalidate(const void*, size_t) {}
}  // namespace dual::port
#endif
