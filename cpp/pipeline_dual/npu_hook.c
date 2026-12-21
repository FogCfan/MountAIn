// Crochet d'attente du NPU (DUAL_DRAW_UNDER_NPU).
//
// ethosu_semaphore_take() est `weak` dans le pilote Ethos-U du SDK (ethosu_driver.c) : cette définition forte la
// remplace à l'édition de liens, SDK intact. Elle est appelée après le lancement du NPU (ethosu_wait) mais aussi pour
// réserver le pilote : le travail n'est donc exécuté que si l'application l'a armé (g_dual_npu_work), une seule fois.
// Ensuite elle reprend, à l'identique, la boucle d'origine du SDK (même sémaphore, même compteur, même délai ignoré).
#include <stdint.h>

// Même disposition que dans ethosu_driver.c (la structure y est privée)
struct ethosu_semaphore_t {
    uint8_t count;
};

// Travail à faire pendant que le NPU calcule ; posé par l'application juste avant invoke(), remis à NULL ici
void (*volatile g_dual_npu_work)(void) = 0;
// Nombre d'appels à laisser passer avant d'exécuter le travail (1 : la réservation du pilote)
volatile uint32_t g_dual_npu_skip = 0;

#ifdef DUAL_DOUBLE_TAMPON
// Sémaphore de l'inférence pendant que le travail s'exécute ; dual_npu_fini() dit si le NPU a déjà fini (le travail
// déborde du temps de calcul du NPU).
static volatile struct ethosu_semaphore_t *volatile s_inference;
int dual_npu_fini(void) {
    volatile struct ethosu_semaphore_t *s = s_inference;
    return s && s->count != 0;
}
#endif

int ethosu_semaphore_take(void *sem, uint64_t timeout) {
    (void)timeout;
    void (*work)(void) = g_dual_npu_work;
    if (work) {
        // Le premier take après l'armement est la réservation du pilote (ethosu_reserve_driver, avant le lancement du
        // NPU) : on le laisse passer ; le second est l'attente de fin d'inférence (ethosu_wait), NPU déjà lancé.
        if (g_dual_npu_skip) {
            g_dual_npu_skip--;
        } else {
            g_dual_npu_work = 0;
#ifdef DUAL_DOUBLE_TAMPON
            s_inference = (volatile struct ethosu_semaphore_t *)sem;
            work();
            s_inference = 0;
#else
            work();
#endif
        }
    }
    volatile struct ethosu_semaphore_t *s = (volatile struct ethosu_semaphore_t *)sem;
    while (s->count == 0) {
        __asm volatile("wfe" ::: "memory");
    }
    s->count--;
    return 0;
}
