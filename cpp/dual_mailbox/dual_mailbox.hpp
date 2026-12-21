// Boîte aux lettres HP -> HE -> HP en mémoire partagée (REQ-026), sans verrou ni atomique matériel.
// Version à double tampon : le HE classe l'image N pendant que le HP détecte l'image N+1.
//
// Deux emplacements (Slot), chacun avec sa demande (n° d'image, nombre d'imagettes), ses imagettes RGB888 déjà
// recadrées par le HP, et sa réponse (espèces) écrite par le HE. Le HP recadre dans l'emplacement : l'image de la
// caméra n'a donc pas à rester valide, et le HE ne lit jamais que ce que le HP a publié.
// Trois compteurs, chacun écrit par UN SEUL cœur, chacun sur sa ligne de cache de 32 octets :
//   req_seq  (HP)  nombre de demandes publiées      -> l'emplacement n % 2 est au HE pour la demande n
//   done_seq (HE)  nombre de réponses publiées      -> l'emplacement n % 2 est de nouveau lisible par le HP
//   ack_seq  (HP)  nombre de réponses lues          -> l'emplacement n % 2 est libre pour la demande n + 2
// Propriété d'un emplacement : au HP de ack_seq à req_seq (il l'écrit), au HE entre la publication et sa réponse,
// au HP en lecture entre la réponse et l'acquittement. Jamais deux écrivains, jamais un lecteur pendant l'écriture.
// Le HE traite les demandes dans l'ordre ; les réponses reviennent dans le même ordre (pas d'inversion possible).
//
// Règle d'ordre : l'écrivain écrit les données, nettoie le cache, barrière, puis écrit le compteur ; le lecteur lit
// le compteur, invalide le cache de l'emplacement, puis lit les données. Sur le M55 les SRAM sont en write-through,
// read-allocate : l'invalidation avant lecture est indispensable.
// Attentes bornées : `spins` itérations au plus (0 = sans limite) ; faux rendu en cas de dépassement.
#pragma once

#include <cstdint>
#include <initializer_list>

#include "dual_port.hpp"

namespace dual {

constexpr uint32_t kMaxBoxes = 5;      // REQ-012
constexpr uint32_t kSlots = 2;         // profondeur du pipeline
constexpr uint32_t kPatchSide = 128;   // côté maximal d'une imagette (cote du classifieur HE)
constexpr uint32_t kPatchBytes = kPatchSide * kPatchSide * 3;
constexpr uint32_t kLogits = 16;       // codes int8 gardés par imagette (comme ChainResult::logits)

struct Request {                       // 64 octets
    uint32_t frame;                    // numéro d'image
    uint32_t n_boxes;                  // nombre d'imagettes publiées, <= kMaxBoxes
    uint32_t patch_side;               // côté des imagettes carrées, <= kPatchSide
    uint32_t reserved[5];
    uint32_t patch_hash[kMaxBoxes];    // FNV-1a des octets de chaque imagette (contrôle d'intégrité côté HE)
    uint32_t pad[3];
};

struct Response {                      // une entrée par imagette, dans le même ordre
    uint32_t frame;                    // recopie de Request::frame
    uint32_t n_boxes;
    uint32_t status;                   // 0 = ok, 1 = classifieur absent ou en échec, 2 = imagette refusée
    uint32_t crop_us;                  // réservé (le recadrage est fait par le HP)
    uint32_t classify_us;              // somme sur les imagettes
    uint32_t classified;               // imagettes réellement classées
    int32_t class_id[kMaxBoxes];       // -1 : non classée
    float score[kMaxBoxes];
    int8_t logits[kMaxBoxes][kLogits];
    uint8_t pad[16];
};

static_assert(sizeof(Request) % 32 == 0 && sizeof(Response) % 32 == 0, "créneaux alignés sur les lignes de cache");

struct alignas(32) Slot {
    Request request;                              // écrit par le HP
    Response response;                            // écrit par le HE
    uint8_t patches[kMaxBoxes][kPatchBytes];      // écrites par le HP
};
static_assert(sizeof(Slot) % 32 == 0, "emplacements alignés sur les lignes de cache");

struct alignas(32) Counter {
    uint32_t value;
    uint32_t pad[7];
};

struct alignas(32) DualMailboxMem {
    Counter req_seq, done_seq, ack_seq;
    Slot slots[kSlots];
};

class DualMailbox {
public:
    explicit DualMailbox(DualMailboxMem* mem) : m_(mem) {}

    // À appeler par le HP avant de laisser démarrer le HE (le HE ne l'appelle pas).
    void reset() {
        for (Counter* c : {&m_->req_seq, &m_->done_seq, &m_->ack_seq}) store(*c, 0);
        port::barrier();
    }

    // ---- HP ----
    // Demandes en vol (publiées, réponse pas encore lue).
    uint32_t in_flight() const { return m_->req_seq.value - m_->ack_seq.value; }

    // Emplacement où écrire la prochaine demande ; nul si les deux sont pris (HP seul à s'en servir : appeler
    // `poll_response` / `wait_response` puis `ack` libère l'ancien). Jamais en conflit avec le HE.
    Slot* try_acquire() {
        return in_flight() < kSlots ? &m_->slots[m_->req_seq.value % kSlots] : nullptr;
    }
    // Publie la demande préparée dans l'emplacement obtenu : `used_patches` imagettes de `patch_side` à nettoyer.
    void publish(Slot* s, uint32_t used_patches) {
        port::clean(&s->request, sizeof s->request);
        for (uint32_t k = 0; k < used_patches && k < kMaxBoxes; ++k) port::clean(s->patches[k], kPatchBytes);
        port::barrier();
        store(m_->req_seq, m_->req_seq.value + 1);
    }
    // Réponse la plus ancienne si elle est prête (sinon nul). Elle reste lisible jusqu'à `ack()`.
    const Slot* poll_response() {
        const uint32_t seq = m_->ack_seq.value;   // écrit par nous seuls
        if (load(m_->done_seq) == seq) return nullptr;
        Slot* s = &m_->slots[seq % kSlots];
        port::invalidate(&s->response, sizeof s->response);
        return s;
    }
    const Slot* wait_response(uint32_t spins = 0) {
        for (uint32_t n = 0;; ++n) {
            if (const Slot* s = poll_response()) return s;
            if (spins && n >= spins) return nullptr;
        }
    }
    // Rend l'emplacement le plus ancien au HP en écriture.
    void ack() {
        port::barrier();
        store(m_->ack_seq, m_->ack_seq.value + 1);
    }

    // ---- HE ----
    // Attend la demande suivante ; l'emplacement est lu et écrit en place par le HE jusqu'à `complete()`.
    Slot* take(uint32_t spins = 0) {
        const uint32_t seq = m_->done_seq.value;   // écrit par nous seuls
        uint32_t n = 0;
        while (load(m_->req_seq) == seq) {
            if (spins && ++n >= spins) return nullptr;
        }
        Slot* s = &m_->slots[seq % kSlots];
        port::invalidate(&s->request, sizeof s->request);
        port::invalidate(s->patches, sizeof s->patches);
        return s;
    }
    // Demande en attente, sans attendre et sans lire les imagettes (démarrage du HE : abandon des demandes périmées,
    // cf. he_resume.hpp). Relit done_seq en SRAM : le HE en est l'unique écrivain, mais après un reset son cache est
    // vide ou périmé, jamais sûr.
    Slot* take_pending() {
        port::invalidate(&m_->done_seq, sizeof m_->done_seq);
        const uint32_t seq = m_->done_seq.value;
        if (load(m_->req_seq) == seq) return nullptr;
        Slot* s = &m_->slots[seq % kSlots];
        port::invalidate(&s->request, sizeof s->request);
        return s;
    }
    // Publie la réponse écrite dans `s->response`.
    void complete(Slot* s) {
        port::clean(&s->response, sizeof s->response);
        port::barrier();
        store(m_->done_seq, m_->done_seq.value + 1);
    }

private:
    static uint32_t load(const Counter& c) {
        port::invalidate(&c, sizeof c);
        return __atomic_load_n(&c.value, __ATOMIC_ACQUIRE);
    }
    static void store(Counter& c, uint32_t v) {
        __atomic_store_n(&c.value, v, __ATOMIC_RELEASE);
        port::clean(&c, sizeof c);
        port::barrier();
    }
    DualMailboxMem* m_;
};

}  // namespace dual
