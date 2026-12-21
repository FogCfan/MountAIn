#include "tflm_model.hpp"

#include <cstdio>
#include <new>

#include "tensorflow/lite/schema/schema_generated.h"

// Le DebugLog() de TFLM pour Cortex-M n'écrit que par une fonction enregistrée
// (tensorflow/lite/micro/cortex_m_generic/debug_log.cc) : on la branche sur printf, donc sur la console.
extern "C" void RegisterDebugLogCallback(void (*cb)(const char* s));

namespace {
void debug_log_to_console(const char* s) { printf("%s", s); }
}  // namespace

bool TflmModel::init(const uint8_t* model_data, uint8_t* arena, size_t arena_size) {
    RegisterDebugLogCallback(debug_log_to_console);
    interpreter_ = nullptr;
    const tflite::Model* model = tflite::GetModel(model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("version de schéma %lu, attendue %d\n", static_cast<unsigned long>(model->version()),
               TFLITE_SCHEMA_VERSION);
        return false;
    }
    Resolver* resolver = new (resolver_storage_) Resolver();
    if (resolver->AddEthosU() != kTfLiteOk) {
        printf("enregistrement de l'opérateur Ethos-U impossible\n");
        return false;
    }
    tflite::MicroInterpreter* interpreter =
        new (interpreter_storage_) tflite::MicroInterpreter(model, *resolver, arena, arena_size);
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        printf("AllocateTensors en échec (arène de %u octets)\n", static_cast<unsigned>(arena_size));
        return false;
    }
    interpreter_ = interpreter;
    return true;
}

TfLiteTensor* TflmModel::find_output(int height, int width, int channels, bool* used) {
    for (int i = 0; i < output_count(); ++i) {
        if (used[i]) continue;
        TfLiteTensor* t = output(i);
        if (t->type != kTfLiteInt8 || t->dims->size != 4) continue;
        if (t->dims->data[0] == 1 && t->dims->data[1] == height && t->dims->data[2] == width &&
            t->dims->data[3] == channels) {
            used[i] = true;
            return t;
        }
    }
    return nullptr;
}
