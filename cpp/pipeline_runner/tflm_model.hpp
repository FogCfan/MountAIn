// Un modèle compilé par Vela dans TensorFlow Lite Micro : un opérateur Ethos-U, arène fournie par l'appelant.
//
// Même rôle que le ModelRunner du SDK du porteur (runtime/model_runner.hpp), qui ne convient pas à deux modèles :
// il construit son interpréteur dans un stockage statique unique, la seconde instance écraserait la première.
// Ici, chaque instance porte le sien.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

class TflmModel {
public:
    // Lit le flatbuffer, construit l'interpréteur dans `arena` et alloue les tenseurs. Renvoie false, après avoir
    // écrit pourquoi sur la console, en cas d'échec.
    bool init(const uint8_t* model_data, uint8_t* arena, size_t arena_size);

    TfLiteTensor* input() { return interpreter_ ? interpreter_->input(0) : nullptr; }
    int output_count() const { return interpreter_ ? static_cast<int>(interpreter_->outputs_size()) : 0; }
    TfLiteTensor* output(int index) { return interpreter_ ? interpreter_->output(static_cast<size_t>(index)) : nullptr; }
    bool invoke() { return interpreter_ && interpreter_->Invoke() == kTfLiteOk; }
    size_t arena_used_bytes() const { return interpreter_ ? interpreter_->arena_used_bytes() : 0; }

    // Première sortie int8 de forme (1, height, width, channels) qui n'est pas dans `used`, ou nullptr. Les
    // sorties s'apparient par leur forme : l'ordre dans lequel Vela les écrit n'est pas celui de l'export.
    TfLiteTensor* find_output(int height, int width, int channels, bool* used);

private:
    using Resolver = tflite::MicroMutableOpResolver<1>;   // un seul opérateur : tout le graphe est sur le NPU

    alignas(Resolver) uint8_t resolver_storage_[sizeof(Resolver)];
    alignas(tflite::MicroInterpreter) uint8_t interpreter_storage_[sizeof(tflite::MicroInterpreter)];
    tflite::MicroInterpreter* interpreter_ = nullptr;
};
