// Author: @nnn112358
// Chibi-TTS_ncnn の chibi.h・text.cpp・vocoder.cpp をそのまま使うための、ncnn の <net.h> の代わり。
// Net は onnxruntime のセッション、Mat は行列の参照（データは持たない）。
#pragma once
#include <onnxruntime_cxx_api.h>

namespace ncnn {
struct Net { Ort::Session session{nullptr}; };
struct Mat {
    Mat() = default;
    Mat(int w, int h, const float *data) : w(w), h(h), data(data) {}
    const float *row(int y) const { return data + (size_t)y * w; }
    int w = 0, h = 0;
    const float *data = nullptr;
};
}  // namespace ncnn
