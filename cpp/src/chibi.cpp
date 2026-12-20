// Author: @nnn112358
// chibi-tts を onnxruntime の C++ API で動かす。処理は Chibi-TTS_onnx の engine.py と同じ。
// 文字処理・ボコーダ・コマンドは Chibi-TTS_ncnn の text.cpp・vocoder.cpp・main.cpp のコピーを使う。
#include "chibi/chibi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>

namespace chibi {
namespace {

constexpr int MAX_CHARS = 512, MAX_MORAS = 1024, MAX_TOKENS = 512 - 12, MAX_FRAMES = 3000, WIDTH = 192;
constexpr float F0_MIN = 50, F0_MAX = 1100, F0_REFERENCE = 200, PEAK = 0.99f;

Ort::Env &env() {
    static Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "chibi");
    return e;
}

template <class T>
Ort::Value tensor(T *data, size_t count, std::vector<int64_t> shape) {
    static const auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    return Ort::Value::CreateTensor<T>(memory, data, count, shape.data(), shape.size());
}
Ort::Value row(std::vector<int64_t> &v) { return tensor(v.data(), v.size(), {1, (int64_t)v.size()}); }

template <size_t I, size_t O>
std::vector<Ort::Value> run(const ncnn::Net &net, const std::array<const char *, I> &names, const std::array<Ort::Value, I> &in, const std::array<const char *, O> &out) {
    return const_cast<Ort::Session &>(net.session).Run(Ort::RunOptions{nullptr}, names.data(), in.data(), I, out.data(), O);
}

float rise(float x) { return 0.5f - 0.5f * std::cos((float)M_PI * std::min(std::max(x, 0.f), 1.f)); }

}  // namespace

int ChibiTTS::Codes::operator()(const std::u32string &key) const {
    auto it = std::lower_bound(table.begin(), table.end(), key, [](const auto &a, const std::u32string &k) { return a.first < k; });
    return it != table.end() && it->first == key ? it->second : 1;      // 1 は <unk>
}

ChibiTTS::ChibiTTS(const std::string &models, int threads, bool, bool) : threads_(std::max(threads, 1)) {
    std::ifstream f(models + "/config.tsv");
    if (!f) throw std::runtime_error("開けない: " + models + "/config.tsv");
    std::map<std::string, std::vector<std::string>> config;
    for (std::string line; std::getline(f, line);) {
        size_t tab = line.find('\t');
        auto &values = config[line.substr(0, tab)];
        while (tab != line.npos) {
            size_t next = line.find('\t', tab + 1);
            values.push_back(line.substr(tab + 1, next == line.npos ? next : next - tab - 1));
            tab = next;
        }
    }
    for (auto &s : config["tokens"]) tokens_.push_back(decode(s));
    for (auto &s : config["boundaries"]) boundaries_.push_back(decode(s));
    for (auto &s : config["phase_noise"]) phase_noise_.push_back(std::stof(s));
    voices_ = config["voices"];
    for (auto [codes, name] : {std::make_pair(&chars_, "chars"), std::make_pair(&moras_, "moras")}) {
        for (auto &s : config[name]) codes->table.emplace_back(decode(s), (int)codes->table.size());
        std::sort(codes->table.begin(), codes->table.end());
    }
    words.load(models + "/words.tsv");

    Ort::SessionOptions o;
    o.SetIntraOpNumThreads(threads_);
    o.SetInterOpNumThreads(1);
    o.DisableCpuMemArena();      // Python 版と同じ
    // acoustic_ は使わない（decoder に韻律と音響の両方が入っている）
    for (auto [net, name] : {std::make_pair(&reader_, "yomi_reader"), std::make_pair(&accent_, "yomi_accent"), std::make_pair(&encoder_, "tts_encoder"), std::make_pair(&prosody_, "tts_decoder")})
        net->session = Ort::Session(env(), (models + "/" + name + ".onnx").c_str(), o);
}

Layer1 ChibiTTS::read(const std::u32string &sentence, std::u32string *reading) const {
    std::u32string text = words.substitute(normalize(sentence));
    if (text.size() > MAX_CHARS) throw TooLong("文字が多すぎる");
    if (text.empty()) throw NothingToRead("空の文");
    std::vector<int64_t> ids;
    for (char32_t c : text) ids.push_back(chars_(std::u32string(1, c)));
    auto out = run<1, 2>(reader_, {"chars"}, {row(ids)}, {"memory", "kana"});

    std::u32string kana;
    int64_t previous = 0;
    const int64_t *best = out[1].GetTensorData<int64_t>();
    for (size_t i = 0, n = out[1].GetTensorTypeAndShapeInfo().GetElementCount(); i < n; i++) {      // CTC: 空白と繰り返しを除く
        if (best[i] && best[i] != previous) kana += tokens_[best[i]];
        previous = best[i];
    }
    auto moras = split_moras(kana);
    if (moras.empty()) throw NothingToRead("読むかなが無い");
    if (moras.size() > MAX_MORAS) throw TooLong("モーラが多すぎる");

    ids.clear();
    for (auto &m : moras) ids.push_back(moras_(m));
    auto heads = run<2, 3>(accent_, {"moras", "memory"}, {row(ids), std::move(out[0])}, {"fall", "boundary", "long"});
    const int64_t *fall = heads[0].GetTensorData<int64_t>(), *boundary = heads[1].GetTensorData<int64_t>(), *longs = heads[2].GetTensorData<int64_t>();
    std::u32string marked;
    for (size_t i = 0; i < moras.size(); i++) {
        marked += moras[i];
        if (fall[i]) marked += U'\'';
        if (i + 1 < moras.size() && boundary[i]) marked += boundaries_[boundary[i]];
    }
    if (reading) *reading = marked;
    return layer1(text, marked, std::vector<bool>(longs, longs + moras.size()));
}

void ChibiTTS::synthesize(const Layer1 &x, const Options &o, const Sink &sink) const {
    if (!(o.speed >= 0.25f && o.speed <= 4) || !std::isfinite(o.pitch_shift) || !(o.pitch_range >= 0 && o.pitch_range <= 3))
        throw std::invalid_argument("speed は 0.25〜4、pitch_shift は有限、pitch_range は 0〜3");
    auto found = std::find(voices_.begin(), voices_.end(), o.voice);
    if (found == voices_.end()) throw std::invalid_argument("声が無い: " + o.voice);
    std::vector<int64_t> voice{found - voices_.begin()};
    auto symbols = devoice(x);
    const int n = (int)symbols.size();
    if (n > MAX_TOKENS) throw TooLong("音素が多すぎる");

    std::vector<int64_t> tokens(symbols.begin(), symbols.end()), stress(x.pitch.begin(), x.pitch.end());
    auto out = run<3, 2>(encoder_, {"tokens", "stress", "voice"}, {row(tokens), row(stress), tensor(voice.data(), 1, {1})}, {"hidden", "duration"});

    // 長さ。音素と文頭・文末は必ず 1 フレーム以上、ポーズ類は「ある」と予測されたときだけ
    std::vector<int> length(n);
    int frames = 0;
    for (int i = 0; i < n; i++) {
        const float *p = out[1].GetTensorData<float>() + 2 * i;
        if (is_phone(symbols[i]) || is_edge(symbols[i]) || p[1] > 0)
            length[i] = std::max((int)std::nearbyint(std::expm1(std::min(std::max(p[0], 0.f), std::log1p(400.f))) / o.speed), 1);
        frames += length[i];
    }
    if (frames > MAX_FRAMES) throw TooLong("フレームが多すぎる");
    const float lead = is_edge(symbols[0]) ? length[0] * HOP / 4.f : 0, trail = is_edge(symbols[n - 1]) ? length[n - 1] * HOP / 4.f : 0;

    // フレームに展開し、音素の中での位置を添える
    std::vector<float> hidden((size_t)frames * WIDTH), position((size_t)frames * 3);
    std::unique_ptr<bool[]> vowel(new bool[frames]);
    for (int i = 0, t = 0; i < n; i++)
        for (int j = 0; j < length[i]; j++, t++) {
            std::copy_n(out[0].GetTensorData<float>() + (size_t)i * WIDTH, WIDTH, hidden.data() + (size_t)t * WIDTH);
            float at = (j + 0.5f) / length[i], *p = position.data() + 3 * t;
            p[0] = at;
            p[1] = 1 - at;
            p[2] = std::log1p((float)length[i]) / 4;
            vowel[t] = is_vowel(symbols[i]);
        }
    out.clear();
    float range = o.pitch_range;
    out = run<5, 3>(prosody_, {"frames", "position", "vowel", "voice", "pitch_range"},
                    {tensor(hidden.data(), hidden.size(), {1, frames, WIDTH}), tensor(position.data(), position.size(), {1, frames, 3}), tensor(vowel.get(), frames, {1, frames}),
                     tensor(voice.data(), 1, {1}), tensor(&range, 1, {1})},
                    {"prosody", "harmonic", "noise"});
    std::vector<float>().swap(hidden);
    std::vector<float> f0(frames);
    for (int t = 0; t < frames; t++) f0[t] = std::min(std::max(F0_REFERENCE * std::exp(out[0].GetTensorData<float>()[3 * t] + o.pitch_shift), F0_MIN), F0_MAX);

    // 文頭と文末の無音区間を消す（各区間の 1/4 が無音、次の 1/4 が余弦の立ち上がり）
    const int64_t samples = (int64_t)frames * HOP;
    int64_t at = 0;
    std::vector<float> wave;
    const int threads = threads_ <= 1 || frames < 48 ? 1 : frames < 128 ? std::min(threads_, 2) : threads_;      // ncnn 版と同じ
    vocode(f0.data(), ncnn::Mat(HARMONIC, frames, out[1].GetTensorData<float>()), ncnn::Mat(NOISE, frames, out[2].GetTensorData<float>()), frames, o.seed, phase_noise_[voice[0]], [&](const float *block, int size) {
        wave.assign(block, block + size);
        for (int i = 0; i < size; i++, at++) {
            if (lead && at < 2 * lead) wave[i] *= rise((at - lead) / lead);
            if (trail && at >= samples - 2 * trail) wave[i] *= rise((samples - trail - at) / trail);
        }
        sink(wave.data(), size);
    }, threads);
}

void ChibiTTS::speak_stream(const std::string &text, const Options &o, const Sink &sink) const {
    auto pieces = sentences(finished(decode(text)));
    std::reverse(pieces.begin(), pieces.end());
    Options one = o;      // n 番目の文の seed は seed + n
    int count = 0;
    while (!pieces.empty()) {
        std::u32string piece = pieces.back();
        pieces.pop_back();
        try {
            synthesize(read(piece), one, sink);
        } catch (const NothingToRead &) {
            continue;
        } catch (const TooLong &) {
            auto parts = shorter(piece);
            if (parts.empty()) throw;
            pieces.insert(pieces.end(), parts.rbegin(), parts.rend());
            continue;
        }
        one.seed++;
        count++;
    }
    if (!count) throw NothingToRead("読める文がない");
}

std::vector<float> ChibiTTS::speak(const std::string &text, const Options &o) const {
    std::vector<float> wave;
    speak_stream(text, o, [&](const float *block, int size) { wave.insert(wave.end(), block, block + size); });
    float loudest = 0;
    for (float v : wave) loudest = std::max(loudest, std::fabs(v));
    if (loudest > PEAK)
        for (float &v : wave) v *= PEAK / loudest;
    return wave;
}

}  // namespace chibi
