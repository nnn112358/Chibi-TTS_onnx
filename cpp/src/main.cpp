// Author: @nnn112358
// Chibi-TTS_ncnn の同名ファイルのコピー。onnxruntime 版でもそのまま使う。
// コマンド: chibi "今日はとてもいい天気ですね。" -o out.wav
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "chibi/chibi.h"

namespace {

const char *USAGE = R"(使い方: chibi 文章 [-o out.wav] [--models models] [--voice yamato|mio] [--speed 1] [--pitch-shift 0] [--pitch-range 1] [--seed 0]
  --threads N      スレッド数（既定 1）
  --stream         できた所から順に書く（音量をそろえず、波形全体を持たない）
  --integer 0|1|2  整数で計算する範囲。0: なし、1: 読みだけ（既定）、2: 読みと声
  --bench N        標準入力の 1 行 1 文を N 回ずつ合成し、時間とメモリ（KiB）を JSON で書く（Linux）
)";

class Wav {      // 16 bit mono。長さは最後に書き直す
public:
    explicit Wav(const std::string &path) : f_(path, std::ios::binary) {
        if (!f_) throw std::runtime_error("書けない: " + path);
        header();
    }
    void write(const float *x, int n) {
        for (int i = 0; i < n; i++) {
            int v = (int)std::nearbyint(std::min(std::max(x[i], -1.f), 1.f) * 32767);
            char b[2] = {(char)v, (char)(v >> 8)};
            f_.write(b, 2);
        }
        count += n;
    }
    ~Wav() { f_.seekp(0), header(); }
    uint32_t count = 0;

private:
    void header() {
        uint32_t size = count * 2, v[11] = {0x46464952, size + 36, 0x45564157, 0x20746d66, 16, 1 | 1 << 16, chibi::RATE, chibi::RATE * 2, 2 | 16 << 16, 0x61746164, size};
        for (uint32_t x : v)
            for (int i = 0; i < 4; i++) f_.put((char)(x >> 8 * i));
    }
    std::ofstream f_;
};

long status(const char *key) {
    std::ifstream f("/proc/self/status");
    for (std::string line; std::getline(f, line);)
        if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key) + 1);
    return 0;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void bench(const chibi::ChibiTTS &tts, const chibi::Options &o, int repeat, double load) {
    long loaded = status("VmRSS");
    std::ofstream("/proc/self/clear_refs") << 5;      // 最大値を測り直す
    std::printf("{\"load_s\": %.5f, \"loaded_kib\": %ld, \"sentences\": [", load, loaded);
    bool first = true;
    for (std::string line; std::getline(std::cin, line); first = false) {
        std::printf("%s{", first ? "" : ", ");
        std::string yomi, voice;
        long samples = 0;
        for (int i = 0; i < repeat; i++) {
            double a = now();
            auto x = tts.read(chibi::decode(line));
            double b = now();
            samples = 0;
            tts.synthesize(x, o, [&](const float *, int n) { samples += n; });
            double c = now();
            yomi += (i ? ", " : "") + std::to_string(b - a);
            voice += (i ? ", " : "") + std::to_string(c - b);
        }
        std::printf("\"samples\": %ld, \"yomi_s\": [%s], \"voice_s\": [%s]}", samples, yomi.c_str(), voice.c_str());
    }
    std::printf("], \"peak_kib\": %ld, \"rss_kib\": %ld, \"anon_kib\": %ld, \"file_kib\": %ld}\n", status("VmHWM"), status("VmRSS"), status("RssAnon"), status("RssFile"));
}

}  // namespace

int main(int argc, char **argv) try {
#ifdef __GLIBC__
    mallopt(M_MMAP_THRESHOLD, 256 << 10);      // 大きな作業領域は、使い終わったらすぐ OS に返す
#endif
    std::string text, output = "out.wav", models = "models";
    chibi::Options o;
    int threads = 1, integer = 1, repeat = 0;
    bool stream = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&] {
            if (i + 1 >= argc) throw std::invalid_argument(a + " の値が無い");
            return std::string(argv[++i]);
        };
        if (a == "-o" || a == "--output") output = value();
        else if (a == "--models") models = value();
        else if (a == "--voice") o.voice = value();
        else if (a == "--speed") o.speed = std::stof(value());
        else if (a == "--pitch-shift") o.pitch_shift = std::stof(value());
        else if (a == "--pitch-range") o.pitch_range = std::stof(value());
        else if (a == "--seed") o.seed = std::stoul(value());
        else if (a == "--threads") threads = std::stoi(value());
        else if (a == "--integer") integer = std::stoi(value());
        else if (a == "--bench") repeat = std::stoi(value());
        else if (a == "--stream") stream = true;
        else if (a == "-h" || a == "--help" || (a.size() > 1 && a[0] == '-') || !text.empty()) return std::fputs(USAGE, stderr), a != "-h" && a != "--help";
        else text = a;
    }
    if (text.empty() && !repeat) return std::fputs(USAGE, stderr), 1;
    double start = now();
    chibi::ChibiTTS tts(models, threads, integer >= 1, integer >= 2);
    if (repeat) return bench(tts, o, repeat, now() - start), 0;
    Wav wav(output);
    if (stream) {
        tts.speak_stream(text, o, [&](const float *x, int n) { wav.write(x, n); });
    } else {
        auto wave = tts.speak(text, o);
        wav.write(wave.data(), (int)wave.size());
    }
    std::printf("%s: %.2f s\n", output.c_str(), wav.count / (double)chibi::RATE);
} catch (const std::exception &e) {
    std::fprintf(stderr, "chibi: %s\n", e.what());
    return 1;
}
