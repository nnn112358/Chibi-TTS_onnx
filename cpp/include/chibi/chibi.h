// Author: @nnn112358
// Chibi-TTS_ncnn の同名ファイルのコピー。このリポジトリでは cpp/include/net.h が ncnn の代わりになり、Net は onnxruntime のセッションを持つ。
// chibi-tts（日本語 TTS, 24 kHz）を ncnn だけで動かす。Python も onnxruntime も要らない。
//
// 流れ: 文 → [reader] かな → [accent] アクセント → layer 1（音素とピッチ）→ 無声化 → [encoder] 長さ → フレームに展開
//       → [prosody] F0 など → [acoustic] フィルタ係数 → パルス列と雑音にフィルタ → 波形      （[ ] が ncnn のネット）
//
// 元の実装: https://github.com/simulacra-inc/chibi-tts, https://github.com/simulacra-inc/chibi-yomi （Apache License 2.0）
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <net.h>

namespace chibi {

// ---------------------------------------------------------------- 文字処理（text.cpp。chibi_text.py と同じ結果になる）
struct NothingToRead : std::runtime_error { using runtime_error::runtime_error; };      // 読むかなが無い文
struct TooLong : std::runtime_error { using runtime_error::runtime_error; };            // 1 回で合成できる長さを超えた

std::u32string decode(const std::string &utf8);
std::string encode(const std::u32string &text);
std::u32string normalize(const std::u32string &text);                       // NFKC
std::u32string finished(const std::u32string &text);                        // 終わりの記号が無ければ 。を足す
std::vector<std::u32string> sentences(const std::u32string &text);          // 文に分ける
std::vector<std::u32string> shorter(const std::u32string &text);            // 長すぎる文を読点などで切る
std::vector<std::u32string> split_moras(const std::u32string &kana);

class Words {      // 英単語の辞書（words.tsv）。ファイルの中身をそのまま持ち、二分探索する
public:
    void load(const std::string &path);
    std::u32string substitute(const std::u32string &text) const;

private:
    const char *find(const std::string &key) const;
    std::string data_;
    std::vector<uint32_t> at_;
    int longest_ = 1;
};

struct Layer1 { std::vector<uint8_t> symbols, pitch; };      // 記号の番号と、0〜3 のピッチ
Layer1 layer1(const std::u32string &text, const std::u32string &reading, const std::vector<bool> &long_vowel);
std::vector<uint8_t> devoice(const Layer1 &x);
const char *symbol_name(int id);
bool is_phone(int id);
bool is_vowel(int id);
bool is_edge(int id);

// ---------------------------------------------------------------- ボコーダ（vocoder.cpp）
constexpr int RATE = 24000, HOP = 256, CAUSAL = 80, ANTI = 16, NOISE_CEP = 32;
constexpr int HARMONIC = CAUSAL + ANTI + 2, NOISE = NOISE_CEP + 4;          // 1 フレームの係数（終わりはサブフレームごとのゲイン）

using Sink = std::function<void(const float *, int)>;      // できた波形を順に受け取る
// f0 [frames] と係数 [frames × HARMONIC]・[frames × NOISE] → 波形 [frames × HOP]。作業領域は文の長さに依らない
void vocode(const float *f0, const ncnn::Mat &harmonic, const ncnn::Mat &noise, int frames, uint32_t seed, float phase_depth, const Sink &sink, int threads = 1);

// ---------------------------------------------------------------- 本体（chibi.cpp）
struct Options {
    std::string voice = "yamato";
    float speed = 1, pitch_shift = 0, pitch_range = 1;      // 話速、log F0 に足す値、抑揚の倍率
    uint32_t seed = 0;
};

class ChibiTTS {
public:
    // integer_yomi / integer_voice: 入力も int8 にして整数で計算する（速いが、公式の int8 の実装とは計算が変わる）
    explicit ChibiTTS(const std::string &models, int threads = 1, bool integer_yomi = true, bool integer_voice = false);

    Layer1 read(const std::u32string &sentence, std::u32string *reading = nullptr) const;             // 1 文 → layer 1
    void synthesize(const Layer1 &x, const Options &o, const Sink &sink) const;                       // 1 文の波形
    void speak_stream(const std::string &text, const Options &o, const Sink &sink) const;             // 任意の長さ。音量はそろえない
    std::vector<float> speak(const std::string &text, const Options &o) const;                        // 最大値が 0.99 を超えたら下げる
    Words words;

private:
    struct Codes {      // 文字 → 番号
        std::vector<std::pair<std::u32string, int>> table;
        int operator()(const std::u32string &key) const;
    };
    int threads_ = 1;
    std::vector<std::u32string> tokens_, boundaries_;
    std::vector<std::string> voices_;
    std::vector<float> phase_noise_;
    Codes chars_, moras_;
    ncnn::Mat rot_cos_, rot_sin_;
    ncnn::Net reader_, accent_, encoder_, prosody_, acoustic_;
};

}  // namespace chibi
