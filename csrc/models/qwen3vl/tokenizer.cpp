#include "models/qwen3vl/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace h3cuda {

namespace {

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0x10FFFF) {
    out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    append_utf8(out, 0xFFFD);
  }
}

// Decode one UTF-8 codepoint starting at s[pos]; advances pos by at least 1.
uint32_t decode_utf8(std::string_view s, std::size_t& pos) noexcept {
  uint8_t c0 = static_cast<uint8_t>(s[pos]);
  if (c0 < 0x80) {
    pos += 1;
    return c0;
  }
  if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
    uint8_t c1 = static_cast<uint8_t>(s[pos + 1]);
    if ((c1 & 0xC0) == 0x80) {
      pos += 2;
      return ((uint32_t(c0 & 0x1F) << 6) | uint32_t(c1 & 0x3F));
    }
  } else if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
    uint8_t c1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t c2 = static_cast<uint8_t>(s[pos + 2]);
    if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
      pos += 3;
      return ((uint32_t(c0 & 0x0F) << 12) | (uint32_t(c1 & 0x3F) << 6) | uint32_t(c2 & 0x3F));
    }
  } else if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
    uint8_t c1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t c2 = static_cast<uint8_t>(s[pos + 2]);
    uint8_t c3 = static_cast<uint8_t>(s[pos + 3]);
    if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
      pos += 4;
      return ((uint32_t(c0 & 0x07) << 18) | (uint32_t(c1 & 0x3F) << 12) | (uint32_t(c2 & 0x3F) << 6) |
              uint32_t(c3 & 0x3F));
    }
  }
  pos += 1;
  return 0xFFFD;
}

bool is_unicode_whitespace(uint32_t cp) noexcept {
  if (cp <= 0x20) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
  if (cp < 0x80) return false;
  return cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
         cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_unicode_number(uint32_t cp) noexcept {
  if (cp >= '0' && cp <= '9') return true;
  if (cp < 0x80) return false;
  return (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE) ||
          (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) || (cp >= 0x0966 && cp <= 0x096F) ||
          (cp >= 0x2150 && cp <= 0x2189) || (cp >= 0xFF10 && cp <= 0xFF19));
}

bool is_unicode_letter(uint32_t cp) noexcept {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x80) return false;
  if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x02FF)) return true;
  if (cp >= 0x0370 && cp <= 0x052F) return true;  // Greek, Cyrillic
  if (cp >= 0x0531 && cp <= 0x1FFF) {
    // Armenian, Hebrew, Arabic, Devanagari, Thai, Georgian, Hangul Jamo, Latin Extended Additional, etc.
    // Exclude general punctuation/symbols/digits already handled.
    if (is_unicode_number(cp) || is_unicode_whitespace(cp)) return false;
    return true;
  }
  if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA) || (cp >= 0x3105 && cp <= 0x312F)) return true;
  if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF)) return true;  // CJK Unified Ideographs
  if (cp >= 0xAC00 && cp <= 0xD7A3) return true;                                      // Hangul Syllables
  if (cp >= 0xF900 && cp <= 0xFAFF) return true;                                      // CJK Compatibility
  if ((cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A) || (cp >= 0xFF66 && cp <= 0xFFDC)) return true;
  if (cp >= 0x20000 && cp <= 0x2FA1F) return true;  // CJK Extensions B-F
  return false;
}

struct Utf8Char {
  uint32_t cp;
  std::size_t start;
  std::size_t end;
};

// Exact Qwen2 / Qwen3 pre-tokenizer pattern:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> qwen2_pretokenize(std::string_view text) {
  std::vector<Utf8Char> chars;
  chars.reserve(text.size());
  std::size_t p = 0;
  while (p < text.size()) {
    std::size_t st = p;
    uint32_t cp = decode_utf8(text, p);
    chars.push_back({cp, st, p});
  }

  auto lower_ascii = [](uint32_t cp) noexcept -> uint32_t {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32) : cp;
  };

  std::vector<std::string> pieces;
  const std::size_t n = chars.size();
  std::size_t i = 0;

  while (i < n) {
    const std::size_t start_idx = i;
    uint32_t c0 = chars[i].cp;

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c0 == '\'' && i + 1 < n) {
      uint32_t c1 = lower_ascii(chars[i + 1].cp);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        i += 2;
        pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
        continue;
      }
      if (i + 2 < n) {
        uint32_t c2 = lower_ascii(chars[i + 2].cp);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          i += 3;
          pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
          continue;
        }
      }
    }

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (is_unicode_letter(c0)) {
      i += 1;
      while (i < n && is_unicode_letter(chars[i].cp)) ++i;
      pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
      continue;
    }
    if (c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) && i + 1 < n && is_unicode_letter(chars[i + 1].cp)) {
      i += 2;
      while (i < n && is_unicode_letter(chars[i].cp)) ++i;
      pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
      continue;
    }

    // 3. \p{N} (single digit/number)
    if (is_unicode_number(c0)) {
      i += 1;
      pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
      continue;
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    {
      std::size_t j = i;
      if (chars[j].cp == ' ' && j + 1 < n) {
        uint32_t nxt = chars[j + 1].cp;
        if (!is_unicode_whitespace(nxt) && !is_unicode_letter(nxt) && !is_unicode_number(nxt)) {
          j += 1;
        }
      }
      if (j < n && !is_unicode_whitespace(chars[j].cp) && !is_unicode_letter(chars[j].cp) &&
          !is_unicode_number(chars[j].cp)) {
        while (j < n && !is_unicode_whitespace(chars[j].cp) && !is_unicode_letter(chars[j].cp) &&
               !is_unicode_number(chars[j].cp)) {
          ++j;
        }
        while (j < n && (chars[j].cp == '\r' || chars[j].cp == '\n')) ++j;
        i = j;
        pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
        continue;
      }
    }

    // 5. \s*[\r\n]+
    if (is_unicode_whitespace(c0)) {
      std::size_t ws_end = i;
      std::size_t last_nl = std::numeric_limits<std::size_t>::max();
      while (ws_end < n && is_unicode_whitespace(chars[ws_end].cp)) {
        if (chars[ws_end].cp == '\r' || chars[ws_end].cp == '\n') last_nl = ws_end;
        ++ws_end;
      }
      if (last_nl != std::numeric_limits<std::size_t>::max()) {
        i = last_nl + 1;
        pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
        continue;
      }

      // 6. \s+(?!\S)
      std::size_t ws_len = ws_end - i;
      if (ws_end == n) {
        i = ws_end;
        pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
        continue;
      }
      if (ws_len > 1) {
        // Match all but the last whitespace char (which precedes \S)
        i = ws_end - 1;
        pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
        continue;
      }

      // 7. \s+
      i = ws_end;
      pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
      continue;
    }

    // Fallback: advance 1 codepoint to guarantee progress.
    i += 1;
    pieces.emplace_back(text.substr(chars[start_idx].start, chars[i - 1].end - chars[start_idx].start));
  }

  return pieces;
}

// Fast streaming JSON scanner for HuggingFace `tokenizer.json` (zero DOM overhead).
class JsonScanner {
 public:
  explicit JsonScanner(std::string_view src) : s_(src) {}

  void skip_ws() noexcept {
    while (p_ < s_.size()) {
      char c = s_[p_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++p_;
      } else {
        break;
      }
    }
  }

  char peek() {
    skip_ws();
    if (p_ >= s_.size()) throw std::runtime_error("Unexpected EOF in tokenizer.json");
    return s_[p_];
  }

  bool consume(char expected) {
    skip_ws();
    if (p_ < s_.size() && s_[p_] == expected) {
      ++p_;
      return true;
    }
    return false;
  }

  void expect(char expected) {
    if (!consume(expected)) {
      throw std::runtime_error(std::string("Expected '") + expected + "' in tokenizer.json at offset " +
                               std::to_string(p_));
    }
  }

  uint32_t parse_hex4() {
    if (p_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape in tokenizer.json");
    uint32_t val = 0;
    for (int k = 0; k < 4; ++k) {
      char ch = s_[p_++];
      val <<= 4;
      if (ch >= '0' && ch <= '9') {
        val |= uint32_t(ch - '0');
      } else if (ch >= 'a' && ch <= 'f') {
        val |= uint32_t(ch - 'a' + 10);
      } else if (ch >= 'A' && ch <= 'F') {
        val |= uint32_t(ch - 'A' + 10);
      } else {
        throw std::runtime_error("Invalid hex digit in \\u escape in tokenizer.json");
      }
    }
    return val;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (p_ < s_.size()) {
      char c = s_[p_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (p_ >= s_.size()) throw std::runtime_error("Truncated escape in tokenizer.json");
        char esc = s_[p_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              // UTF-16 surrogate pair
              if (p_ + 2 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                p_ += 2;
                uint32_t lo = parse_hex4();
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                  cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                }
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated string in tokenizer.json");
  }

  int64_t parse_int() {
    skip_ws();
    bool neg = false;
    if (p_ < s_.size() && s_[p_] == '-') {
      neg = true;
      ++p_;
    }
    if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) {
      throw std::runtime_error("Expected integer in tokenizer.json at offset " + std::to_string(p_));
    }
    int64_t val = 0;
    while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) {
      val = val * 10 + (s_[p_++] - '0');
    }
    return neg ? -val : val;
  }

  void skip_value() {
    char c = peek();
    if (c == '"') {
      (void)parse_string();
    } else if (c == '{') {
      expect('{');
      if (consume('}')) return;
      while (true) {
        (void)parse_string();
        expect(':');
        skip_value();
        if (consume(',')) continue;
        expect('}');
        break;
      }
    } else if (c == '[') {
      expect('[');
      if (consume(']')) return;
      while (true) {
        skip_value();
        if (consume(',')) continue;
        expect(']');
        break;
      }
    } else if (c == 't') {
      p_ += 4;
    } else if (c == 'f') {
      p_ += 5;
    } else if (c == 'n') {
      p_ += 4;
    } else {
      // Number
      while (p_ < s_.size()) {
        char ch = s_[p_];
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E') {
          ++p_;
        } else {
          break;
        }
      }
    }
  }

 private:
  std::string_view s_;
  std::size_t p_ = 0;
};

}  // namespace

void QwenTokenizer::init_byte_tables() {
  bool direct[256] = {};
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;

  unicode_to_byte_.clear();
  unicode_to_byte_.reserve(512);
  uint32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
    std::string u;
    append_utf8(u, cp);
    byte_to_unicode_[b] = u;
    unicode_to_byte_[u] = static_cast<uint8_t>(b);
  }
}

void QwenTokenizer::load(const std::filesystem::path& tokenizer_json_path) {
  init_byte_tables();
  vocab_.clear();
  id_to_token_.clear();
  merge_ranks_.clear();
  added_tokens_.clear();
  added_id_to_str_.clear();
  std::fill(std::begin(added_first_byte_), std::end(added_first_byte_), false);
  vision_start_id_ = kDefaultVisionStartId;
  vision_end_id_ = kDefaultVisionEndId;
  image_pad_id_ = kDefaultImagePadId;
  video_pad_id_ = kDefaultVideoPadId;

  std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Failed to open tokenizer.json: " + tokenizer_json_path.string());
  }
  const std::streamsize sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::string content(static_cast<std::size_t>(sz), '\0');
  if (sz > 0 && !ifs.read(content.data(), sz)) {
    throw std::runtime_error("Failed to read tokenizer.json: " + tokenizer_json_path.string());
  }

  JsonScanner js(content);
  js.expect('{');
  if (!js.consume('}')) {
    while (true) {
      std::string key = js.parse_string();
      js.expect(':');

      if (key == "added_tokens") {
        js.expect('[');
        if (!js.consume(']')) {
          while (true) {
            js.expect('{');
            int32_t id = -1;
            std::string tok_content;
            if (!js.consume('}')) {
              while (true) {
                std::string fk = js.parse_string();
                js.expect(':');
                if (fk == "id") {
                  id = static_cast<int32_t>(js.parse_int());
                } else if (fk == "content") {
                  tok_content = js.parse_string();
                } else {
                  js.skip_value();
                }
                if (js.consume(',')) continue;
                js.expect('}');
                break;
              }
            }
            if (id >= 0 && !tok_content.empty()) {
              added_tokens_.emplace_back(tok_content, id);
              added_id_to_str_[id] = tok_content;
              vocab_[tok_content] = id;
              id_to_token_[id] = tok_content;
              if (tok_content == "<|vision_start|>") vision_start_id_ = id;
              if (tok_content == "<|vision_end|>") vision_end_id_ = id;
              if (tok_content == "<|image_pad|>") image_pad_id_ = id;
              if (tok_content == "<|video_pad|>") video_pad_id_ = id;
            }
            if (js.consume(',')) continue;
            js.expect(']');
            break;
          }
        }
      } else if (key == "model") {
        js.expect('{');
        if (!js.consume('}')) {
          while (true) {
            std::string mk = js.parse_string();
            js.expect(':');
            if (mk == "vocab") {
              vocab_.reserve(200000);
              id_to_token_.reserve(200000);
              js.expect('{');
              if (!js.consume('}')) {
                while (true) {
                  std::string tok = js.parse_string();
                  js.expect(':');
                  int32_t id = static_cast<int32_t>(js.parse_int());
                  vocab_[tok] = id;
                  id_to_token_[id] = std::move(tok);
                  if (js.consume(',')) continue;
                  js.expect('}');
                  break;
                }
              }
            } else if (mk == "merges") {
              merge_ranks_.reserve(200000);
              js.expect('[');
              int32_t rank = 0;
              if (!js.consume(']')) {
                while (true) {
                  if (js.peek() == '[') {
                    // HF tokenizers >= 0.20 format: ["tokA", "tokB"]
                    js.expect('[');
                    std::string a = js.parse_string();
                    js.expect(',');
                    std::string b = js.parse_string();
                    js.expect(']');
                    merge_ranks_.emplace(std::make_pair(std::move(a), std::move(b)), rank++);
                  } else {
                    // Classic format: "tokA tokB"
                    std::string line = js.parse_string();
                    std::size_t sp = line.find(' ');
                    if (sp != std::string::npos) {
                      merge_ranks_.emplace(std::make_pair(line.substr(0, sp), line.substr(sp + 1)), rank++);
                    }
                  }
                  if (js.consume(',')) continue;
                  js.expect(']');
                  break;
                }
              }
            } else {
              js.skip_value();
            }
            if (js.consume(',')) continue;
            js.expect('}');
            break;
          }
        }
      } else {
        js.skip_value();
      }

      if (js.consume(',')) continue;
      js.expect('}');
      break;
    }
  }

  // Sort added tokens longest-first so greedy matching picks the longest token first.
  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  for (const auto& [tok_str, tok_id] : added_tokens_) {
    (void)tok_id;
    if (!tok_str.empty()) {
      added_first_byte_[static_cast<unsigned char>(tok_str[0])] = true;
    }
  }

  if (vocab_.empty()) {
    throw std::runtime_error("Loaded empty vocabulary from " + tokenizer_json_path.string());
  }
  loaded_ = true;
}

std::vector<std::string> QwenTokenizer::bpe(const std::string& byte_unicode_token) const {
  // Split byte-unicode UTF-8 string into individual unicode characters (each represents 1 raw byte).
  std::vector<std::string> word;
  std::size_t pos = 0;
  while (pos < byte_unicode_token.size()) {
    std::size_t st = pos;
    (void)decode_utf8(byte_unicode_token, pos);
    word.emplace_back(byte_unicode_token.substr(st, pos - st));
  }
  if (word.size() <= 1) return word;

  while (word.size() > 1) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    std::size_t best_idx = std::numeric_limits<std::size_t>::max();

    for (std::size_t i = 0; i + 1 < word.size(); ++i) {
      auto it = merge_ranks_.find({word[i], word[i + 1]});
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == std::numeric_limits<std::size_t>::max()) break;

    const std::string first = word[best_idx];
    const std::string second = word[best_idx + 1];

    std::vector<std::string> next_word;
    next_word.reserve(word.size());
    std::size_t i = 0;
    while (i < word.size()) {
      if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
        next_word.emplace_back(first + second);
        i += 2;
      } else {
        next_word.emplace_back(std::move(word[i]));
        i += 1;
      }
    }
    word = std::move(next_word);
  }
  return word;
}

void QwenTokenizer::encode_chunk(const std::string& piece, std::vector<int32_t>& out) const {
  if (piece.empty()) return;
  auto pre_tokens = qwen2_pretokenize(piece);
  for (const std::string& pt : pre_tokens) {
    std::string mapped;
    mapped.reserve(pt.size() * 2);
    for (unsigned char b : pt) {
      mapped += byte_to_unicode_[b];
    }
    auto bpe_tokens = bpe(mapped);
    for (const std::string& tok : bpe_tokens) {
      auto it = vocab_.find(tok);
      if (it != vocab_.end()) {
        out.push_back(it->second);
      } else {
        // Fallback byte-by-byte if an unknown composite appeared.
        std::size_t pos = 0;
        while (pos < tok.size()) {
          std::size_t st = pos;
          (void)decode_utf8(tok, pos);
          auto bit = vocab_.find(tok.substr(st, pos - st));
          if (bit != vocab_.end()) out.push_back(bit->second);
        }
      }
    }
  }
}

std::vector<int32_t> QwenTokenizer::encode_verbatim(const std::string& text) const {
  if (!loaded_) {
    throw std::runtime_error("QwenTokenizer::encode_verbatim called before load()");
  }
  std::vector<int32_t> ids;
  if (text.empty()) return ids;

  // Split literal added tokens if any appear in text; encode intervening text verbatim (no chat template / BOS / EOS).
  std::size_t pos = 0;
  std::size_t plain_start = 0;
  while (pos < text.size()) {
    bool matched = false;
    if (added_first_byte_[static_cast<unsigned char>(text[pos])]) {
      for (const auto& [tok_str, tok_id] : added_tokens_) {
        if (pos + tok_str.size() <= text.size() &&
            std::string_view(text).substr(pos, tok_str.size()) == tok_str) {
          if (pos > plain_start) {
            encode_chunk(text.substr(plain_start, pos - plain_start), ids);
          }
          ids.push_back(tok_id);
          pos += tok_str.size();
          plain_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      ++pos;
    }
  }
  if (plain_start < text.size()) {
    encode_chunk(text.substr(plain_start), ids);
  }
  return ids;
}

std::string QwenTokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) {
    auto ait = added_id_to_str_.find(id);
    if (ait != added_id_to_str_.end()) {
      out += ait->second;
      continue;
    }
    auto it = id_to_token_.find(id);
    if (it == id_to_token_.end()) continue;
    const std::string& tok = it->second;
    std::size_t pos = 0;
    while (pos < tok.size()) {
      std::size_t st = pos;
      (void)decode_utf8(tok, pos);
      auto bit = unicode_to_byte_.find(tok.substr(st, pos - st));
      if (bit != unicode_to_byte_.end()) {
        out.push_back(static_cast<char>(bit->second));
      } else {
        out.append(tok.substr(st, pos - st));
      }
    }
  }
  return out;
}

int32_t QwenTokenizer::token_to_id(const std::string& token) const {
  auto it = vocab_.find(token);
  return it != vocab_.end() ? it->second : -1;
}

}  // namespace h3cuda
