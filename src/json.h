// Minimal JSON reader for effect manifests: objects, arrays, strings, numbers, true/false/null.
// No dependencies. Throws std::runtime_error with a position on malformed input.
#pragma once
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace onnxfx::json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Value> a;
    std::map<std::string, Value> o;

    bool isObject() const { return type == Type::Object; }
    bool isArray() const { return type == Type::Array; }
    bool isString() const { return type == Type::String; }
    bool isNumber() const { return type == Type::Number; }
    bool isBool() const { return type == Type::Bool; }
    // nullptr when this is not an object or has no such key
    const Value* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = o.find(key);
        return it == o.end() ? nullptr : &it->second;
    }
};

class Parser {
public:
    explicit Parser(const std::string& text) : t_(text) {}
    Value parse() {
        Value v = value();
        ws();
        if (i_ != t_.size()) fail("unexpected text after the end");
        return v;
    }

private:
    const std::string& t_;
    size_t i_ = 0;

    [[noreturn]] void fail(const std::string& what) {
        size_t line = 1, col = 1;
        for (size_t k = 0; k < i_ && k < t_.size(); ++k) {
            if (t_[k] == '\n') ++line, col = 1;
            else ++col;
        }
        throw std::runtime_error("JSON line " + std::to_string(line) + ", column " + std::to_string(col) + ": " + what);
    }
    void ws() {
        while (i_ < t_.size() && (t_[i_] == ' ' || t_[i_] == '\t' || t_[i_] == '\n' || t_[i_] == '\r')) ++i_;
    }
    char peek() {
        ws();
        return i_ < t_.size() ? t_[i_] : '\0';
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++i_;
    }
    bool literal(const char* word) {
        size_t n = strlen(word);
        if (t_.compare(i_, n, word) == 0) {
            i_ += n;
            return true;
        }
        return false;
    }
    Value value() {
        Value v;
        switch (peek()) {
            case '{': {
                v.type = Value::Type::Object;
                ++i_;
                if (peek() == '}') { ++i_; return v; }
                for (;;) {
                    if (peek() != '"') fail("expected a key in quotes");
                    std::string key = str();
                    expect(':');
                    v.o[key] = value();
                    if (peek() == ',') { ++i_; continue; }
                    expect('}');
                    return v;
                }
            }
            case '[': {
                v.type = Value::Type::Array;
                ++i_;
                if (peek() == ']') { ++i_; return v; }
                for (;;) {
                    v.a.push_back(value());
                    if (peek() == ',') { ++i_; continue; }
                    expect(']');
                    return v;
                }
            }
            case '"':
                v.type = Value::Type::String;
                v.s = str();
                return v;
            case 't': if (literal("true")) { v.type = Value::Type::Bool; v.b = true; return v; } break;
            case 'f': if (literal("false")) { v.type = Value::Type::Bool; return v; } break;
            case 'n': if (literal("null")) return v; break;
            default: {
                const char* start = t_.c_str() + i_;
                char* end = nullptr;
                double d = strtod(start, &end);
                if (end != start) {
                    i_ += end - start;
                    v.type = Value::Type::Number;
                    v.n = d;
                    return v;
                }
            }
        }
        fail("unexpected character");
    }
    std::string str() {
        ++i_;  // opening quote
        std::string out;
        while (i_ < t_.size() && t_[i_] != '"') {
            char c = t_[i_++];
            if (c != '\\') { out += c; continue; }
            if (i_ >= t_.size()) break;
            char e = t_[i_++];
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    if (i_ + 4 > t_.size()) fail("bad \\u escape");
                    unsigned cp = std::stoul(t_.substr(i_, 4), nullptr, 16);
                    i_ += 4;
                    // UTF-8 encode (basic multilingual plane is enough for labels)
                    if (cp < 0x80) out += (char)cp;
                    else if (cp < 0x800) out += (char)(0xC0 | (cp >> 6)), out += (char)(0x80 | (cp & 0x3F));
                    else out += (char)(0xE0 | (cp >> 12)), out += (char)(0x80 | ((cp >> 6) & 0x3F)), out += (char)(0x80 | (cp & 0x3F));
                    break;
                }
                default: out += e;  // \" \\ \/
            }
        }
        if (i_ >= t_.size()) fail("unterminated string");
        ++i_;  // closing quote
        return out;
    }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace onnxfx::json
