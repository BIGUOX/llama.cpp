#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// Model-local MoE telemetry. The graph already names the selected expert IDs
// ffn_moe_topk-<layer>; the eval callback reads only those I32 tensors.
// No model weights or logits are exposed.
class server_expert_telemetry {
public:
    struct snapshot {
        int rows = 0;
        int cols = 0;
        uint64_t seq = 0;
        std::string map;
        std::string hits;
        std::string latest;
    };

    static server_expert_telemetry & instance() {
        static server_expert_telemetry telemetry;
        return telemetry;
    }

    static int expert_count(const llama_model * model) {
        const int n = llama_model_meta_count(model);
        char key[256];
        char value[64];
        for (int i = 0; i < n; ++i) {
            if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0) continue;
            const std::string name(key);
            if (name.size() < 13 || name.compare(name.size() - 13, 13, ".expert_count") != 0) continue;
            if (llama_model_meta_val_str_by_index(model, i, value, sizeof(value)) < 0) continue;
            char * end = nullptr;
            const long count = std::strtol(value, &end, 10);
            if (end != value && *end == '\0' && count > 0 && count <= 65535) return int(count);
        }
        return 0;
    }

    void configure(const llama_model * model) {
        std::lock_guard<std::mutex> lock(mu);
        rows = llama_model_n_layer(model);
        cols = expert_count(model);
        counts.assign(size_t(rows) * size_t(cols), 0);
        latest_by_layer.assign(size_t(rows), {});
        events.clear();
        seq = 0;
    }

    static bool eval(ggml_tensor * tensor, bool ask, void * user_data) {
        auto & self = *static_cast<server_expert_telemetry *>(user_data);
        constexpr const char * prefix = "ffn_moe_topk-";
        constexpr size_t prefix_len = 13;
        if (std::strncmp(tensor->name, prefix, prefix_len) != 0 || tensor->type != GGML_TYPE_I32) {
            return !ask;
        }
        char * end = nullptr;
        const long layer = std::strtol(tensor->name + prefix_len, &end, 10);
        if (end == tensor->name + prefix_len || *end != '\0' || layer < 0) return !ask;
        if (ask) return true;
        self.record(tensor, int(layer));
        return true;
    }

    snapshot read(uint64_t since) {
        std::lock_guard<std::mutex> lock(mu);
        snapshot result;
        result.rows = rows;
        result.cols = cols;
        result.seq = seq;
        const size_t n = counts.size();
        std::vector<uint8_t> bits((n + 7) / 8, 0);
        if (since == 0) {
            for (size_t index = 0; index < n; ++index) {
                if (counts[index]) bits[index >> 3] |= uint8_t(1u << (index & 7));
            }
        } else {
            for (const auto & event : events) {
                if (event.first <= since) continue;
                for (uint32_t index : event.second) bits[index >> 3] |= uint8_t(1u << (index & 7));
            }
        }
        result.hits.reserve(bits.size() * 2);
        for (uint8_t byte : bits) append_hex(result.hits, byte);
        std::fill(bits.begin(), bits.end(), 0);
        for (const auto & layer : latest_by_layer) {
            for (uint32_t index : layer) bits[index >> 3] |= uint8_t(1u << (index & 7));
        }
        result.latest.reserve(bits.size() * 2);
        for (uint8_t byte : bits) append_hex(result.latest, byte);
        result.map.reserve(n * 2);
        for (uint32_t count : counts) {
            unsigned heat = 0;
            while (count && heat < 63) { ++heat; count >>= 1; }
            // Tier 3 means unknown: llama.cpp does not report expert residency.
            append_hex(result.map, uint8_t(0xc0u | heat));
        }
        return result;
    }

private:
    static void append_hex(std::string & out, uint8_t byte) {
        constexpr char hex[] = "0123456789abcdef";
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 15]);
    }

    void record(const ggml_tensor * tensor, int layer) {
        const size_t bytes = ggml_nbytes(tensor);
        if (bytes == 0 || bytes > 4 * 1024 * 1024) return;
        std::vector<uint8_t> data(bytes);
        ggml_backend_tensor_get(tensor, data.data(), 0, bytes);

        std::lock_guard<std::mutex> lock(mu);
        if (layer >= rows || cols <= 0) return;
        std::vector<uint32_t> selected;
        std::vector<uint32_t> last_token;
        for (int64_t row = 0; row < tensor->ne[1]; ++row) {
            for (int64_t k = 0; k < tensor->ne[0]; ++k) {
                const size_t offset = size_t(row) * tensor->nb[1] + size_t(k) * tensor->nb[0];
                if (offset + sizeof(int32_t) > data.size()) continue;
                int32_t expert;
                std::memcpy(&expert, data.data() + offset, sizeof(expert));
                if (expert < 0 || expert >= cols) continue;
                const auto index = uint32_t(layer * cols + expert);
                if (counts[index] != UINT32_MAX) ++counts[index];
                selected.push_back(index);
                if (row == tensor->ne[1] - 1) last_token.push_back(index);
            }
        }
        if (selected.empty()) return;
        latest_by_layer[size_t(layer)] = std::move(last_token);
        events.emplace_back(++seq, std::move(selected));
        if (events.size() > 4096) events.pop_front();
    }

    std::mutex mu;
    int rows = 0;
    int cols = 0;
    uint64_t seq = 0;
    std::vector<uint32_t> counts;
    std::vector<std::vector<uint32_t>> latest_by_layer;
    std::deque<std::pair<uint64_t, std::vector<uint32_t>>> events;
};
