#pragma once

#include "ggml-backend.h"
#include "llama.h"

// Residency is only visible through the model's tensor buffers, which llama.h
// does not expose. server.cpp links against the libllama built from this same
// source tree (the build scripts pin the commit), so the layout matches.
#include "../../src/llama-model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

// Model-local MoE telemetry. The graph already names the selected expert IDs
// ffn_moe_topk-<layer>; the eval callback reads only those I32 tensors.
// No model weights or logits are exposed.
class server_expert_telemetry {
public:
    struct snapshot {
        int rows = 0;
        int cols = 0;
        uint64_t seq = 0;
        const char * device = "cpu";
        // Lookups served by each tier over the events still buffered.
        uint64_t lookups[4] = { 0, 0, 0, 0 };
        // Lookups served by the first GPU and by any other GPU.
        uint64_t device_lookups[2] = { 0, 0 };
        // One byte per cell: GPU index, 0xfe for host memory, 0xff for unknown.
        std::string devs;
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
        // A layer's experts share one fused tensor, so residency is known per
        // layer; every expert of the layer takes that layer's tier.
        tiers.assign(size_t(rows), 3);
        layer_devs.assign(size_t(rows), -1);
        expert_tensors.assign(size_t(rows), nullptr);
        for (int layer = 0; layer < rows; ++layer) {
            tiers[size_t(layer)] = layer_tier(model, layer);
            if (size_t(layer) >= model->layers.size()) continue;
            const llama_layer & l = model->layers[size_t(layer)];
            const ggml_tensor * tensor = l.ffn_gate_exps ? l.ffn_gate_exps
                : l.ffn_up_exps ? l.ffn_up_exps : l.ffn_down_exps;
            expert_tensors[size_t(layer)] = tensor;
            if (tensor && tensor->buffer)
                layer_devs[size_t(layer)] = buffer_device(ggml_backend_buffer_name(tensor->buffer));
        }
        device = device_kind();
        tier_events.clear();
        dev_events.clear();
        if (std::getenv("BS_EXPERTS_DEBUG")) {
            for (int layer = 0; layer < rows; ++layer) {
                const llama_layer & l = model->layers[size_t(layer)];
                const ggml_tensor * t = l.ffn_gate_exps ? l.ffn_gate_exps
                    : l.ffn_up_exps ? l.ffn_up_exps : l.ffn_down_exps;
                std::fprintf(stderr, "experts: layer %d tensor %s buffer %s host %d tier %u\n",
                    layer, t ? t->name : "-",
                    t && t->buffer ? ggml_backend_buffer_name(t->buffer) : "-",
                    t && t->buffer ? int(ggml_backend_buffer_is_host(t->buffer)) : -1,
                    unsigned(tiers[size_t(layer)]));
            }
        }
        events.clear();
        seq = 0;
    }

    // 0 disk, 1 host RAM, 2 device memory, 3 unknown
    static uint8_t layer_tier(const llama_model * model, int layer) {
        if (layer < 0 || size_t(layer) >= model->layers.size()) return 3;
        const llama_layer & l = model->layers[size_t(layer)];
        const ggml_tensor * tensor = l.ffn_gate_exps ? l.ffn_gate_exps
            : l.ffn_up_exps ? l.ffn_up_exps : l.ffn_down_exps;
        if (!tensor || !tensor->buffer) return 3;
        // The repack buffers run on the CPU but do not report themselves as
        // host buffers, so match the name as well as the buffer flag.
        const char * name = ggml_backend_buffer_name(tensor->buffer);
        const bool cpu_named = name && std::strncmp(name, "CPU", 3) == 0;
        if (!cpu_named && !ggml_backend_buffer_is_host(tensor->buffer)) return 2;
        return host_tier(tensor, name);
    }

    // A host buffer is either an allocation or a window into the mmap'd file.
    // Only the mapped case can say anything about disk; mincore() is unreliable
    // for the heap, where it reports untouched pages as not resident.
    static uint8_t host_tier(const ggml_tensor * tensor, const char * buffer_name) {
        if (!buffer_name || !std::strstr(buffer_name, "Mapped")) return 1;
#if defined(__unix__) || defined(__APPLE__)
        if (!tensor->data) return 1;
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        if (page == 0) return 1;
        const uintptr_t first = uintptr_t(tensor->data) & ~uintptr_t(page - 1);
        const uintptr_t last = (uintptr_t(tensor->data) + ggml_nbytes(tensor) + page - 1) & ~uintptr_t(page - 1);
        const size_t len = last - first;
        if (len == 0) return 1;
        std::vector<unsigned char> resident((len + page - 1) / page, 0);
#if defined(__APPLE__)
        char * vec = reinterpret_cast<char *>(resident.data());
#else
        unsigned char * vec = resident.data();
#endif
        if (mincore(reinterpret_cast<void *>(first), len, vec) != 0) return 1;
        size_t in_core = 0;
        for (unsigned char byte : resident) if (byte & 1) ++in_core;
        return (in_core * 2 >= resident.size()) ? 1 : 0;
#else
        (void) tensor;
        return 1;
#endif
    }

    // "CUDA1" / "MTL0_Mapped" -> device index; host buffers -> -1.
    static int buffer_device(const char * name) {
        if (!name) return -1;
        static const char * const prefixes[] = { "CUDA", "MTL", "Vulkan", "SYCL", "ROCm" };
        for (const char * prefix : prefixes) {
            const size_t len = std::strlen(prefix);
            if (std::strncmp(name, prefix, len) != 0) continue;
            const char * digits = name + len;
            char * end = nullptr;
            const long index = std::strtol(digits, &end, 10);
            if (end == digits || index < 0 || index > 15) return -1;
            return int(index);
        }
        return -1;
    }

    // "metal" means the GPU shares system memory, so there is no separate VRAM.
    static const char * device_kind() {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) continue;
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            const char * name = ggml_backend_dev_name(dev);
            if (name && (std::strstr(name, "Metal") || std::strstr(name, "MTL"))) return "metal";
            return type == GGML_BACKEND_DEVICE_TYPE_IGPU ? "unified" : "gpu";
        }
        return "cpu";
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
        result.device = device;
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
        result.devs.reserve(n * 2);
        for (size_t index = 0; index < n; ++index) {
            uint32_t count = counts[index];
            unsigned heat = 0;
            while (count && heat < 63) { ++heat; count >>= 1; }
            const size_t cell = cols > 0 ? index / size_t(cols) : 0;
            const uint8_t tier = cell < tiers.size() ? tiers[cell] : 3;
            append_hex(result.map, uint8_t((tier << 6) | heat));
            const int dev = cell < layer_devs.size() ? layer_devs[cell] : -1;
            append_hex(result.devs, dev >= 0 ? uint8_t(dev) : uint8_t(tier == 3 ? 0xff : 0xfe));
        }
        for (const auto & event : tier_events) {
            for (int tier = 0; tier < 4; ++tier) result.lookups[tier] += event[size_t(tier)];
        }
        for (const auto & event : dev_events) {
            result.device_lookups[0] += event[0];
            result.device_lookups[1] += event[1];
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

        // A mapped host tensor moves from disk to RAM the first time the layer
        // runs, so sample it again while the layer is in use.
        const ggml_tensor * weight = nullptr;
        {
            std::lock_guard<std::mutex> guard(mu);
            if (size_t(layer) < expert_tensors.size()) weight = expert_tensors[size_t(layer)];
        }
        uint8_t sampled = 255;
        if (weight && weight->buffer) {
            const char * name = ggml_backend_buffer_name(weight->buffer);
            if (name && std::strncmp(name, "CPU", 3) == 0 && std::strstr(name, "Mapped"))
                sampled = host_tier(weight, name);
        }

        std::lock_guard<std::mutex> lock(mu);
        if (layer >= rows || cols <= 0) return;
        if (sampled != 255 && size_t(layer) < tiers.size()) tiers[size_t(layer)] = sampled;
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
        std::array<uint32_t, 4> by_tier{};
        for (uint32_t index : selected) {
            const size_t cell = size_t(index) / size_t(cols);
            const uint8_t tier = cell < tiers.size() ? tiers[cell] : 3;
            ++by_tier[tier < 4 ? tier : 3];
        }
        latest_by_layer[size_t(layer)] = std::move(last_token);
        const int dev = size_t(layer) < layer_devs.size() ? layer_devs[size_t(layer)] : -1;
        std::array<uint32_t, 2> by_dev{};
        if (dev >= 0) by_dev[dev == 0 ? 0 : 1] = uint32_t(selected.size());
        events.emplace_back(++seq, std::move(selected));
        tier_events.push_back(by_tier);
        dev_events.push_back(by_dev);
        if (events.size() > 4096) {
            events.pop_front();
            tier_events.pop_front();
            dev_events.pop_front();
        }
    }

    std::mutex mu;
    int rows = 0;
    int cols = 0;
    uint64_t seq = 0;
    const char * device = "cpu";
    std::vector<uint32_t> counts;
    std::vector<uint8_t> tiers;
    std::vector<int> layer_devs;
    std::vector<const ggml_tensor *> expert_tensors;
    std::vector<std::vector<uint32_t>> latest_by_layer;
    std::deque<std::pair<uint64_t, std::vector<uint32_t>>> events;
    std::deque<std::array<uint32_t, 4>> tier_events;
    std::deque<std::array<uint32_t, 2>> dev_events;
};
