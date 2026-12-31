/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
// ABI-specific bindings for the two checksum-pinned llama.cpp releases.
// The host owns HTTP, authentication, scheduling, cache policy and generation.
#pragma once
#include "llama-batch.h"
#include "server-http.h"
#include "server-slot-sched.h"
#include <fcntl.h>
#include <filesystem>
#include <openssl/sha.h>
#include <stdexcept>
#include <unistd.h>

namespace {
template <class T> T next_symbol(const char *name) {
    auto fn = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    need(fn != nullptr, "missing pinned host ABI");
    return fn;
}

void valid(bool ok) {
    if (!ok)
        throw std::invalid_argument("invalid or incompatible DPA bank selection");
}

struct Selection {
    std::unique_ptr<dpa_v1_handle, decltype(&dpa_v1_close)> handle{nullptr, dpa_v1_close};
    const float *rows = nullptr;
    size_t row_count = 0;
    std::string domain;
    Selection(const std::string &root, const std::set<std::string> &keys) {
        dpa_v1_qwen4 id{setting("DPA_MODEL_SHA"),
                        setting("DPA_TOKEN_SHA"),
                        setting("DPA_PLE_SHA"),
                        std::stoull(setting("DPA_LAYOUT")),
                        uint32_t(std::stoul(setting("DPA_VOCAB"))),
                        uint32_t(std::stoul(setting("DPA_EOS")))};
        std::vector<dpa_v1_bank> entries;
        for (auto &key : keys)
            entries.push_back({key.c_str(), key.c_str()});
        handle.reset(dpa_v1_open(root.c_str(), &id, entries.data(), entries.size(), 64u << 20));
        valid(bool(handle));
        rows = dpa_v1_rows(handle.get(), &row_count);
        domain = dpa_v1_domain(handle.get());
        valid(rows && row_count > 0 && domain.size() == 64);
    }
};
using Snapshot = std::shared_ptr<const Selection>;
struct Stage {
    std::string root = std::string(setting("DPA_STAGED")) + "/request-XXXXXX";
    Stage() { valid(mkdtemp(root.data())); }
    ~Stage() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};
struct File {
    int fd;
    ~File() {
        if (fd >= 0)
            close(fd);
    }
};
std::string copy_bank(const std::string &path, const std::string &dir, size_t &remaining) {
    File in{open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)};
    struct stat before{}, after{};
    valid(in.fd >= 0 && fstat(in.fd, &before) == 0 && S_ISREG(before.st_mode) && before.st_size >= 140 &&
          size_t(before.st_size) <= remaining);
    std::vector<unsigned char> bytes(before.st_size);
    for (size_t i = 0; i < bytes.size();) {
        auto n = read(in.fd, bytes.data() + i, bytes.size() - i);
        if (n < 0 && errno == EINTR)
            continue;
        valid(n > 0);
        i += size_t(n);
    }
    valid(!fstat(in.fd, &after) && after.st_size == before.st_size &&
          before.st_mtim.tv_sec == after.st_mtim.tv_sec && before.st_mtim.tv_nsec == after.st_mtim.tv_nsec);
    remaining -= bytes.size();
    unsigned char sha[SHA256_DIGEST_LENGTH];
    valid(SHA256(bytes.data(), bytes.size(), sha));
    const char *hex = "0123456789abcdef";
    std::string hash;
    for (auto c : sha) {
        hash += hex[c >> 4];
        hash += hex[c & 15];
    }
    const auto output = dir + "/" + hash + ".dpa";
    File out{open(output.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600)};
    valid(out.fd >= 0);
    for (size_t i = 0; i < bytes.size();) {
        auto n = write(out.fd, bytes.data() + i, bytes.size() - i);
        if (n < 0 && errno == EINTR)
            continue;
        valid(n > 0);
        i += size_t(n);
    }
    return hash;
}
struct Routing {
    Snapshot defaults;
    std::map<std::string, std::string> aliases;
    std::mutex lock;
    std::map<int, Snapshot> pending;
    // Only the native scheduler thread owns these maps. A released slot
    // retains a domain tag, never a live reference to its old bank rows.
    std::map<int, Snapshot> active;
    std::map<int, std::string> domains;
    std::map<const llama_token *, std::string> cached;
    void init() {
        need(dpa_v1_abi() == 1, "expected DPA ABI 1");
        std::istringstream input(std::getenv("DPA_DIGESTS"));
        std::set<std::string> keys;
        for (std::string key; input >> key;)
            keys.insert(key);
        defaults = std::make_shared<Selection>(setting("DPA_STAGED"), keys);
        need(defaults->domain == setting("DPA_DOMAIN"), "default selection changed");
        std::istringstream names(std::getenv("DPA_DEFAULT_NAMES"));
        for (std::string hash, name; names >> hash >> name;)
            aliases[name] = hash;
    }
    Snapshot select(const std::string &body) const {
        const auto request = common_json::parse(body);
        if (!request.contains("dpa_banks"))
            return defaults;
        const auto &names = request.at("dpa_banks");
        valid(names.is_array() && names.size() <= 20);
        Stage stage;
        std::set<std::string> keys;
        std::set<std::string> seen;
        size_t remaining = 64u << 20;
        for (size_t i = 0; i < names.size(); i++) {
            valid(names.at(i).is_string());
            auto name = names.at(i).get<std::string>();
            auto alnum = [](char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
            };
            valid(!name.empty() && name.size() <= 128 && alnum(name[0]) &&
                  name.find("..") == std::string::npos &&
                  std::all_of(name.begin(), name.end(),
                              [&](char c) { return alnum(c) || c == '_' || c == '.' || c == '-'; }));
            valid(seen.insert(name).second);
            auto pinned = aliases.find(name);
            if (pinned != aliases.end()) {
                auto &key = pinned->second;
                auto src = std::string(setting("DPA_STAGED")) + "/" + key + ".dpa";
                auto length = std::filesystem::file_size(src);
                valid(length <= remaining && keys.insert(key).second);
                remaining -= length;
                std::filesystem::create_hard_link(src, stage.root + "/" + key + ".dpa");
            } else {
                valid(*std::getenv("DPA_CATALOG"));
                auto source = std::string(setting("DPA_CATALOG")) + "/" + name + ".dpa";
                valid(keys.insert(copy_bank(source, stage.root, remaining)).second);
            }
        }
        return std::make_shared<Selection>(stage.root, keys);
    }
    Snapshot lookup(int id, bool take) {
        std::lock_guard<std::mutex> guard(lock);
        auto it = pending.find(id);
        if (it == pending.end())
            return defaults;
        auto snap = it->second;
        if (take)
            pending.erase(it);
        return snap;
    }
};
Routing &routing() {
    static Routing r;
    return r;
}
thread_local Snapshot submitting;
struct Scope {
    Snapshot previous = std::move(submitting);
    ~Scope() { submitting = std::move(previous); }
};
int slot_id(const void *slot) {
    // First member of server_slot in both pinned server-context.cpp files.
    int id;
    std::memcpy(&id, slot, sizeof id);
    need(id >= 0, "unexpected server slot ABI");
    return id;
}
} // namespace

#define DPA_POST                                                                                           \
    "_ZNK19server_http_context4postERKNSt7__cxx1112basic_stringIcSt11char_"                                \
    "traitsIcESaIcEEERKSt8functionIFSt10unique_ptrI15server_http_"                                         \
    "resSt14default_deleteISA_EERK15server_http_reqEE"
void server_http_context::post(const std::string &path, const handler_t &handler) const {
    static auto original =
        next_symbol<void (*)(const server_http_context *, const std::string &, const handler_t &)>(
            DPA_POST);
    static const std::set<std::string> endpoints = {
        "/completion",       "/completions",         "/v1/completions",
        "/chat/completions", "/v1/chat/completions", "/v1/responses",
        "/responses",        "/v1/messages",         "/infill"};
    if (!endpoints.count(path))
        return original(this, path, handler);
    original(this, path, [handler](const server_http_req &req) -> server_http_res_ptr {
        Scope scope;
        try {
            submitting = routing().select(req.body);
        } catch (const std::exception &) {
            auto res = std::make_unique<server_http_res>();
            res->status = 400;
            res->data =
                R"({"error":{"message":"Invalid JSON or incompatible dpa_banks selection","type":"invalid_request_error"}})";
            return res;
        }
        auto res = handler(req);
        if (res && submitting)
            res->headers["X-DPA-Domain"] = submitting->domain;
        return res;
    });
}
#define DPA_TASKS                                                                                          \
    "_ZN22server_response_reader10post_tasksEOSt6vectorI11server_taskSaIS1_"                               \
    "EERK19common_chat_sessionb"
extern "C" void dpa_tasks(void *, std::vector<server_task> &&, const common_chat_session &,
                          bool) asm(DPA_TASKS);
void dpa_tasks(void *self, std::vector<server_task> &&tasks, const common_chat_session &session,
               bool front) {
    static auto original = next_symbol<decltype(&dpa_tasks)>(DPA_TASKS);
    if (submitting) {
        auto &r = routing();
        std::lock_guard<std::mutex> guard(r.lock);
        for (auto &task : tasks) {
            r.pending[task.id] = submitting;
            for (auto &child : task.child_tasks)
                r.pending[child.id] = submitting;
        }
    }
    original(self, std::move(tasks), session, front);
}
#define DPA_PROCESS "_ZN19server_context_impl19process_single_taskEO11server_taskb"
extern "C" bool dpa_process(void *, server_task &&, bool) asm(DPA_PROCESS);
bool dpa_process(void *ctx, server_task &&task, bool yielding) {
    static auto original = next_symbol<decltype(&dpa_process)>(DPA_PROCESS);
    // Only consume a cancelled, queued selection on the scheduler thread,
    // never race a launch with an HTTP disconnect.
    if (task.type == SERVER_TASK_TYPE_CANCEL)
        routing().lookup(task.id_target, true);
    return original(ctx, std::move(task), yielding);
}
// Native validation errors can finish a queued task without a slot.
#define DPA_SEND "_ZN15server_response4sendEOSt10unique_ptrI18server_task_resultSt14default_deleteIS1_EE"
extern "C" void dpa_send(void *, std::unique_ptr<server_task_result> &&) asm(DPA_SEND);
void dpa_send(void *self, std::unique_ptr<server_task_result> &&result) {
    static auto original = next_symbol<decltype(&dpa_send)>(DPA_SEND);
    if (result && result->is_error())
        routing().lookup(result->id, true);
    original(self, std::move(result));
}
#define DPA_LAUNCH                                                                                         \
    "_ZN19server_context_impl21launch_slot_with_taskER11server_slotO11server_"                             \
    "task"
extern "C" bool dpa_launch(void *, void *, server_task &&) asm(DPA_LAUNCH);
bool dpa_launch(void *ctx, void *slot, server_task &&task) {
    static auto original = next_symbol<decltype(&dpa_launch)>(DPA_LAUNCH);
    static auto clear = next_symbol<void (*)(void *)>("_ZN11server_slot12prompt_clearEv");
    int id = slot_id(slot);
    auto &r = routing();
    auto owner = r.lookup(task.id, true);
    need(bool(owner), "missing request selection");
    if (r.domains[id] != owner->domain)
        clear(slot);
    r.domains[id] = owner->domain;
    r.active[id] = owner;
    if (std::getenv("DPA_TRACE"))
        std::fprintf(stderr, "DPA request: slot=%d domain %.16s\n", id, owner->domain.c_str());
    bool ok = original(ctx, slot, std::move(task));
    if (!ok)
        r.active.erase(id);
    return ok;
}
#define DPA_RELEASE "_ZN11server_slot7releaseEv"
extern "C" void dpa_release(void *) asm(DPA_RELEASE);
void dpa_release(void *slot) {
    static auto original = next_symbol<decltype(&dpa_release)>(DPA_RELEASE);
    int id = slot_id(slot);
    original(slot);
    routing().active.erase(id);
}

// RAM states move their token vector into the selected slot on restore. The
// allocation follows the move, independent of a prompt's token contents.
#define DPA_SAVE "_ZNK11server_slot11prompt_saveER19server_prompt_cache"
extern "C" bool dpa_save(const void *, server_prompt_cache &) asm(DPA_SAVE);
bool dpa_save(const void *slot, server_prompt_cache &cache) {
    static auto original = next_symbol<decltype(&dpa_save)>(DPA_SAVE);
    bool saved = original(slot, cache);
    auto &r = routing();
    decltype(r.cached) live;
    for (auto &state : cache.states) {
        const auto *p = state.prompt.tokens.get_tokens().data();
        if (saved && &state == &cache.states.back())
            live[p] = r.domains[slot_id(slot)];
        else if (r.cached.count(p))
            live[p] = r.cached.at(p);
    }
    r.cached.swap(live);
    return saved;
}
#if DPA_BUILD == 13815
#define DPA_LOAD_END "ii"
#define DPA_EXTRA , int32_t limit
#define DPA_PASS , limit
#else
#define DPA_LOAD_END "i"
#define DPA_EXTRA
#define DPA_PASS
#endif
#define DPA_LOAD                                                                                           \
    "_ZN19server_prompt_cache4loadER13server_promptRK13server_"                                            \
    "tokensRKSt6vectorI24common_adapter_lora_infoSaIS6_EEP13llama_"                                        \
    "contextSC_" DPA_LOAD_END
#define DPA_LOAD_PARAMS                                                                                    \
    server_prompt_cache *c, server_prompt &prompt, const server_tokens &tokens,                            \
        const std::vector<common_adapter_lora_info> &lora, llama_context *ctx, llama_context *draft,       \
        int32_t id DPA_EXTRA
extern "C" bool dpa_load(DPA_LOAD_PARAMS) asm(DPA_LOAD);
bool dpa_load(DPA_LOAD_PARAMS) {
    static auto original = next_symbol<decltype(&dpa_load)>(DPA_LOAD);
    auto &r = routing();
    auto before = prompt.tokens.get_tokens().data();
    bool ok = original(c, prompt, tokens, lora, ctx, draft, id DPA_PASS);
    auto after = prompt.tokens.get_tokens().data();
    if (!ok)
        r.domains.erase(id);
    else if (before != after) {
        r.domains[id] = r.cached.count(after) ? r.cached.at(after) : "";
        r.cached.erase(after);
    }
    return ok;
}
#if DPA_BUILD == 13815
server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> &slots,
                                                  const server_task &task, int id, int32_t have) const {
    using Fn = server_slot_donor (*)(const server_slot_sched *, const std::vector<server_slot_info> &,
                                     const server_task &, int, int32_t);
    static auto original =
        next_symbol<Fn>("_ZNK17server_slot_sched12select_donorERKSt6vectorI16server_slot_"
                        "infoSaIS1_EERK11server_taskii");
    auto donor = original(this, slots, task, id, have);
    auto &r = routing();
    if (donor.id_slot >= 0 && r.domains[donor.id_slot] != r.lookup(task.id, false)->domain)
        return {};
    return donor;
}
#endif
