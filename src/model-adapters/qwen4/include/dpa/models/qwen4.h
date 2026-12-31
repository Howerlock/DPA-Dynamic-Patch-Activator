/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#pragma once
#include "dpa/core/bank.h"

namespace dpa::models::qwen4 {
using core::Hash;
using core::Key;
inline constexpr std::uint32_t adapter=1,heads=16,width=128,plane=heads*width;
inline constexpr std::size_t stride=core::key_bytes+2*width;
struct Identity {
    Hash model,tokenizer,ple;
    std::uint64_t fingerprint;
    std::uint32_t vocab,eos;
    core::Identity wire()const {
        return {model,tokenizer,ple,fingerprint,vocab,eos,adapter,heads,width};
    }
};
inline void validate_identity(const core::Identity& id){
    core::require(id.adapter==adapter && id.heads==heads && id.width==width &&
      id.vocab>0 && id.eos<id.vocab,"unsupported Qwen4 PLE identity");
}
inline void validate_key(const core::Identity& id,Key k){
    core::require(k[0]<heads&&k[1]<id.vocab&&k[2]<id.vocab&&k[3]<id.vocab&&
                  (k[2]!=id.eos||k[3]==id.eos),"invalid exact row key");
}
struct Context {std::uint32_t token,previous,older;};
// Stateless conversion. Caller controls causal history and commit/rollback.
template<class C>
inline Key address(const C& c,std::uint32_t head){return {head,c.token,c.previous,c.older};}
struct History {
    std::uint32_t previous,older,eos;
    static History start(std::uint32_t eos){return {eos,eos,eos};}
    Context advance(std::uint32_t token){
        Context c{token,previous,previous==eos?eos:older};
        older=previous;previous=token;return c;
    }
};
inline core::SnapshotPtr prepare(const std::filesystem::path& root,const Identity& id,
        const core::Registry& registry,std::span<const std::string> names,std::size_t budget){
    auto wire=id.wire();validate_identity(wire);
    return core::prepare(root,wire,registry,names,budget,validate_key);
}
template<class C>
inline std::size_t stage(const core::Snapshot& snapshot,std::span<const C> contexts,
        std::span<float> out,std::vector<std::int32_t>& columns,std::vector<std::uint64_t>& addressed){
    validate_identity(snapshot.identity);
    return snapshot.stage(contexts.size(),[&](std::size_t i,std::uint32_t h){return address(contexts[i],h);},
                          out,columns,addressed);
}
} // namespace dpa::models::qwen4
