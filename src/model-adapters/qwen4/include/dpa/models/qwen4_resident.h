/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#pragma once
// Resident row layout for the existing Qwen4 GPU embed kernel.
// Independent Core determines canonical multi-bank FP32 arithmetic.
// No CUDA, no engine type, no global bank, no state ownership.
#include "dpa/models/qwen4.h"
namespace dpa::models::qwen4 {
using ResidentContext=std::array<std::uint32_t,3>;
using ResidentHeads=std::array<std::uint32_t,heads>;
struct ResidentContextRows { ResidentContext context; ResidentHeads rows; };
class ResidentProjection {
    core::SnapshotPtr snapshot_;
    std::vector<ResidentContextRows> index_;
    std::vector<float> values_;
public:
    static constexpr std::size_t per_source_row=sizeof(ResidentContext)+sizeof(ResidentContextRows)+width*sizeof(float);
    explicit ResidentProjection(core::SnapshotPtr snapshot,std::size_t budget):snapshot_(std::move(snapshot)){
        core::require(bool(snapshot_),"missing immutable snapshot");
        validate_identity(snapshot_->identity);
        const auto n=snapshot_->index.size();
        // Conservative payload/index bound incl temporary contexts. Allocator overhead not included.
        const auto fixed=width*sizeof(float)+plane*sizeof(float)+sizeof(std::int32_t)+
                         snapshot_->banks.size()*sizeof(std::uint64_t);
        core::require(budget>=fixed&&n<=(budget-fixed)/per_source_row&&
                     n<std::numeric_limits<std::uint32_t>::max(),"resident projection budget");
        std::vector<ResidentContext> contexts;contexts.reserve(n);
        for(const auto& e:snapshot_->index){validate_key(snapshot_->identity,e.key);
            contexts.push_back({e.key[1],e.key[2],e.key[3]});}
        std::sort(contexts.begin(),contexts.end());
        contexts.erase(std::unique(contexts.begin(),contexts.end()),contexts.end());
        index_.reserve(contexts.size());values_.reserve((n+1)*width);
        values_.resize(width,0.F); // index 0 is exact zero, never an active row
        std::array<float,plane> row{};
        std::vector<std::int32_t> columns;std::vector<std::uint64_t> addressed;
        for(auto c:contexts){
            Context ctx{c[0],c[1],c[2]};
            const auto effective=qwen4::stage(*snapshot_,std::span<const Context>(&ctx,1),
                                                   row,columns,addressed);
            if(!effective)continue; // zero/cancelled bank sums don't consume device rows
            core::require(columns.size()==1&&columns[0]==0,"resident projection stage mismatch");
            ResidentContextRows entry{c,{}};std::size_t active=0;
            for(std::uint32_t h=0;h<heads;++h){
                auto first=row.begin()+h*width,last=first+width;
                if(std::all_of(first,last,[](float x){return x==0.F;}))continue;
                const auto idx=values_.size()/width;
                core::require(idx<=n&&idx<std::numeric_limits<std::uint32_t>::max(),"resident row index");
                entry.rows[h]=std::uint32_t(idx);values_.insert(values_.end(),first,last);++active;
            }
            core::require(active==effective,"resident effective row mismatch");
            index_.push_back(entry);
        }
    }
    ResidentProjection(const ResidentProjection&)=delete;
    ResidentProjection& operator=(const ResidentProjection&)=delete;
    const core::Snapshot& snapshot()const noexcept{return *snapshot_;}
    core::Domain domain()const{return core::domain_of(snapshot_);}
    const std::vector<float>& values()const noexcept{return values_;}
    std::size_t contexts()const noexcept{return index_.size();}
    void copy_index(std::span<std::uint32_t> out)const{
        core::require(out.size()==index_.size()*(3+heads),"resident index capacity");
        for(const auto& e:index_){
            std::copy(e.context.begin(),e.context.end(),out.begin());
            std::copy(e.rows.begin(),e.rows.end(),out.begin()+3);
            out=out.subspan(3+heads);
        }
    }
    std::size_t rows()const noexcept{return values_.size()/width-1;}
    std::size_t stage(History history,std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> out)const{
        auto const& id=snapshot_->identity;
        core::require(history.eos==id.eos&&history.previous<id.vocab&&history.older<id.vocab&&
           tokens.size()<=std::numeric_limits<std::size_t>::max()/heads&&out.size()==tokens.size()*heads,
           "resident stage history/geometry");
        std::size_t hits=0;const ResidentHeads zero{};
        for(std::size_t i=0;i<tokens.size();++i){
            core::require(tokens[i]<id.vocab,"resident invalid token");
            const auto c=history.advance(tokens[i]);const ResidentContext key{c.token,c.previous,c.older};
            const auto it=std::lower_bound(index_.begin(),index_.end(),key,
                [](const ResidentContextRows& x,const ResidentContext& k){return x.context<k;});
            auto const& h=it!=index_.end()&&it->context==key?it->rows:zero;
            std::copy(h.begin(),h.end(),out.begin()+i*heads);
            hits+=std::count_if(h.begin(),h.end(),[](auto x){return x!=0;});
        }
        return hits;
    }
};
} // namespace dpa::models::qwen4
