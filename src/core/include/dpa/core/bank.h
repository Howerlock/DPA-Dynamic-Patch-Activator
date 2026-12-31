/* SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors */
/* SPDX-License-Identifier: MPL-2.0 */
#pragma once
// DPANB001 sparse BF16 storage and canonical FP32 composition.
// Extracted from the qualified native proof. No inference-engine dependency.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <openssl/sha.h>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace dpa::core {
using Byte=std::uint8_t;
using Bytes=std::vector<Byte>;
using Hash=std::array<Byte,32>;
using Key=std::array<std::uint32_t,4>;
constexpr std::size_t header=140, key_bytes=16;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
#if defined(__FAST_MATH__)
#error DPA canonical FP32 composition requires strict floating point
#endif
inline void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
inline std::uint64_t number(std::span<const Byte> b,std::size_t at,unsigned n){
    require(n<=8&&at<=b.size()&&n<=b.size()-at,"N-bank truncated integer");
    std::uint64_t v=0;for(unsigned i=0;i<n;++i)v|=std::uint64_t(b[at+i])<<(8*i);return v;
}
inline Hash sha(std::span<const Byte> b){
    Hash h{};require(SHA256(b.data(),b.size(),h.data())!=nullptr,"SHA256 failed");return h;
}
inline std::string hex(const Hash& h){
    constexpr char digits[]="0123456789abcdef";std::string s; s.reserve(64);
    for(auto x:h){s+=digits[x>>4];s+=digits[x&15];}return s;
}
inline Hash unhex(std::string_view s){
    require(s.size()==64,"invalid SHA length");Hash h{};
    auto nibble=[](char c)->unsigned{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("invalid SHA hex");};
    for(std::size_t i=0;i<h.size();++i)h[i]=Byte((nibble(s[2*i])<<4)|nibble(s[2*i+1]));return h;
}
inline void put(Bytes& b,std::uint64_t n,unsigned count){for(unsigned i=0;i<count;++i)b.push_back(Byte(n>>(8*i)));}
struct Identity {
    Hash model,tokenizer,ple;
    std::uint64_t fingerprint;
    std::uint32_t vocab,eos;
    std::uint32_t adapter,heads,width;
    bool operator==(const Identity&)const=default;
    std::size_t stride()const {
        require(width>0&&width<=(std::numeric_limits<std::size_t>::max()-key_bytes)/2,"invalid width");
        return key_bytes+2*std::size_t(width);
    }
    std::size_t plane()const {
        require(heads>0&&width>0&&heads<=std::numeric_limits<std::size_t>::max()/width,"invalid plane");
        return std::size_t(heads)*width;
    }
    Bytes prefix(std::uint64_t rows)const{
        Bytes b; b.reserve(header);
        for(char c:std::string_view("DPANB001"))b.push_back(Byte(c));
        put(b,adapter,4);
        for(const auto& h:{model,tokenizer,ple})b.insert(b.end(),h.begin(),h.end());
        put(b,fingerprint,8);put(b,vocab,4);put(b,eos,4);put(b,heads,4);put(b,width,4);put(b,rows,8);
        require(b.size()==header&&adapter>0&&vocab>0&&eos<vocab&&heads>0&&width>0,"invalid adapter identity");
        return b;
    }

};
inline Key key_at(std::span<const Byte> b,std::size_t row,std::size_t stride){
    const auto at=header+row*stride;Key k{};
    for(unsigned i=0;i<4;++i)k[i]=std::uint32_t(number(b,at+4*i,4));return k;
}
inline float value_at(std::span<const Byte> b,std::size_t row,std::size_t j,std::size_t stride){
    return std::bit_cast<float>(std::uint32_t(number(b,header+row*stride+16+2*j,2))<<16);
}
inline bool valid_name(std::string_view s){
    auto alnum=[](char c){return (c>='A'&&c<='Z')||(c>='a'&&c<='z')||(c>='0'&&c<='9');};
    return !s.empty()&&s.size()<=128&&alnum(s[0])&&s.find("..")==s.npos&&
      std::all_of(s.begin(),s.end(),[&](char c){return alnum(c)||c=='_'||c=='.'||c=='-';});
}
struct Fd {
    int fd=-1;explicit Fd(int n):fd(n){require(fd>=0,"N-bank open failed");}
    Fd(const Fd&)=delete;Fd& operator=(const Fd&)=delete;
    ~Fd(){if(fd>=0)::close(fd);}
};
inline Bytes read_bank(int dir,std::string_view name,std::size_t budget){
    require(valid_name(name),"invalid N-bank name");
    Fd f(::openat(dir,(std::string(name)+".dpa").c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC));
    struct stat s{};require(::fstat(f.fd,&s)==0&&S_ISREG(s.st_mode)&&s.st_size>=std::int64_t(header)&&
      std::uint64_t(s.st_size)<=budget,"N-bank file type/size/budget");
    Bytes b(std::size_t(s.st_size));
    std::size_t at=0;
    while(at<b.size()){
        const auto n=::read(f.fd,b.data()+at,std::min<std::size_t>(b.size()-at,1U<<20));
        if(n<0&&errno==EINTR)continue;
        require(n>0,"N-bank short read");at+=std::size_t(n);
    }
    Byte extra{};require(::read(f.fd,&extra,1)==0,"N-bank changed length");return b;
}
struct Bank {Hash id;Bytes raw;std::uint64_t rows;};
struct Entry {Key key;std::uint64_t bank,row;};
static_assert(sizeof(Entry)==32);
using Registry=std::map<std::string,std::string>;
struct Snapshot {
private:
    Snapshot()=default;
    template<class ValidateKey>
    friend std::shared_ptr<const Snapshot> prepare(const std::filesystem::path&,const Identity&,
        const Registry&,std::span<const std::string>,std::size_t,ValidateKey);
public:
    Snapshot(const Snapshot&)=delete;
    Snapshot& operator=(const Snapshot&)=delete;
    Identity identity;
    std::vector<Bank> banks;
    std::vector<Entry> index;
    std::string digest;
    // The full index is sorted by exact address then canonical bank content ID.
    // Geometry and opaque address construction are supplied by the model adapter.
    template<class AddressAt>
    std::size_t stage(std::size_t tokens,AddressAt address_at,std::span<float> out,
                      std::vector<std::int32_t>& columns,
                      std::vector<std::uint64_t>& addressed) const {
        const auto plane=identity.plane();const auto stride=identity.stride();
        const auto heads=identity.heads,width=identity.width;
        require(tokens<=out.size()/plane&&tokens<=std::size_t(INT32_MAX),"N-bank staging capacity");
        columns.clear();addressed.assign(banks.size(),0);std::size_t effective=0;
        for(std::size_t t=0;t<tokens;++t){float* dst=out.data()+columns.size()*plane;
            bool active=false;
            for(std::uint32_t h=0;h<heads;++h){
                const Key k=address_at(t,h);
                auto i=std::lower_bound(index.begin(),index.end(),k,[](const Entry& e,const Key& k){return e.key<k;});
                float* row=dst+std::size_t(h)*width;std::fill_n(row,width,0.F);
                for(;i!=index.end()&&i->key==k;++i){
                    ++addressed[i->bank];const auto& bank=banks[i->bank];
                    for(std::size_t j=0;j<width;++j)row[j]+=value_at(bank.raw,i->row,j,stride);
                }
                bool nz=false;
                for(std::size_t j=0;j<width;++j){
                    require(std::isfinite(row[j]),"N-bank FP32 overflow");
                    if(row[j]==0.F)row[j]=0.F;else nz=true;
                }
                effective+=nz;active|=nz;
            }
            if(active)columns.push_back(std::int32_t(t));
        }
        return effective;
    }
};
template<class ValidateKey>
inline std::shared_ptr<const Snapshot> prepare(const std::filesystem::path& root,const Identity& identity,
                const Registry& registry,std::span<const std::string> names,std::size_t budget,ValidateKey validate_key){
    const auto stride=identity.stride();const auto width=identity.width;
    (void)identity.prefix(0);(void)identity.plane();
    auto s=std::shared_ptr<Snapshot>(new Snapshot);s->identity=identity;
    Fd dir(::open(root.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC));
    std::set<std::string> chosen;std::set<Hash> hashes;
    std::size_t used=0,total=0;
    for(const auto& name:names){
        require(valid_name(name)&&chosen.insert(name).second,"invalid or duplicate bank name");
        const auto it=registry.find(name);require(it!=registry.end(),"unregistered bank name");
        auto expected=unhex(it->second);require(hashes.insert(expected).second,"duplicate bank content");
        auto b=read_bank(dir.fd,name,budget-used);
        require(sha(b)==expected,"bank SHA mismatch");
        auto n=number(b,header-8,8);auto prefix=identity.prefix(n);
        require(std::equal(prefix.begin(),prefix.end(),b.begin()),"incompatible bank identity");
        require((b.size()-header)%stride==0&&n==(b.size()-header)/stride,"bank row count/size mismatch");
        require(n<=std::numeric_limits<std::size_t>::max()-total,"bank count overflow");total+=std::size_t(n);
        used+=b.size();require(total<=(budget-used)/sizeof(Entry),"bank merged index budget");
        Key prev{};
        for(std::size_t r=0;r<n;++r){
            auto k=key_at(b,r,stride);validate_key(identity,k);require(r==0||prev<k,"unsorted or duplicate row");
            prev=k;
            for(std::size_t j=0;j<width;++j){float v=value_at(b,r,j,stride);require(std::isfinite(v)&&std::abs(v)<=16.F,"invalid BF16 delta");}
        }
        s->banks.push_back({expected,std::move(b),n});
    }
    std::sort(s->banks.begin(),s->banks.end(),[](auto& a,auto& b){return a.id<b.id;});
    s->index.reserve(total);
    for(std::size_t b=0;b<s->banks.size();++b)for(std::size_t r=0;r<s->banks[b].rows;++r)
        s->index.push_back({key_at(s->banks[b].raw,r,stride),b,r});
    std::sort(s->index.begin(),s->index.end(),[](auto& a,auto& b){return a.key!=b.key?a.key<b.key:a.bank<b.bank;});
    constexpr char policy[]="DPANB001/FP32-canonical-v1/alpha=1";
    Bytes id(reinterpret_cast<const Byte*>(policy),reinterpret_cast<const Byte*>(policy)+sizeof(policy));
    const auto prefix=identity.prefix(0);id.insert(id.end(),prefix.begin(),prefix.end());
    for(const auto& b:s->banks)id.insert(id.end(),b.id.begin(),b.id.end());
    s->digest=hex(sha(id));return s;
}
using SnapshotPtr=std::shared_ptr<const Snapshot>;
using Domain=Hash;
inline Domain domain_of(const SnapshotPtr& snapshot) {
    if(!snapshot||snapshot->banks.empty())return {};
    const auto d=unhex(snapshot->digest);
    require(d!=Domain{},"reserved base domain");
    return d;
}
} // namespace dpa::core
