#include "../src/hx_lookup.hpp"
#include "../src/sampler.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <numeric>
#include <cmath>
#include <iostream>

int main() {
  eng::HxLookup l;
  std::vector<uint32_t> v{11,12,13,14,15,16,17,18,19,20,11,12,13,14,15};
  l.append(v);
  assert(l.propose(15,4).empty());
  auto p = l.propose(16,4);
  assert(p.size()==4 && p[0]==17 && p[3]==20);
  l.feedback(0);
  for (int i=0;i<3;i++) assert(l.propose(16,4).empty());
  assert(l.propose(16,4).size()==4);
  l.clear(); assert(l.propose(16,4).empty());
  l.append(std::vector<uint32_t>(150000,17));
  assert(l.propose(17,7).size()==7);
  // Voting: two matches continue with 20, one with 30 -> 20 wins.
  setenv("HX_LOOKUP_VOTE","1",1);
  eng::HxLookup voter;
  voter.append(std::vector<uint32_t>{1,2,3,4,5,6,20,7, 1,2,3,4,5,6,30,9, 1,2,3,4,5,6,20,8, 1,2,3,4,5});
  auto w = voter.propose(6,2);
  assert(w.size()==2 && w[0]==20 && w[1]==8);
  voter.feedback(0); assert(voter.propose(6,2).empty());
  unsetenv("HX_LOOKUP_VOTE");
  std::mt19937_64 g(761);
  std::unordered_set<uint32_t> seen;
  for (size_t n: {1,15,16,17,31,32,63,128,255,200058,248320}) {
    std::vector<float> logits(n);
    for(int r=0;r<40;r++) {
      for(auto &x : logits) x = float(int(g()%1024)-512);
      if (r==0) logits[0]=NAN;
      if (r==1) logits[n-1]=NAN;
      if (r==2) std::fill(logits.begin(),logits.end(),-INFINITY);
      if (r==3) logits[n/2]=logits[n-1]=INFINITY;
      uint32_t expected=0;
      for (uint32_t j=1;j<n;++j) if(logits[j]>logits[expected]) expected=j;
      assert(eng::sample(logits,{},g,seen)==expected);
    }
  }
  std::vector<float> x(64,0); x[31]=x[32]=2;
  std::vector<uint32_t> ids(64); for (unsigned i=0;i<64;i++) ids[i]=63-i;
  assert(eng::sample_dist(x,ids,{},{}).items.front().first==31);
  eng::SampleParams sp; sp.presence=1;
  assert(eng::sample(x,sp,g,{31})==32);
  sp = {}; sp.temperature = 0.6f;
  for (uint32_t n : {2048,2049,2079,65536,200058,248320}) {
    std::vector<float> z(n);
    std::vector<uint32_t> map(n);
    std::iota(map.begin(),map.end(),0);
    std::shuffle(map.begin(),map.end(),g);
    for (auto &t : z) t = float(g()%1024)/512;
    for (bool mapped : {false,true}) {
      auto m = mapped ? std::span<const uint32_t>(map) : std::span<const uint32_t>{};
      std::vector<std::pair<float,uint32_t>> ref;
      for (uint32_t i=0;i<n;++i) ref.emplace_back(-z[i],mapped ? map[i] : i);
      std::sort(ref.begin(),ref.end());
      for (auto k : {1u,16u,20u,63u,256u,257u}) {
        sp.topK = k;
        auto d = eng::sample_dist(z,m,sp,{});
        assert(d.items.size()==k);
        for (unsigned i=0;i<k;++i) assert(d.items[i].first==ref[i].second);
      }
    }
  }
  std::cout << "OK: greedy ties, tails, NaNs, remapping, penalties, lookup, cooldown, top-k\n";
  std::vector<float> row(248320);
  for (auto &t : row) t = float(g()%2000000)/100000;
  sp.topK=20; sp.topP=0.95f;
  uint64_t hash=0;
  auto begin=std::chrono::steady_clock::now();
  for (int i=0;i<512;++i) {
    row[(i*269)%row.size()]=20.0f+float(i)/512;
    for (auto [id,prob] : eng::sample_dist(row,{},sp,{}).items)
      hash=hash*31+id+uint64_t(prob*1e12);
  }
  std::cout << "top20 hash=" << hash << " us/row="
            << std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/512 << '\n';
}
