// SPDX-License-Identifier: Apache-2.0
#include "route.h"
#include <array>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
int main(){
    std::mt19937 rng(41);
    for(uint32_t bs:{16U,20U,24U,28U,32U}){
        for(int repeat=0;repeat<1000;++repeat){
            std::array<uint32_t,32> order{},seen{};
            std::iota(order.begin(),order.end(),0);
            std::shuffle(order.begin(),order.begin()+bs,rng);
            uint32_t pairs=0;
            for(uint32_t t=0;t<16;t++){
                ++seen[order[t]];
                auto second=stage_route::SecondRank(bs,t);
                if(second<bs){
                    assert(t>=32-bs && second>=16 && second==31-t);
                    ++seen[order[second]];
                    ++pairs;
                }
            }
            assert(pairs==bs-16);
            for(uint32_t i=0;i<bs;i++)assert(seen[i]==1);
        }
    }
    std::cout<<"PASS 5000 permuted batches and exact row coverage\n";
}
