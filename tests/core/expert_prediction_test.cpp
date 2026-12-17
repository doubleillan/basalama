#include "basalt/core/expert_prediction.hpp"
using namespace basalt::core;
constexpr ExpertTransferKey k{7, 42, 3, 1024};
static_assert(k.matches(7,42,3,1024));
static_assert(!k.matches(8,42,3,1024));   // stale round
static_assert(!k.matches(7,43,3,1024));   // same expert id, another layer
static_assert(!k.matches(7,42,4,1024));   // wrong router prediction
static_assert(!k.matches(7,42,3,1023));   // different representation
static_assert(!ExpertTransferKey{}.matches(0,-1,-1,0));
static_assert(expert_prediction_budget(2,8,16,4)==3);
static_assert(expert_prediction_budget(2,7,16,4)==1);
static_assert(expert_prediction_budget(1,0,16,4)==1);
static_assert(expert_prediction_budget(4,16,16,4)==4);
int main(){}
