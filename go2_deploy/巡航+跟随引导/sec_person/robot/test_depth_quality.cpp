#include "depth_quality.hpp"
#include <cassert>
#include <limits>
#include <string>
int main(){
 // A compact foreground ROI has an accurate axial distance despite a few outliers.
 std::vector<float> good(100,.65f);good[0]=3.f;good[1]=0;
 auto q=torso_depth(good);assert(q.valid&&std::abs(q.meters-.65f)<.001f);
 // The old median would report 2 m from 25 wall pixels after losing the close torso.
 std::vector<float> sparse(100,0);std::fill(sparse.begin(),sparse.begin()+25,2.f);
 q=torso_depth(sparse);assert(!q.valid&&q.median==2.f);
 // Close foreground values cannot be filtered away in favor of background.
 std::vector<float> near(100,2.f);std::fill(near.begin(),near.begin()+40,.2f);
 q=torso_depth(near);assert(!q.valid&&std::string(q.reason)=="below_minimum_range");
 std::vector<float> mixed(100,2.f);std::fill(mixed.begin(),mixed.begin()+40,.7f);
 q=torso_depth(mixed);assert(!q.valid&&std::string(q.reason)=="mixed_depth");
 q=torso_depth({0,-1,std::numeric_limits<float>::quiet_NaN(),9});assert(!q.valid);
 q=torso_depth({});assert(!q.valid);
 q=torso_depth(std::vector<float>(100,2.f));assert(q.valid&&q.meters==2.f);
 // Mostly torso with a minority of background pixels should remain usable.
 std::vector<float> dominant(100,5.f);std::fill(dominant.begin(),dominant.begin()+70,1.8f);
 q=torso_depth(dominant);assert(q.valid&&std::abs(q.meters-1.8f)<.001f);
 // A closer minority cannot be silently discarded in favor of a farther majority.
 std::vector<float> ambiguous(100,2.f);std::fill(ambiguous.begin(),ambiguous.begin()+30,.7f);
 q=torso_depth(ambiguous);assert(!q.valid);
 // No constant offset is applied to make the displayed distance look closer.
 q=torso_depth(std::vector<float>(100,3.9f));assert(q.valid&&q.meters==3.9f);
}
