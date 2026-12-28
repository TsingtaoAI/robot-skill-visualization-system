#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Camera optical-axis depth, not distance from the dog's body or floor.
// Reject unreliable ROI statistics instead of promoting a few background pixels.
struct DepthQuality {
 bool valid=false;
 float meters=0, median=0, spread=0, valid_fraction=0, near_fraction=0;
 int samples=0, valid_samples=0;
 const char* reason="insufficient_depth";
};
inline DepthQuality torso_depth(const std::vector<float>& samples) {
 DepthQuality q;q.samples=int(samples.size());
 std::vector<float> valid;int near=0;
 for(float z:samples) {
  if(!std::isfinite(z))continue;
  if(z>=.05f&&z<.3f)++near;
  if(z>=.3f&&z<=8.f)valid.push_back(z);
 }
 q.valid_samples=int(valid.size());
 if(q.samples){q.valid_fraction=float(valid.size())/q.samples;q.near_fraction=float(near)/q.samples;}
 if(!valid.empty()){
  std::sort(valid.begin(),valid.end());q.median=valid[valid.size()/2];
  q.spread=valid[(valid.size()-1)*9/10]-valid[(valid.size()-1)/10];
 }
 // Near foreground must not be discarded and replaced with a distant wall.
 if(q.near_fraction>=.15f){q.reason="below_minimum_range";return q;}
 if(valid.size()<20||q.valid_fraction<.4f)return q;
 if(q.spread>std::max(.25f,.2f*q.median)){
  size_t left=0,best_left=0,best_right=0;
  const float width=std::max(.25f,.2f*q.median);
  for(size_t right=0;right<valid.size();++right){
   while(valid[right]-valid[left]>width)++left;
   if(right-left>best_right-best_left){best_left=left;best_right=right;}
  }
  const size_t count=best_right-best_left+1;
  // A sizable nearer group makes a dominant wall ambiguous: never select past it.
  if(count<.60f*valid.size()||count<.40f*q.samples||best_left>=.15f*valid.size()){
   q.reason="mixed_depth";return q;
  }
  q.valid=true;q.meters=valid[best_left+count/2];q.reason="dominant_foreground";return q;
 }
 q.valid=true;q.meters=q.median;q.reason="valid";return q;
}
