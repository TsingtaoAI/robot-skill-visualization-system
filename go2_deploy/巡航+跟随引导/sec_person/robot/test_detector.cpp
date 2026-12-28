// Image-only validation of the actual deployed inference adapter (no camera).
#include "detector.hpp"
int main(int argc,char**argv){try{
 if(argc!=3)return 2;
 cv::setNumThreads(1);Detector model(argv[1]);
 auto bgr=cv::imread(argv[2]);if(bgr.empty())return 3;
 cv::Mat rgb;cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
 auto ds=model.detect(rgb);std::cout<<"[";
 for(size_t i=0;i<ds.size();i++){
  auto d=ds[i];if(i)std::cout<<",";
  std::cout<<"{\"box\":["<<d.box.x<<","<<d.box.y<<","<<d.box.x+d.box.width<<","<<d.box.y+d.box.height<<"],\"confidence\":"<<d.score<<"}";
 }
 std::cout<<"]"<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
