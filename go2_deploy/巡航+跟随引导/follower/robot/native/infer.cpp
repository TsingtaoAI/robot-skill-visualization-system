// Observation-only local IPC: YOLO26 and OSNet on TensorRT. No robot SDK.
#include "embedding.hpp"
#include <cstdint>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

static bool read_all(void* dst, size_t n) {
 auto* p=static_cast<char*>(dst);
 while(n){ssize_t k=read(0,p,n);if(k<=0)return false;p+=k;n-=k;}return true;
}
static void send(const std::string& value) {
 uint32_t size=uint32_t(value.size());std::cout.write(reinterpret_cast<char*>(&size),4);
 std::cout.write(value.data(),value.size());std::cout.flush();
 if(!std::cout)throw std::runtime_error("IPC output closed");
}
int main(int argc,char** argv){try{
 const std::string mode=argc==5?argv[4]:"";
 bool external=mode=="--external-world";
 if(argc!=4&&(argc!=5||(mode!="--world"&&mode!="--rgbd"&&!external)))
  throw std::runtime_error("usage: infer YOLO_ENGINE OSNET_ENGINE LOCK [--world|--external-world|--rgbd]");
 int lock=open(argv[3],O_CREAT|O_RDWR,0600);
 if(lock<0||flock(lock,LOCK_EX|LOCK_NB))throw std::runtime_error("Front inference is in use by another task");
 cv::setNumThreads(1);
 std::unique_ptr<Detector> detector;
 if(!external)detector=std::make_unique<Detector>(argv[1],mode=="--world",mode=="--rgbd");
 Embedding embedding(argv[2]);
 cv::Mat warm(480,640,CV_8UC3,cv::Scalar(114,114,114));
 if(detector)detector->detect(warm);
 embedding.extract(warm,cv::Rect(50,50,100,200));send("{\"ready\":true}");
 while(true){
  uint32_t n;if(!read_all(&n,4))break;
  if(n!=640*480*3)throw std::runtime_error("Expected BGR 640x480");
  cv::Mat bgr(480,640,CV_8UC3),rgb;if(!read_all(bgr.data,n))break;
  cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
  auto a=std::chrono::steady_clock::now();
  std::vector<Detection> dets;
  if(external){
   uint32_t count=0;
   if(!read_all(&count,4)||count>300)throw std::runtime_error("Invalid external detections");
   for(uint32_t i=0;i<count;i++){
    float row[6];
    if(!read_all(row,sizeof(row)))throw std::runtime_error("Truncated external detections");
    int x1=static_cast<int>(row[0]),y1=static_cast<int>(row[1]),x2=static_cast<int>(row[2]),y2=static_cast<int>(row[3]);
    if(x1<0||y1<0||x2>640||y2>480||x1>=x2||y1>=y2)throw std::runtime_error("Invalid external box");
    dets.push_back({cv::Rect(x1,y1,x2-x1,y2-y1),row[4],static_cast<int>(row[5])});
   }
  }else dets=detector->detect(rgb);
  auto b=std::chrono::steady_clock::now();
  std::ostringstream out;out<<std::setprecision(8)<<"{\"detections\":[";
  for(size_t i=0;i<dets.size();i++){
   auto& d=dets[i];
   // Low-confidence boxes only enter geometric second-pass association.
   // Avoid extra ReID GPU work for those observations.
   auto feat=d.score>=.4f ? embedding.extract(rgb,d.box) : std::vector<float>(512,0.f);
   if(i)out<<",";
   out<<"{\"box\":["<<d.box.x<<","<<d.box.y<<","<<d.box.x+d.box.width<<","<<d.box.y+d.box.height
      <<"],\"confidence\":"<<d.score<<",\"class_id\":"<<d.class_id<<",\"embedding\":[";
   for(size_t j=0;j<feat.size();j++){if(j)out<<",";out<<feat[j];}out<<"]}";
  }
  auto c=std::chrono::steady_clock::now();
  out<<"],\"detector_ms\":"<<std::chrono::duration<double,std::milli>(b-a).count()
     <<",\"reid_ms\":"<<std::chrono::duration<double,std::milli>(c-b).count()<<"}";send(out.str());
 }
 close(lock);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
