// Inference only: bounded JPEG input, existing YOLO engine, no camera/SDK/ROS.
#include "detector.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <sys/file.h>
#include <sys/select.h>
#include <unistd.h>

using Clock=std::chrono::steady_clock;
static volatile std::sig_atomic_t stopped=0;
static constexpr uint32_t MAX_JPEG=1000000;
static void stop(int){stopped=1;}
static double seconds(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
static bool transfer(int fd,unsigned char* data,size_t size,bool output,double timeout){
 auto deadline=Clock::now()+std::chrono::milliseconds(int(timeout*1000));size_t done=0;
 while(done<size&&!stopped){
  double left=std::chrono::duration<double>(deadline-Clock::now()).count();if(left<=0)throw std::runtime_error("image worker I/O timeout");
  fd_set set;FD_ZERO(&set);FD_SET(fd,&set);timeval tv{long(left),long((left-long(left))*1000000)};
  int ready=select(fd+1,output?nullptr:&set,output?&set:nullptr,nullptr,&tv);
  if(ready<0){if(errno==EINTR)continue;throw std::runtime_error("image worker select failed");}
  if(!ready)throw std::runtime_error("image worker I/O timeout");
  ssize_t n=output?write(fd,data+done,size-done):read(fd,data+done,size-done);
  if(n<0){if(errno==EINTR||errno==EAGAIN)continue;throw std::runtime_error("image worker pipe failed");}
  if(!n){if(!output&&!done)return false;throw std::runtime_error("image worker truncated input");}
  done+=size_t(n);
 }
 return done==size;
}
static uint32_t word(const unsigned char* p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
static void append_word(std::vector<unsigned char>& out,uint32_t value){for(int i=0;i<4;i++)out.push_back((value>>(8*i))&255);}
static void check_jpeg_size(const std::vector<unsigned char>& bytes){
 if(bytes.size()<100||bytes[0]!=255||bytes[1]!=216||bytes[bytes.size()-2]!=255||bytes.back()!=217)throw std::runtime_error("invalid JPEG");
 size_t at=2;
 while(at+4<=bytes.size()){
  if(bytes[at++]!=255)break;
  while(at<bytes.size()&&bytes[at]==255)at++;
  if(at>=bytes.size())break;unsigned char marker=bytes[at++];
  if(marker==1||(marker>=208&&marker<=217))continue;
  if(marker==218||at+2>bytes.size())break;
  size_t length=(size_t(bytes[at])<<8)|bytes[at+1];
  if(length<2||length>bytes.size()-at)break;
  if(marker>=192&&marker<=207&&marker!=196&&marker!=200&&marker!=204){
   if(length<8)break;
   int h=(int(bytes[at+3])<<8)|bytes[at+4],w=(int(bytes[at+5])<<8)|bytes[at+6];
   if(w<160||w>1920||h<120||h>1080||(bytes[at+7]!=1&&bytes[at+7]!=3))throw std::runtime_error("unsupported JPEG dimensions");
   return;
  }
  at+=length;
 }
 throw std::runtime_error("JPEG dimensions missing");
}
int main(int argc,char** argv){try{
 if(argc!=3)throw std::runtime_error("usage: image_worker ENGINE LOCK");
 for(int sig:{SIGTERM,SIGINT,SIGHUP})std::signal(sig,stop);
 std::signal(SIGPIPE,SIG_IGN);
 int lock=open(argv[2],O_CREAT|O_RDWR,0600);
 if(lock<0||flock(lock,LOCK_EX|LOCK_NB))throw std::runtime_error("front inference already active");
 if(fcntl(1,F_SETFL,fcntl(1,F_GETFL)|O_NONBLOCK)<0)throw std::runtime_error("stdout setup failed");
 cv::setNumThreads(1);Detector detector(argv[1]);
 cv::Mat warm(480,640,CV_8UC3,cv::Scalar(114,114,114));
 detector.detect(warm);detector.detect(warm);
 unsigned char ready[4]={'R','2','6','\n'};if(!transfer(1,ready,4,true,1))return 0;
 uint32_t previous=0;auto started=Clock::now();
 while(!stopped&&seconds(started)<1200){
  unsigned char header[8];if(!transfer(0,header,8,false,15))break;
  uint32_t request=word(header),length=word(header+4);
  if(request<=previous||length<100||length>MAX_JPEG)throw std::runtime_error("invalid image request");
  std::vector<unsigned char> input(length);if(!transfer(0,input.data(),input.size(),false,2))break;
  previous=request;auto began=Clock::now();check_jpeg_size(input);
  auto source=cv::imdecode(input,cv::IMREAD_COLOR|cv::IMREAD_IGNORE_ORIENTATION);
  if(source.empty()||source.cols<160||source.cols>1920||source.rows<120||source.rows>1080)throw std::runtime_error("JPEG decoding failed");
  double ratio=std::min(640.0/source.cols,480.0/source.rows);
  int w=std::max(1,std::min(640,int(std::lround(source.cols*ratio))));
  int h=std::max(1,std::min(480,int(std::lround(source.rows*ratio))));
  cv::Mat resized,bgr(480,640,CV_8UC3,cv::Scalar(114,114,114)),rgb;
  cv::resize(source,resized,cv::Size(w,h),0,0,cv::INTER_AREA);
  resized.copyTo(bgr(cv::Rect((640-w)/2,(480-h)/2,w,h)));cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
  auto detect_start=Clock::now();auto detections=detector.detect(rgb);double inference_ms=seconds(detect_start)*1000;
  std::vector<unsigned char> jpeg;if(!cv::imencode(".jpg",bgr,jpeg,{cv::IMWRITE_JPEG_QUALITY,75})||jpeg.size()>MAX_JPEG)throw std::runtime_error("JPEG encoding failed");
  std::ostringstream meta;meta<<"{\"version\":1,\"width\":640,\"height\":480,\"request_id\":"<<request<<",\"source_frame\":"<<request
   <<",\"source\":\"front_native\",\"depth_available\":false,\"bearing_calibrated\":false,\"geometry\":\"letterbox_640x480\",\"source_processing_ms\":"<<seconds(began)*1000
   <<",\"inference_ms\":"<<inference_ms<<",\"detections\":[";
  for(size_t i=0;i<detections.size();i++){
   const auto& d=detections[i];if(i)meta<<",";
   meta<<"{\"id\":"<<i<<",\"box\":["<<d.box.x<<","<<d.box.y<<","<<d.box.x+d.box.width<<","<<d.box.y+d.box.height
    <<"],\"confidence\":"<<d.score<<",\"bearing_deg\":0,\"distance_m\":null}";
  }
  meta<<"]}";std::string text=meta.str();if(text.size()>32768)throw std::runtime_error("metadata too large");
  std::vector<unsigned char> output;output.reserve(8+text.size()+jpeg.size());append_word(output,text.size());append_word(output,jpeg.size());
  output.insert(output.end(),text.begin(),text.end());output.insert(output.end(),jpeg.begin(),jpeg.end());
  if(!transfer(1,output.data(),output.size(),true,1))break;
 }
 close(lock);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
