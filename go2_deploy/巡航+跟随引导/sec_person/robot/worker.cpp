// Observation-only D435i + YOLO26 worker. stdin pulls, stdout bounded packets.
// No SDK sport client, ROS, motion command, or navigation state is linked.
#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <sys/file.h>
#include <sys/select.h>
#include <fcntl.h>
#include <unistd.h>
#include "detector.hpp"
#include "depth_quality.hpp"
#include "embedding.hpp"

using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
void word(uint32_t n){char b[4];for(int i=0;i<4;i++)b[i]=char((n>>(8*i))&255);std::cout.write(b,4);}
// Only during cold start, before publishing any observations. An interrupted
// live stream still exits to invalidate the tracking session and old approvals.
static void start_rgbd(rs2::pipeline& pipe, const rs2::config& cfg) {
 for(int attempt=0;attempt<2;++attempt) {
  auto profile=pipe.start(cfg);
  for(auto s:profile.get_device().query_sensors())
   if(s.supports(RS2_OPTION_FRAMES_QUEUE_SIZE))s.set_option(RS2_OPTION_FRAMES_QUEUE_SIZE,1);
  const auto until=Clock::now()+std::chrono::seconds(4);
  int pairs=0;
  while(pairs<15) {
   auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(until-Clock::now()).count();
   rs2::frameset frames;
   if(ms<=0 || !pipe.try_wait_for_frames(&frames,static_cast<unsigned>(std::min<int64_t>(ms,3000))))break;
   if(frames.get_color_frame() && frames.get_depth_frame())++pairs;
  }
  if(pairs==15)return;
  pipe.stop();
  if(!attempt)std::cerr<<"D435i warmup stalled; reopening RGB-D stream"<<std::endl;
 }
 throw std::runtime_error("D435i 启动后未收到完整彩色和深度帧");
}
int main(int argc,char**argv){try {
 if(argc!=4&&argc!=5)throw std::runtime_error("usage: worker ENGINE SERIAL LOCK [REID_ENGINE]");
 int lock=open(argv[3],O_CREAT|O_RDWR,0600);
 if(lock<0||flock(lock,LOCK_EX|LOCK_NB))throw std::runtime_error("D435i person worker already active");
 cv::setNumThreads(1);Detector detector(argv[1]);
 std::unique_ptr<Embedding> embedding;
 if(argc==5)embedding.reset(new Embedding(argv[4]));
 rs2::pipeline pipe;rs2::config cfg;cfg.enable_device(argv[2]);
 cfg.enable_stream(RS2_STREAM_COLOR,640,480,RS2_FORMAT_RGB8,30);
 cfg.enable_stream(RS2_STREAM_DEPTH,640,480,RS2_FORMAT_Z16,30);
 start_rgbd(pipe,cfg);
 rs2::align align(RS2_STREAM_COLOR);unsigned long long previous=0;
 while(true) {
  fd_set set;FD_ZERO(&set);FD_SET(0,&set);timeval tv{15,0};
  if(select(1,&set,nullptr,nullptr,&tv)<=0)break;
  std::string request;if(!std::getline(std::cin,request))break;
  if(request!="next")break;
  auto began=Clock::now();rs2::frameset frames,tmp;
  // Discard queued frames, then wait for a newly delivered pair for this request.
  for(int i=0;i<8&&pipe.poll_for_frames(&tmp);i++){}
  frames=pipe.wait_for_frames(3000);
  auto acquired=Clock::now();auto synced=align.process(frames).as<rs2::frameset>();
  auto c=synced.get_color_frame();auto d=synced.get_depth_frame();
  if(!c||!d||c.get_frame_number()<=previous)throw std::runtime_error("Camera frame not advancing");
  previous=c.get_frame_number();
  cv::Mat rgb(480,640,CV_8UC3,const_cast<void*>(c.get_data()),c.get_stride_in_bytes());
  auto detect_start=Clock::now();auto detections=detector.detect(rgb);double inference_ms=seconds(detect_start)*1000;
  auto intr=c.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
  std::ostringstream meta;meta<<std::setprecision(17);meta<<"{\"version\":1,\"width\":640,\"height\":480,\"source_frame\":"<<previous
   <<",\"request_monotonic\":"<<std::chrono::duration<double>(began.time_since_epoch()).count()
   <<",\"source_processing_ms\":"<<seconds(acquired)*1000<<",\"inference_ms\":"<<inference_ms<<",\"detections\":[";
  for(size_t i=0;i<detections.size();i++) {
   auto b=detections[i].box;std::vector<float> depths;
   // Keep invalid samples in the denominator: sparse wall pixels are not torso depth.
   for(int y=b.y+b.height/4;y<b.y+b.height*3/4;y+=3)for(int x=b.x+b.width/4;x<b.x+b.width*3/4;x+=3){
    depths.push_back(d.get_distance(x,y));
   }
   auto depth=torso_depth(depths);
   if(i)meta<<",";meta<<"{\"id\":"<<i<<",\"box\":["<<b.x<<","<<b.y<<","<<b.x+b.width<<","<<b.y+b.height
    <<"],\"confidence\":"<<detections[i].score<<",\"bearing_deg\":"<<atan((b.x+b.width/2.0-intr.ppx)/intr.fx)*180/3.141592653589793<<",\"distance_m\":";
   if(!depth.valid)meta<<"null";else meta<<depth.meters;
   meta<<",\"depth_quality\":{\"valid\":"<<(depth.valid?"true":"false")
       <<",\"reason\":\""<<depth.reason<<"\",\"samples\":"<<depth.samples
       <<",\"valid_samples\":"<<depth.valid_samples<<",\"valid_fraction\":"<<depth.valid_fraction
       <<",\"near_fraction\":"<<depth.near_fraction<<",\"spread_m\":"<<depth.spread
       <<",\"raw_median_m\":";
   if(depth.valid_samples)meta<<depth.median;else meta<<"null";
   meta<<"}";
   if(embedding&&i<6) {
    auto feature=embedding->extract(rgb,b);
    meta<<",\"embedding\":[";
    for(size_t j=0;j<feature.size();j++){if(j)meta<<",";meta<<feature[j];}
    meta<<"]";
   }
   meta<<"}";
  }
  meta<<"]}";std::string text=meta.str();cv::Mat bgr;cv::cvtColor(rgb,bgr,cv::COLOR_RGB2BGR);
  std::vector<unsigned char> jpeg;cv::imencode(".jpg",bgr,jpeg,{cv::IMWRITE_JPEG_QUALITY,75});
  word(text.size());word(jpeg.size());std::cout.write(text.data(),text.size());std::cout.write((char*)jpeg.data(),jpeg.size());std::cout.flush();
  if(!std::cout)break;
 }
 pipe.stop();return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
