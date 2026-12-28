// On-demand aligned RGB-D transport only. No detector, ROS or motion SDK.
#include <librealsense2/rs.hpp>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/select.h>
using Clock=std::chrono::steady_clock;
static void word(uint32_t n){char b[4];for(int i=0;i<4;i++)b[i]=char(n>>(8*i));std::cout.write(b,4);}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::runtime_error("usage: rgbd_capture SERIAL CAMERA_LOCK");
 int lock=open(argv[2],O_CREAT|O_RDWR,0600);
 if(lock<0||flock(lock,LOCK_EX|LOCK_NB))throw std::runtime_error("D435i is owned by another task");
 rs2::pipeline pipe;rs2::config cfg;cfg.enable_device(argv[1]);
 cfg.enable_stream(RS2_STREAM_COLOR,640,480,RS2_FORMAT_BGR8,30);
 cfg.enable_stream(RS2_STREAM_DEPTH,640,480,RS2_FORMAT_Z16,30);
 auto profile=pipe.start(cfg);
 for(auto s:profile.get_device().query_sensors())if(s.supports(RS2_OPTION_FRAMES_QUEUE_SIZE))s.set_option(RS2_OPTION_FRAMES_QUEUE_SIZE,1);
 rs2::align align(RS2_STREAM_COLOR);
 for(int i=0;i<15;i++)pipe.wait_for_frames(3000);
 while(true){
  fd_set set;FD_ZERO(&set);FD_SET(0,&set);timeval tv{15,0};
  if(select(1,&set,nullptr,nullptr,&tv)<=0)break;
  std::string command;if(!std::getline(std::cin,command)||command!="next")break;
  rs2::frameset frames,tmp;for(int i=0;i<8&&pipe.poll_for_frames(&tmp);i++){}
  frames=pipe.wait_for_frames(3000);
  double received=std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
  auto pair=align.process(frames).as<rs2::frameset>();auto c=pair.get_color_frame();auto d=pair.get_depth_frame();
  if(!c||!d)throw std::runtime_error("Missing aligned frame");
  auto intr=c.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
  std::ostringstream meta;meta<<std::setprecision(17);
  meta<<"{\"version\":1,\"sequence\":"<<c.get_frame_number()<<",\"capture_monotonic\":"<<received
      <<",\"timestamp_basis\":\"fresh_pair_receipt\",\"depth_scale\":"<<d.get_units()
      <<",\"width\":640,\"height\":480,\"fx\":"<<intr.fx<<",\"fy\":"<<intr.fy
      <<",\"cx\":"<<intr.ppx<<",\"cy\":"<<intr.ppy<<",\"distortion\":"<<int(intr.model)<<",\"coeffs\":[";
  for(int i=0;i<5;i++){if(i)meta<<",";meta<<intr.coeffs[i];}meta<<"]}";
  auto text=meta.str();word(text.size());word(640*480*3);word(640*480*2);std::cout.write(text.data(),text.size());
  for(int y=0;y<480;y++)std::cout.write(static_cast<const char*>(c.get_data())+y*c.get_stride_in_bytes(),640*3);
  for(int y=0;y<480;y++)std::cout.write(static_cast<const char*>(d.get_data())+y*d.get_stride_in_bytes(),640*2);
  std::cout.flush();if(!std::cout)break;
 }
 pipe.stop();close(lock);return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
