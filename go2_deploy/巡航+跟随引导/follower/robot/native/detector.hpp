#pragma once
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

// Only inference: no camera ownership, transport, or robot control dependencies.
struct Detection { cv::Rect box; float score; int class_id=0; };
class TrtLogger : public nvinfer1::ILogger {
public:
 void log(Severity s,const char* m) noexcept override {
  if(s<=Severity::kWARNING) std::cerr << "TensorRT: " << m << std::endl;
 }
};
class Detector {
 TrtLogger logger;
 std::unique_ptr<nvinfer1::IRuntime> runtime;
 std::unique_ptr<nvinfer1::ICudaEngine> engine;
 std::unique_ptr<nvinfer1::IExecutionContext> context;
 void* buffers[2]={nullptr,nullptr};
 int in=-1,out=-1; int input_height;
 bool world, track_chairs;
 std::vector<float> input,output;
 static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
 std::vector<Detection> decode_world() const {
  constexpr int anchors=6300;
  std::vector<Detection> result;
  for(int cls=0;cls<2;cls++) {
   std::vector<cv::Rect> boxes;
   std::vector<float> scores;
   for(int i=0;i<anchors;i++) {
    float score=output[(4+cls)*anchors+i];
    if(!std::isfinite(score)||score<.4f||score<output[(5-cls)*anchors+i])continue;
    float x=output[i],y=output[anchors+i],w=output[2*anchors+i],h=output[3*anchors+i];
    if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(w)||!std::isfinite(h))continue;
    int left=std::clamp(int(x-w/2),0,640),right=std::clamp(int(x+w/2),0,640);
    int top=std::clamp(int(y-h/2),0,480),bottom=std::clamp(int(y+h/2),0,480);
    if(left>=right||top>=bottom)continue;
    boxes.emplace_back(left,top,right-left,bottom-top);scores.push_back(score);
   }
   std::vector<int> kept;
   cv::dnn::NMSBoxes(boxes,scores,.4f,.7f,kept);
   for(int index:kept)result.push_back({boxes[index],scores[index],cls});
  }
  return result;
 }
public:
 explicit Detector(const std::string& path,bool use_world=false,bool include_chairs=false)
  : input_height(use_world?480:640),world(use_world),track_chairs(include_chairs) {
  std::ifstream f(path,std::ios::binary);
  if(!f)throw std::runtime_error("Detector engine missing");
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)),{});
  runtime.reset(nvinfer1::createInferRuntime(logger));
  engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
  if(!engine||engine->getNbBindings()!=2)throw std::runtime_error("Invalid engine bindings");
  for(int i=0;i<2;i++) {
   if(engine->getBindingDataType(i)!=nvinfer1::DataType::kFLOAT)throw std::runtime_error("Expected float32 bindings");
   if(engine->bindingIsInput(i))in=i;else out=i;
  }
  auto a=engine->getBindingDimensions(in),b=engine->getBindingDimensions(out);
  if(a.nbDims!=4||a.d[0]!=1||a.d[1]!=3||a.d[2]!=input_height||a.d[3]!=640||
     b.nbDims!=3||b.d[0]!=1||b.d[1]!=(world?6:300)||b.d[2]!=(world?6300:6))
   throw std::runtime_error("Unexpected detector shape");
  input.resize(3*640*input_height);output.resize(b.d[1]*b.d[2]);
  context.reset(engine->createExecutionContext());
  if(!context)throw std::runtime_error("TensorRT context failed");
  check(cudaMalloc(&buffers[in],input.size()*sizeof(float)));
  check(cudaMalloc(&buffers[out],output.size()*sizeof(float)));
 }
 ~Detector(){for(auto b:buffers)if(b)cudaFree(b);}
 std::vector<Detection> detect(const cv::Mat& rgb) {
  if(rgb.cols!=640||rgb.rows!=480||rgb.type()!=CV_8UC3)throw std::runtime_error("Expected RGB 640x480");
  int padding=(input_height-480)/2;
  std::fill(input.begin(),input.end(),114.f/255.f);
  for(int y=0;y<480;y++)for(int x=0;x<640;x++)for(int c=0;c<3;c++)
   input[c*640*input_height+(y+padding)*640+x]=rgb.at<cv::Vec3b>(y,x)[c]/255.f;
  check(cudaMemcpy(buffers[in],input.data(),input.size()*4,cudaMemcpyHostToDevice));
  if(!context->executeV2(buffers))throw std::runtime_error("Detector inference failed");
  check(cudaMemcpy(output.data(),buffers[out],output.size()*4,cudaMemcpyDeviceToHost));
  if(world)return decode_world();
  std::vector<Detection> result;
  for(int i=0;i<300;i++) {
   const float* p=&output[i*6];
   // Keep weaker person observations for BoT-SORT's second association pass.
   // They cannot create tracks; births still require confidence >= .5.
   if(!std::isfinite(p[4])||p[4]<0.2f||!std::isfinite(p[5]))continue;
   // Map COCO person/chair to the same two labels as the World detector.
   const int cls=std::lround(p[5]);
   if(cls!=0 && !(track_chairs && cls==56 && p[4]>=.4f))continue;
   if(!std::isfinite(p[0])||!std::isfinite(p[1])||!std::isfinite(p[2])||!std::isfinite(p[3]))continue;
   int x1=std::max(0,std::min(639,int(p[0]))),y1=std::max(0,std::min(479,int(p[1])-80));
   int x2=std::max(0,std::min(640,int(p[2]))),y2=std::max(0,std::min(480,int(p[3])-80));
   if(x2-x1<12||y2-y1<24)continue;
   result.push_back({cv::Rect(x1,y1,x2-x1,y2-y1),p[4],cls==56 ? 1 : 0});
   if(result.size()==20)break;
  }
  return result;
 }
};
