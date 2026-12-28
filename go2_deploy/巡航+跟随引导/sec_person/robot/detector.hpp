#pragma once
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <iostream>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

// Only inference: no camera ownership, transport, or robot control dependencies.
struct Detection { cv::Rect box; float score; };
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
 int in=-1,out=-1; size_t output_count=0;
 std::vector<float> input,output;
 static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
public:
 explicit Detector(const std::string& path) {
  std::ifstream f(path,std::ios::binary);
  if(!f)throw std::runtime_error("YOLO26 engine missing");
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)),{});
  runtime.reset(nvinfer1::createInferRuntime(logger));
  engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
  if(!engine||engine->getNbBindings()!=2)throw std::runtime_error("Invalid engine bindings");
  for(int i=0;i<2;i++) {
   if(engine->getBindingDataType(i)!=nvinfer1::DataType::kFLOAT)throw std::runtime_error("Expected float32 bindings");
   if(engine->bindingIsInput(i))in=i;else out=i;
  }
  auto a=engine->getBindingDimensions(in),b=engine->getBindingDimensions(out);
  if(a.nbDims!=4||a.d[0]!=1||a.d[1]!=3||a.d[2]!=640||a.d[3]!=640||
     b.nbDims!=3||b.d[0]!=1||b.d[1]!=300||b.d[2]!=6)throw std::runtime_error("Unexpected YOLO26 shape");
  input.resize(3*640*640);output_count=1800;output.resize(output_count);
  context.reset(engine->createExecutionContext());
  if(!context)throw std::runtime_error("TensorRT context failed");
  check(cudaMalloc(&buffers[in],input.size()*sizeof(float)));
  check(cudaMalloc(&buffers[out],output.size()*sizeof(float)));
 }
 ~Detector(){for(auto b:buffers)if(b)cudaFree(b);}
 std::vector<Detection> detect(const cv::Mat& rgb) {
  if(rgb.cols!=640||rgb.rows!=480||rgb.type()!=CV_8UC3)throw std::runtime_error("Expected RGB 640x480");
  // Exact Ultralytics letterbox: 640x480 centered in 640x640, RGB CHW /255.
  std::fill(input.begin(),input.end(),114.f/255.f);
  for(int y=0;y<480;y++)for(int x=0;x<640;x++)for(int c=0;c<3;c++)
   input[c*640*640+(y+80)*640+x]=rgb.at<cv::Vec3b>(y,x)[c]/255.f;
  check(cudaMemcpy(buffers[in],input.data(),input.size()*4,cudaMemcpyHostToDevice));
  if(!context->executeV2(buffers))throw std::runtime_error("YOLO26 inference failed");
  check(cudaMemcpy(output.data(),buffers[out],output.size()*4,cudaMemcpyDeviceToHost));
  std::vector<Detection> result;
  for(int i=0;i<300;i++) {
   const float* p=&output[i*6];
   if(!std::isfinite(p[4])||p[4]<0.45f||std::lround(p[5])!=0)continue;
   if(!std::isfinite(p[0])||!std::isfinite(p[1])||!std::isfinite(p[2])||!std::isfinite(p[3]))continue;
   int x1=std::max(0,std::min(639,int(p[0]))),y1=std::max(0,std::min(479,int(p[1])-80));
   int x2=std::max(0,std::min(640,int(p[2]))),y2=std::max(0,std::min(480,int(p[3])-80));
   if(x2-x1<12||y2-y1<24)continue;
   result.push_back({cv::Rect(x1,y1,x2-x1,y2-y1),p[4]});
   if(result.size()==20)break;
  }
  return result;
 }
};
