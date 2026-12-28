#pragma once
#include "detector.hpp"

// Single-crop OSNet. Used only to recover a briefly occluded approved rear
// track; normal uninterrupted tracking does not require a similarity gate.
class Embedding {
 TrtLogger logger;
 std::unique_ptr<nvinfer1::IRuntime> runtime;
 std::unique_ptr<nvinfer1::ICudaEngine> engine;
 std::unique_ptr<nvinfer1::IExecutionContext> context;
 void* buffers[2]={nullptr,nullptr};
 int in=-1,out=-1;
 std::vector<float> input,output;
 static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
public:
 explicit Embedding(const std::string& path) {
  std::ifstream f(path,std::ios::binary);
  if(!f)throw std::runtime_error("OSNet engine missing");
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)),{});
  runtime.reset(nvinfer1::createInferRuntime(logger));
  if(!runtime)throw std::runtime_error("TensorRT runtime failed");
  engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
  if(!engine||engine->getNbBindings()!=2)throw std::runtime_error("Invalid OSNet bindings");
  for(int i=0;i<2;i++) {
   if(engine->getBindingDataType(i)!=nvinfer1::DataType::kFLOAT)throw std::runtime_error("OSNet expects float bindings");
   if(engine->bindingIsInput(i))in=i;else out=i;
  }
  context.reset(engine->createExecutionContext());
  if(!context||!context->setBindingDimensions(in,nvinfer1::Dims4(1,3,256,128)))throw std::runtime_error("Invalid OSNet input");
  auto shape=context->getBindingDimensions(out);
  if(shape.nbDims!=2||shape.d[0]!=1||shape.d[1]!=512)throw std::runtime_error("Invalid OSNet output");
  input.resize(3*256*128);output.resize(512);
  check(cudaMalloc(&buffers[in],input.size()*sizeof(float)));
  check(cudaMalloc(&buffers[out],output.size()*sizeof(float)));
 }
 ~Embedding(){for(auto p:buffers)if(p)cudaFree(p);}
 std::vector<float> extract(const cv::Mat& rgb,const cv::Rect& box) {
  cv::Mat crop;cv::resize(rgb(box),crop,cv::Size(128,256),0,0,cv::INTER_LINEAR);
  const float mean[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
  for(int y=0;y<256;y++)for(int x=0;x<128;x++)for(int c=0;c<3;c++)
   input[c*256*128+y*128+x]=(crop.at<cv::Vec3b>(y,x)[c]/255.f-mean[c])/sd[c];
  check(cudaMemcpy(buffers[in],input.data(),input.size()*4,cudaMemcpyHostToDevice));
  if(!context->executeV2(buffers))throw std::runtime_error("OSNet inference failed");
  check(cudaMemcpy(output.data(),buffers[out],output.size()*4,cudaMemcpyDeviceToHost));
  double norm=0;for(float f:output){if(!std::isfinite(f))throw std::runtime_error("Invalid appearance feature");norm+=f*f;}
  norm=std::sqrt(norm);if(norm<1e-8)throw std::runtime_error("Empty appearance feature");
  for(float& f:output)f/=norm;
  return output;
 }
};
