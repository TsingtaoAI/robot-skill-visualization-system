cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
# Optional: only needed if you build against CUDA LibTorch
if(EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()
project(go2_deploy)

SET(CMAKE_CXX_STANDARD 17)
list(APPEND CMAKE_PREFIX_PATH "/opt/unitree_robotics/lib/cmake")
if(DEFINED ENV{HOME} AND EXISTS "$ENV{HOME}/unitree_robotics/lib/cmake")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{HOME}/unitree_robotics/lib/cmake")
endif()
find_package(unitree_sdk2 REQUIRED)
# LibTorch: default ~/libtorch, or pass -DCMAKE_PREFIX_PATH=/path/to/libtorch
if(DEFINED ENV{HOME} AND EXISTS "$ENV{HOME}/libtorch")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{HOME}/libtorch")
endif()
find_package(Torch REQUIRED)
include_directories(
    include 
    ${TORCH_INCLUDE_DIRS})

add_executable(go2_deploy 
src/main.cpp)

target_link_libraries(go2_deploy
    unitree_sdk2 
    yaml-cpp
    ${TORCH_LIBRARIES}
    )

add_executable(go2_mic_dump src/go2_mic_dump.cpp)
target_link_libraries(go2_mic_dump unitree_sdk2)

add_executable(go2_cam_dump src/go2_cam_dump.cpp)
target_link_libraries(go2_cam_dump unitree_sdk2)

# 仿真位姿 → JSON 行，供浏览器三维视图正向运动学显示。
add_executable(go2_pose_dump src/go2_pose_dump.cpp)
target_include_directories(go2_pose_dump PRIVATE "$ENV{HOME}/local/mujoco-3.2.7/include")
target_link_directories(go2_pose_dump PRIVATE "$ENV{HOME}/local/mujoco-3.2.7/lib")
target_link_libraries(go2_pose_dump unitree_sdk2 mujoco)
