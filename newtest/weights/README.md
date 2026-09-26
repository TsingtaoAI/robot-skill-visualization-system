# 权重说明
#
# go2_multivel/
#   cfgs.pkl + model_5000.pt
#   来源：change/logs/go2-multivel_morestable/
#   用途：导航页默认完整链路（官方 Lidar 建图 + A* + 近距排斥）
#
# go2_wtw/model_5000.pt
#   来源：LeggedGym-Ex/logs/go2_wtw/Jul04_10-58-01_wtw_genesis/model_5000.pt
#   用途：./newtest/run.sh play（官方对齐 go2_wtw Viser play）
#   同步副本：vendor/LeggedGym-Ex/logs/go2_wtw/Jul04_10-58-01_wtw_genesis/model_5000.pt
#
# skills/*.pt
#   来源：genesis/examples/locomotion combo 所用模型
#   handstand / spring_jump / backflip_single / backflip_double / legstand_cycle
