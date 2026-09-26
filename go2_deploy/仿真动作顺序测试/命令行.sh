# 仿真动作顺序测试 — 命令行
#
# 终端 A：仿真入口（先开，MuJoCo 窗口焦点开机到 Ctrl）
cd /home/dell/genesis/go2_deploy
bash run_sim.sh agent
# Enter → Q+Z Sit → Q+X Stand → Q+C Ctrl
# 相机已改为自动跟随 base_link；Esc 可切回自由相机

# 终端 B：一次入队、按顺序执行全部动作
cd /home/dell/genesis/go2_deploy
bash 仿真动作顺序测试/run_all.sh

# 若要等上一条完成再发下一条：
# bash 仿真动作顺序测试/run_all.sh --wait

# ---------- 也可逐步手动发（等上一条结束再发下一条更稳）----------
cd /home/dell/genesis/go2_deploy

# 1 直行 3 米
bash scripts/send_agent_cmd.sh '{"id":"seq_01_forward3","skill":"trot","dx":3.0,"vx":0.4}'

# 2 后退 1 米
bash scripts/send_agent_cmd.sh '{"id":"seq_02_back","skill":"trot","dx":1.0,"vx":-0.4}'

# 3 左移
bash scripts/send_agent_cmd.sh '{"id":"seq_03_left","skill":"trot","vy":0.35,"duration_s":2.5}'

# 4 右移
bash scripts/send_agent_cmd.sh '{"id":"seq_04_right","skill":"trot","vy":-0.35,"duration_s":2.5}'

# 5 绕圈（边走边转一整圈）
bash scripts/send_agent_cmd.sh '{"id":"seq_05_circle","skill":"wtw","vx":0.35,"wz":0.6,"yaw_deg":360}'

# 6 原地自转一圈
bash scripts/send_agent_cmd.sh '{"id":"seq_06_spin360","skill":"wtw","wz":0.85,"yaw_deg":360}'

# 7 右转 90 度
bash scripts/send_agent_cmd.sh '{"id":"seq_07_right90","skill":"wtw","wz":-0.85,"yaw_deg":-90}'

# 8 左转 180 度
bash scripts/send_agent_cmd.sh '{"id":"seq_08_left180","skill":"wtw","wz":0.85,"yaw_deg":180}'

# 9 往前跳
bash scripts/send_agent_cmd.sh '{"id":"seq_09_jump_fwd","skill":"walk_jump","vx":0.4,"duration_s":2.0}'

# 10 原地跳
bash scripts/send_agent_cmd.sh '{"id":"seq_10_hop","skill":"hop","duration_s":3.0}'

# 11 立定跳远
bash scripts/send_agent_cmd.sh '{"id":"seq_11_spring","skill":"spring_jump"}'

# 12 点头
bash scripts/send_agent_cmd.sh '{"id":"seq_12_nod","skill":"wtw","nod":true,"nod_count":2}'

# 13 抬头
bash scripts/send_agent_cmd.sh '{"id":"seq_13_look_up","skill":"wtw","pitch":-0.3,"duration_s":2.0}'

# 14 低头
bash scripts/send_agent_cmd.sh '{"id":"seq_14_look_down","skill":"wtw","pitch":0.3,"duration_s":2.0}'

# 15 奔跑
bash scripts/send_agent_cmd.sh '{"id":"seq_15_run","skill":"run_250","duration_s":2.0,"vx":1.2}'

# 16 扭屁股（固定节奏 5 段）
bash scripts/send_agent_cmd.sh '{"id":"seq_16a_twist","skill":"ts","vx":0,"wz":0.6,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_16b_twist","skill":"ts","vx":0,"wz":-0.6,"duration_s":0.8}'
bash scripts/send_agent_cmd.sh '{"id":"seq_16c_twist","skill":"ts","vx":0,"wz":0.6,"duration_s":0.8}'
bash scripts/send_agent_cmd.sh '{"id":"seq_16d_twist","skill":"ts","vx":0,"wz":-0.6,"duration_s":0.8}'
bash scripts/send_agent_cmd.sh '{"id":"seq_16e_twist","skill":"ts","vx":0,"wz":0.6,"duration_s":0.4}'

# 17 走正弦（16 段，vy = 0.22 * sin）
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_00","skill":"trot","vx":0.35,"vy":0.0,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_01","skill":"trot","vx":0.35,"vy":0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_02","skill":"trot","vx":0.35,"vy":0.22,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_03","skill":"trot","vx":0.35,"vy":0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_04","skill":"trot","vx":0.35,"vy":0.0,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_05","skill":"trot","vx":0.35,"vy":-0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_06","skill":"trot","vx":0.35,"vy":-0.22,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_07","skill":"trot","vx":0.35,"vy":-0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_08","skill":"trot","vx":0.35,"vy":0.0,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_09","skill":"trot","vx":0.35,"vy":0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_10","skill":"trot","vx":0.35,"vy":0.22,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_11","skill":"trot","vx":0.35,"vy":0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_12","skill":"trot","vx":0.35,"vy":0.0,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_13","skill":"trot","vx":0.35,"vy":-0.1556,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_14","skill":"trot","vx":0.35,"vy":-0.22,"duration_s":0.4}'
bash scripts/send_agent_cmd.sh '{"id":"seq_17_sine_15","skill":"trot","vx":0.35,"vy":-0.1556,"duration_s":0.4}'

# 进度 / 急停
#   tail -f /tmp/go2_agent_result.jsonl
#   MuJoCo 窗口：Q+V
