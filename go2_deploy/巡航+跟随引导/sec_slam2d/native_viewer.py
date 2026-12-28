"""Labels for the distinct native-deskewed reproduction recording."""
def build_page(page):
    replacements={
        'SEC · 真实雷达数据回放验证':'SEC · Go2 开源建图路线复现',
        '此前录制的静止片段':'刚才录制的原生去畸变点云片段',
        '候选地面调平尚未确认安装外参；本页结果不能直接用于导航。':'原生点云链路正在复现；本页结果尚未经过移动测试。',
        '<option value="leveled">候选地面调平</option><option value="baseline">旧坐标假设对照</option>':'<option value="native_reference">开源路线：原生去畸变点云</option>',
        '浅蓝：点云，黄线：候选地面。旧坐标对照使用原转换，仅用于比较。':'浅蓝：Go2 原生去畸变点云。仅转换到随机器人平移、转向的平面显示坐标，不重复施加雷达安装角。',
        '上方为 X 正方向（待确认物理朝向）。0.5 秒点云合成一帧；':'上方为虚拟扫描坐标 X 正方向。滚动累积最近 25 帧；',
        '旧变换后疑似地面倾角':'输入点云坐标系',
        '留出数据：法向偏差最大值':'额外安装角 / 地面拟合修正',
        '当前方案：SLAM 水平位置波动范围':'本片段：SLAM 水平位置变化范围',
        '前 31 帧用于诊断平面估计，后 93 帧用于独立检查。平面一致不等于外参正确。只有静止数据，不能证明转向拼接、行走距离、回到起点或回环有效。':'保留参考项目的 25 帧累积、高度过滤和 SLAM 参数；适配 Foxy、源时间和原生机身里程计。此片段尚未做受控转向/移动，不能证明动态拼接和回环有效。',
        "let floor=v==='leveled'?a.calibration?.offset:-.3":"let floor=null",
        "${frame.training?'诊断标定段':'留出验证段'}":"原生 odom 点云",
        '/720':'/722',
        '近距过滤 0.2 m。':'参考范围 0–10 m；无效回波保持无效。',
        '等待第一个 0.5 秒合成扫描 / 算法输出。':'等待原生点云的二维扫描 / 算法输出。',
        '仅局部静止片段。':'短片段离线结果，未动态验收。',
        "a.calibration?a.calibration.tilt_deg.toFixed(2)+'°':'—'":"a.input_frame||'—'",
        "a.heldout_floor_normal_error_deg_max?.toFixed(2)+'°'":"'未施加'",
        "for(let key of ['baseline','leveled'])":"for(let key of ['native_reference'])",
        "key==='baseline'?'旧坐标假设对照':'候选地面调平'":"'原生去畸变点云路线'",
    }
    for before,after in replacements.items():
        if before not in page:raise ValueError('Viewer template changed: '+before)
        page=page.replace(before,after)
    return page
