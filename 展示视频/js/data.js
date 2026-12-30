/* 网站统一使用同一动作名。视频在本目录，由门户 /showcase/ 提供。 */
const ACTIONS = [
  { id: "forward", group: "移动", name: "直行", sim: "仿真/直行（仿真）.mp4", real: "真机/直行（真机）.mp4" },
  { id: "back", group: "移动", name: "后退", sim: "仿真/后退（仿真）.mp4", real: "真机/后退（真机）.mp4" },
  { id: "left", group: "移动", name: "向左横移", sim: "仿真/向左横移.mp4", real: "真机/向左横移（真机）.mp4" },
  { id: "right", group: "移动", name: "向右横移", sim: "仿真/向右横移（仿真）.mp4", real: "真机/向右横移（真机）.mp4" },
  { id: "run", group: "移动", name: "奔跑", sim: "仿真/奔跑一秒（仿真）.mp4", real: "真机/奔跑（真机）.mp4" },
  { id: "forward-spin", group: "移动", name: "直行后转一圈", sim: "仿真/直行后转一圈（仿真）.mp4", real: "真机/直行后转一圈（真机）.mp4" },
  { id: "sine", group: "移动", name: "走正弦", sim: "仿真/走正弦（仿真）.mp4", real: "真机/走正弦（真机）.mp4" },

  { id: "turn-left", group: "转向", name: "左转九十度", sim: "仿真/左转九十度（仿真）.mp4", real: "真机/左转九十度（真机）.mp4" },
  { id: "turn-right", group: "转向", name: "右转九十度", sim: "仿真/右转九十度（仿真）.mp4", real: "真机/右转九十度（真机）.mp4" },
  { id: "uturn", group: "转向", name: "掉头", sim: "仿真/掉头（仿真）.mp4", real: "真机/掉头（真机）.mp4" },
  { id: "spin-cw", group: "转向", name: "顺时针转一圈", sim: "仿真/顺时针转一圈（仿真）.mp4", real: "真机/顺时针转一圈（真机）.mp4" },
  { id: "spin-ccw", group: "转向", name: "逆时针转一圈", sim: "仿真/逆时针转一圈（仿真）.mp4", real: "真机/逆时针转一圈（真机）.mp4" },

  { id: "hop-forward", group: "跳跃", name: "向前跳", sim: "仿真/向前跳（仿真）.mp4", real: "真机/向前跳（真机）.mp4" },
  { id: "hop-back", group: "跳跃", name: "向后跳", sim: "仿真/向后跳（仿真）.mp4", real: "真机/向后跳（真机）.mp4" },
  { id: "hop-left", group: "跳跃", name: "向左跳", sim: "仿真/向左跳（仿真）.mp4", real: "真机/向左跳（真机）.mp4" },
  { id: "hop-right", group: "跳跃", name: "向右跳", sim: "仿真/向右跳（仿真）.mp4", real: "真机/向右跳（真机）.mp4" },
  { id: "hop-place", group: "跳跃", name: "原地跳", sim: "仿真/原地跳（仿真）.mp4", real: "真机/原地跳（真机）.mp4" },
  { id: "hop-big", group: "跳跃", name: "立定跳", sim: "仿真/立定跳（仿真）.mp4", real: "真机/立定跳（真机）.mp4" },

  { id: "look-up", group: "姿态", name: "抬头", sim: "仿真/抬头（仿真）.mp4", real: "真机/抬头（真机）.mp4" },
  { id: "look-down", group: "姿态", name: "低头", sim: "仿真/低头（仿真）.mp4", real: "真机/低头（真机）.mp4" },
  { id: "nod", group: "姿态", name: "点头", sim: "仿真/点头（仿真）.mp4", real: "真机/点头（真机）.mp4" },

  {
    id: "detect",
    group: "识物",
    name: "识物",
    tag: "仅真机",
    clips: [
      { title: "找人", tag: "真机", src: "真机/找人（真机）.mp4" },
      { title: "找椅子", tag: "真机", src: "真机/找椅子（真机）.mp4" },
    ],
  },
];

const GROUP_ORDER = ["移动", "转向", "跳跃", "姿态", "识物"];

const FULL_DEMOS = [
  {
    id: "full",
    name: "整套动作",
    note: "仿真与真机的整套动作。",
    clips: [{ title: "整套动作（仿真+真机）", tag: "仿真 / 真机", src: "整套动作（仿真+真机）.mp4" }],
  },
  {
    id: "go2-features",
    name: "GO2 功能演示",
    note: "定点巡航工作台与真机巡航、跟随、引导和语音交互演示。",
    clips: [
      { title: "定点巡航工作台", tag: "工作台", src: "GO2功能演示/定点巡航工作台.mp4", preload: "none" },
      { title: "定点巡航实拍", tag: "真机", src: "GO2功能演示/定点巡航实拍.mp4", preload: "none" },
      { title: "跟随功能实拍", tag: "真机", src: "GO2功能演示/跟随功能实拍.mp4", preload: "none" },
      { title: "引导功能实拍", tag: "真机", src: "GO2功能演示/引导功能实拍.mp4", preload: "none" },
      { title: "语音交互实拍", tag: "真机", src: "GO2功能演示/语音交互实拍.mp4", preload: "none" },
    ],
  },
];

const PAGE_ORDER = [
  ...FULL_DEMOS,
  ...GROUP_ORDER.flatMap((group) => ACTIONS.filter((item) => item.group === group)),
];
