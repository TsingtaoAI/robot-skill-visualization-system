const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.argv[2] || require('node:path').join(__dirname,'web','nav.js'),'utf8');
const start=source.indexOf('function navigationQualityText('),end=source.indexOf('let navBusy=',start);
assert(start>=0&&end>start);
const ctx=vm.createContext({});vm.runInContext(source.slice(start,end),ctx);
const base={localization:{backend:'AMCL',std_xy_m:.1,std_yaw_deg:4},alignment:{ready:false,ratio:.3}};
let text=ctx.navigationQualityText(base);assert(text.includes('等待启动定位检查'));assert(text.includes('用于导航启动前确认'));
const active={...base,motion_enabled:true,tracking:{ready:true,message:'跟踪正常',geometry_diagnostic:{enforced:false},uncertainty_diagnostic:{enforced:false}}};
text=ctx.navigationQualityText(active);assert(text.includes('定位数据有效'));assert(text.includes('墙线诊断 30%'));assert(text.includes('不单独触发停车'));assert(!text.includes('等待启动定位检查'));
text=ctx.navigationQualityText({...active,tracking:{...active.tracking,ready:false,reason:'雷达数据中断'}});assert(text.includes('跟踪暂停：雷达数据中断'));
text=ctx.navigationQualityText({...active,motion_enabled:false,state:'verifying'});assert(text.includes('不单独触发停车'));
text=ctx.navigationQualityText({});assert(text.includes('暂无'));assert(!text.includes('NaN'));
assert(ctx.telemetryDelayHint({}).includes('不等同于'));
assert(ctx.telemetryDelayHint({guidance_id:'g'}).includes('观测有效期'));
assert(!source.includes('状态未恢复前停止续发运动许可'));
console.log('PASS: startup, tracking, terminal, missing score and telemetry messages');

assert(ctx.navigationQualityText(active).includes('仅诊断，不单独停车'));
