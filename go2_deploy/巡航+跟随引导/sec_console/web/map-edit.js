'use strict';
let mapEdit=null;

function mapEditNameChanged(){return !!mapEdit&&$('#editedMapName').value.trim()!==mapEdit.originalName;}
function mapEditDirty(){return !!mapEdit&&(!!mapEdit.removed.size||mapEditNameChanged());}
function mapEditEligible(v){return mapEdit?.tool==='fill'?(v<0||(v>19&&v<65)):v>=65;}
function mapEditCounts(){let erased=0,filled=0;for(const v of mapEdit?.removed.values()||[])v>=65?erased++:filled++;return {erased,filled};}
function mapEditRuns(cells){const sorted=[...cells].sort((a,b)=>a-b),runs=[];for(const i of sorted){const last=runs[runs.length-1];if(last&&last[1]===i)last[1]=i+1;else runs.push([i,i+1]);}return runs;}
function mapEditCell(p){const g=state.grid;return [Math.floor((p.x-g.origin[0])/g.resolution),Math.floor((p.y-g.origin[1])/g.resolution)];}
function mapEditRefresh(){
 const active=!!mapEdit,n=state.robot?.navigation,scanActive=['starting','mapping','stopping','saving','localizing','awaiting_confirmation','resuming'].includes(state.robot?.current?.phase);
 $('#editMap').disabled=!state.id||state.live||state.dirty||state.mapLoading||active||!!n?.current?.active||scanActive;
 $('#mapEditPanel').hidden=!active;$('#selectErase').classList.toggle('selected',active&&state.mode==='erase_select');$('#selectFree').classList.toggle('selected',active&&state.mode==='free_select');$('#selectErase').disabled=!active||mapEdit.saving;$('#selectFree').disabled=!active||mapEdit.saving;
 $('#eraseSelection').disabled=!active||!mapEdit.selection.size||mapEdit.saving;
 $('#undoErase').disabled=!active||!mapEdit.history.length||mapEdit.saving;
 $('#saveMapEdit').disabled=!active||!mapEditDirty()||!$('#editedMapName').value.trim()||mapEdit.saving;
 $('#saveMapEdit').textContent=active&&mapEdit.removed.size?'保存为新地图':'保存名称';
 $('#cancelMapEdit').disabled=!!mapEdit?.saving;$('#editedMapName').disabled=!!mapEdit?.saving;
 $('#eraseSelection').textContent=active?`${mapEdit.tool==='fill'?'补为空地':'删除选中'} ${mapEdit.selection.size} 格`:'应用选中';
 const counts=mapEditCounts();$('#mapEditStatus').textContent=active?`已删除障碍 ${counts.erased} 格 · 已补空地 ${counts.filled} 格 · 当前选中 ${mapEdit.selection.size} 格 · 可撤销 ${mapEdit.history.length} 次。` : '';
 for(const id of ['waypointPanel','routePanel'])$('#'+id).inert=active;
 if(active){for(const id of ['addMode','savePoints','saveRoute','download','deleteMap','resumeMap','newScan','localize','standUp','planNav','startNav'])$('#'+id).disabled=true;
  $('#mapTag').textContent='人工编辑预览 · 尚未保存';$('#mapHint').textContent=state.mode==='free_select'?'拖动框选灰色空洞，或点击单格；点击“补为空地”后可撤销':state.mode==='erase_select'?'拖动框选黑色障碍，或点击单格；点击“删除选中”后可撤销':'拖动平移 · 滚轮缩放 · 选择“框选障碍”或“框选空白”继续编辑';}
}
function beginMapEdit(){
 if(!state.id||state.live||state.dirty||state.mapLoading){toast('请等地图加载完成，并先保存航点修改',true);return;}
 if(state.robot?.navigation?.current?.active){toast('请先结束定位，再编辑地图',true);return;}
 const meta=state.maps.find(m=>m.id===state.id);if(!meta)return;
 mapEdit={id:state.id,originalName:meta.name,sha:meta.grid_sha256,revision:state.doc.revision,tool:'erase',selection:new Set(),removed:new Map(),history:[],saving:false,drag:null};
 $('#editedMapName').value=meta.name;state.selected=null;setMode('erase_select');mapEditRefresh();requestAnimationFrame(()=>{fit();draw();});
}
function mapEditSelection(a,b){
 const g=state.grid,[ax,ay]=mapEditCell(a),[bx,by]=mapEditCell(b),cells=new Set();
 const x0=Math.max(0,Math.min(ax,bx)),x1=Math.min(g.w-1,Math.max(ax,bx)),y0=Math.max(0,Math.min(ay,by)),y1=Math.min(g.h-1,Math.max(ay,by));
 for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){const i=y*g.w+x;if(mapEditEligible(g.data[i]))cells.add(i);}
 return cells;
}
function mapEditPointer(kind,e){
 if(!mapEdit)return false;
 if(mapEdit.saving)return true;
 if(!['erase_select','free_select'].includes(state.mode))return false;
 const rect=canvas.getBoundingClientRect(),p=world(e.clientX-rect.left,e.clientY-rect.top);
 if(kind==='down'){canvas.setPointerCapture(e.pointerId);mapEdit.drag={start:p,end:p};gesture=null;draw();}
 if(kind==='move'&&mapEdit.drag){mapEdit.drag.end=p;draw();}
 if(kind==='up'&&mapEdit.drag){mapEdit.selection=mapEditSelection(mapEdit.drag.start,p);mapEdit.drag=null;mapEditRefresh();draw();}
 if(kind==='cancel'){mapEdit.drag=null;draw();}
 return true;
}
function drawMapEdit(c){
 if(!mapEdit||!state.grid)return;
 const g=state.grid,fill=mapEdit.tool==='fill';c.save();c.fillStyle=fill?'rgba(24,144,115,.55)':'rgba(174,66,139,.55)';
 for(const i of mapEdit.selection){const x=i%g.w,y=Math.floor(i/g.w);c.fillRect(state.ox+x*state.scale,state.oy+(g.h-1-y)*state.scale,state.scale,state.scale);}
 if(mapEdit.drag){const a=screen(mapEdit.drag.start),b=screen(mapEdit.drag.end);c.fillStyle=fill?'rgba(24,144,115,.12)':'rgba(174,66,139,.12)';c.strokeStyle=fill?'#189073':'#ae428b';c.lineWidth=1.5;c.setLineDash([5,3]);const x=Math.min(a[0],b[0]),y=Math.min(a[1],b[1]),w=Math.abs(a[0]-b[0]),h=Math.abs(a[1]-b[1]);c.fillRect(x,y,w,h);c.strokeRect(x,y,w,h);}
 c.restore();
}
function eraseMapSelection(){
 if(!mapEdit||mapEdit.saving||!mapEdit.selection.size)return;
 if(mapEdit.removed.size+mapEdit.selection.size>250000){toast('单次最多修改 250000 格，请先保存这一版',true);return;}
 const operation=[];for(const i of mapEdit.selection){const v=state.grid.data[i];if(mapEditEligible(v)){operation.push([i,v]);mapEdit.removed.set(i,v);state.grid.data[i]=0;}}
 if(operation.length)mapEdit.history.push(operation);mapEdit.selection.clear();setGrid(state.grid);mapEditRefresh();
}
function undoMapErase(){if(!mapEdit||mapEdit.saving)return;const op=mapEdit.history.pop();if(!op)return;for(const [i,v] of op){state.grid.data[i]=v;mapEdit.removed.delete(i);}mapEdit.selection.clear();setGrid(state.grid);mapEditRefresh();}
function cancelMapEdit(force=false){
 if(!mapEdit)return true;if(mapEdit.saving)return false;
 if(!force&&mapEditDirty()&&!confirm('放弃尚未保存的地图修改吗？'))return false;
 for(const [i,v] of mapEdit.removed)state.grid.data[i]=v;
 mapEdit=null;setGrid(state.grid);setMode('inspect');$('#mapTag').textContent='已保存地图 · map 坐标';mapEditRefresh();updateButtons();return true;
}
async function saveMapEdit(){
 if(!mapEdit||mapEdit.saving||!mapEditDirty())return;
 const name=$('#editedMapName').value.trim();if(!name){toast('请输入编辑版地图名称',true);return;}
 const erased=[],filled=[];for(const [i,v] of mapEdit.removed)(v>=65?erased:filled).push(i);
 const runs=mapEditRuns(erased),fillRuns=mapEditRuns(filled);if(runs.length+fillRuns.length>10000){toast('选择过于零散，请减少本次修改区域',true);return;}
 const current=mapEdit,renameOnly=!current.removed.size;current.saving=true;mapEditRefresh();
 try{const saved=renameOnly?await api('/api/maps/'+current.id,'PATCH',{name}):await api('/api/maps/'+current.id+'/edit','POST',{name,base_grid_sha256:current.sha,waypoints_revision:current.revision,erase_runs:runs,fill_free_runs:fillRuns});mapEdit=null;setMode('inspect');mapEditRefresh();updateButtons();await loadLibrary();await chooseMap(saved.id);toast(renameOnly?'地图名称已保存':`已保存编辑版：删除障碍 ${saved.erased_cells} 格，补充空地 ${saved.filled_free_cells||0} 格；原图保留。`);}
 catch(e){current.saving=false;mapEditRefresh();toast(e.message,true);}
}
$('#editMap').onclick=beginMapEdit;
$('#editedMapName').oninput=mapEditRefresh;
function setMapEditTool(mode){if(mapEdit&&!mapEdit.saving){mapEdit.selection.clear();mapEdit.drag=null;mapEdit.tool=mode==='free_select'?'fill':'erase';setMode(mode);mapEditRefresh();draw();}}
$('#selectErase').onclick=()=>setMapEditTool('erase_select');$('#selectFree').onclick=()=>setMapEditTool('free_select');
$('#eraseSelection').onclick=eraseMapSelection;$('#undoErase').onclick=undoMapErase;
$('#cancelMapEdit').onclick=()=>cancelMapEdit();$('#saveMapEdit').onclick=saveMapEdit;
mapEditRefresh();
