const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const events={},nodes={},visibility=[];
for(const id of ['followDialog','followFrame','openFollower','closeFollower'])nodes[id]={
  open:false,events:{},addEventListener(n,f){this.events[n]=f},showModal(){this.open=true},
  close(){this.open=false;this.events.close()},removeAttribute(n){delete this[n]},focus(){this.focused=true}
};
const location={href:'http://workstation:8902/?token=fixture#follow',hash:'#follow',pathname:'/',search:'?token=fixture'};
const context={document:{getElementById:id=>nodes[id]},location,URL,
  CustomEvent:class{constructor(type,value){this.type=type;this.detail=value.detail;}},
  history:{replaceState(a,b,url){assert.equal(url,'/?token=fixture')}},window:{addEventListener(n,f){events[n]=f},dispatchEvent(e){visibility.push(e.detail);}}};
vm.runInNewContext(fs.readFileSync(__dirname+'/sec_console/web/follow-entry.js','utf8'),context);
assert.equal(nodes.followDialog.open,true);
assert.equal(nodes.followFrame.src,'http://workstation:8902/follow?token=fixture');
nodes.closeFollower.onclick();assert.equal(nodes.followDialog.open,false);assert.equal(nodes.followFrame.src,undefined);
nodes.openFollower.onclick();assert.equal(nodes.followDialog.open,true);
const html=fs.readFileSync(__dirname+'/sec_console/web/follow.html','utf8');
assert.deepEqual(visibility,[true,false,true]);
assert(/id="follow-start" disabled/.test(html));
console.log('PASS: same-origin authenticated frame; open/close pauses/resumes background camera; movement remains disabled');
