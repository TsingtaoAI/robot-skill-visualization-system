'use strict';
// Compatibility globals retained; requests and authentication are unchanged.
async function api(path,method='GET',body){let r=await fetch(path,{method,headers:{'X-SEC-Token':token,...(method!=='GET'?{'Content-Type':'application/json'}:{})},body:body===undefined?undefined:JSON.stringify(body),cache:'no-store'}),data=await r.json();if(!r.ok)throw Error(data.error?.message||'请求失败 '+r.status);return data}
