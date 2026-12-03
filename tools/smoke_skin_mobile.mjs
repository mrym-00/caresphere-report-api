import fs from 'node:fs';
let tabs;
for (let attempt=0;attempt<20;attempt++) {
  try {tabs=await (await fetch('http://127.0.0.1:9225/json')).json();break;}
  catch {await new Promise(resolve=>setTimeout(resolve,500));}
}
if (!tabs) throw new Error('Browser preview did not start.');
const ws = new WebSocket(tabs.find(t => t.type === 'page').webSocketDebuggerUrl);
await new Promise(resolve => ws.addEventListener('open', resolve, {once:true}));
let sequence = 0;
const pending = new Map();
let chooserEvents = 0;
ws.addEventListener('message', event => {
  const message = JSON.parse(event.data);
  if (message.method === 'Page.fileChooserOpened') chooserEvents++;
  if (message.id && pending.has(message.id)) {
    const {resolve,reject} = pending.get(message.id);
    pending.delete(message.id);
    message.error ? reject(message.error) : resolve(message.result);
  }
});
const call = (method, params={}) => new Promise((resolve,reject) => {
  const id = ++sequence;
  pending.set(id,{resolve,reject});
  ws.send(JSON.stringify({id,method,params}));
});
await call('Page.enable');
await call('Page.setInterceptFileChooserDialog', {enabled:true});
await call('Emulation.setDeviceMetricsOverride',{width:360,height:720,deviceScaleFactor:2,mobile:true});
await call('Page.navigate',{url:'http://127.0.0.1:8767'});
for(let attempt=0;attempt<30;attempt++) {
  await new Promise(resolve=>setTimeout(resolve,500));
  const result = await call('Runtime.evaluate',{expression:"!!document.querySelector('input[type=file]')",returnByValue:true});
  if(result.result.value) break;
}
const layout=await call('Runtime.evaluate',{expression:`JSON.stringify({
  title:document.querySelector('.skin-hero h1')?.innerText,
  uploaderBottom:document.querySelector('[data-testid="stFileUploader"]')?.getBoundingClientRect().bottom,
  viewport:innerHeight,
  horizontalOverflow:document.documentElement.scrollWidth>innerWidth
})`,returnByValue:true});
console.log(layout.result.value);
const button = await call('Runtime.evaluate', {expression:`JSON.stringify((()=>{
  const r=document.querySelector('[data-testid="stFileUploaderDropzone"] button').getBoundingClientRect();
  return {x:r.x+r.width/2,y:r.y+r.height/2};
})())`,returnByValue:true});
const center = JSON.parse(button.result.value);
for (const offset of [-50, 94]) {
  await call('Input.dispatchMouseEvent',{type:'mousePressed',x:center.x,y:center.y+offset,button:'left',clickCount:1});
  await call('Input.dispatchMouseEvent',{type:'mouseReleased',x:center.x,y:center.y+offset,button:'left',clickCount:1});
  await new Promise(resolve=>setTimeout(resolve,250));
}
if (chooserEvents !== 2) throw new Error(`Expected two file chooser events; received ${chooserEvents}`);
console.log('Upload panel and Browse Photo both open file chooser: PASS');
const screenshot=await call('Page.captureScreenshot',{format:'png'});
fs.writeFileSync('.test_outputs/skin-mobile.png',Buffer.from(screenshot.data,'base64'));
await call('Browser.close');
ws.close();
