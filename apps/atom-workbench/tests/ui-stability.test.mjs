// Nothing in the window moves when the user acts, and every page looks right by the shared visual checks
// (tests/ui-stability.page.js and desktop/ui/tests/visual_invariants.js, evaluated in the built page):
// the built dist/index.html loaded in headless Edge at 1920x1080 over the DevTools protocol, the default scene,
// no solver (its calls fail as they do without one). Skipped where Edge is not installed.
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn,spawnSync} from 'node:child_process';
import {existsSync,readFileSync,rmSync} from 'node:fs';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {dirname,join} from 'node:path';
import {tmpdir} from 'node:os';

const here=dirname(fileURLToPath(import.meta.url)),page=join(here,'../dist/index.html');
const edge=['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe','C:/Program Files/Microsoft/Edge/Application/msedge.exe'].find(existsSync);
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
/** `promise`, or a failure once `ms` have passed without its answer. node:test's own timeout fails a test but never
 * stops its body: a page that stops answering (its frames stop when Edge puts it behind another tab) would hold the
 * body, and its Edge, for ever. Bounded, the body ends and `finally` closes Edge. */
function within(promise,ms,what){
  let timer;
  const late=new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error(`${what}: no answer in ${Math.round(ms/1000)} s`)),ms);});
  return Promise.race([promise,late]).finally(()=>clearTimeout(timer));
}
/** Ends this run's Edge, all of it: Browser.close over its own endpoint, then whatever still runs on this run's profile
 * (killing the started process alone left its browser and helpers running, about 15 processes a run). */
async function closeEdge(browser,port,profile){
  try{
    const version=await within(fetch(`http://127.0.0.1:${port}/json/version`).then(r=>r.json()),3000,'the browser endpoint');
    const socket=new WebSocket(version.webSocketDebuggerUrl);
    await within(new Promise((resolve,reject)=>{socket.addEventListener('open',resolve);socket.addEventListener('error',reject);}),3000,'the browser socket');
    socket.send(JSON.stringify({id:1,method:'Browser.close'}));
  }catch{}
  if(browser.exitCode===null&&browser.signalCode===null)await Promise.race([new Promise(resolve=>browser.once('exit',resolve)),sleep(5000)]);
  spawnSync('powershell',['-NoProfile','-NonInteractive','-Command',
    `Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'msedge.exe' -and $_.CommandLine -like '*${profile}*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }`],{stdio:'ignore'});
}

test('no interaction moves what stands around it (headless Edge, 1920x1080)',{skip:!edge&&'Edge is not installed',timeout:180000},async()=>{
  assert.ok(existsSync(page),'build first: node scripts/build.mjs');
  // The body's own end, before node:test's timeout: whatever stops answering, `finally` closes Edge in time.
  const deadline=Date.now()+170000,left=()=>Math.max(1000,deadline-Date.now());
  // Edge picks a free DevTools port itself and writes it into the profile: no clash with another run or a browser still up.
  // No sync and no extensions: a fresh profile otherwise signs in with the Windows account, installs its synced
  // extensions, and one of them opens its own page in front at about 30 s -- the test page behind it gets no frames.
  const profile=join(tmpdir(),`atom-ui-stability-${process.pid}`);let port=0,socket;
  rmSync(profile,{recursive:true,force:true});
  const browser=spawn(edge,['--headless=new','--screen-info={1920x1080}','--window-size=1920,1080','--force-device-scale-factor=1','--disable-gpu',
    '--allow-file-access-from-files','--no-first-run','--disable-sync','--disable-extensions',`--user-data-dir=${profile}`,'--remote-debugging-port=0','about:blank'],{stdio:'ignore'});
  try{
    for(let i=0;i<300&&!port;i++){await sleep(100);try{port=Number(readFileSync(join(profile,'DevToolsActivePort'),'utf8').split('\n')[0])||0;}catch{}}
    assert.ok(port,'Edge wrote no DevTools port in 30 s');
    let target;
    for(let i=0;i<100&&!target;i++){try{target=(await within(fetch(`http://127.0.0.1:${port}/json/list`).then(r=>r.json()),2000,'the page list')).find(t=>t.type==='page');}catch{}if(!target)await sleep(100);}
    assert.ok(target,'Edge did not answer');
    socket=new WebSocket(target.webSocketDebuggerUrl);await within(new Promise(resolve=>socket.addEventListener('open',resolve)),10000,'the page socket');
    let id=0;const waiting=new Map();
    socket.addEventListener('message',event=>{const m=JSON.parse(event.data);if(m.id&&waiting.has(m.id)){waiting.get(m.id)(m);waiting.delete(m.id);}});
    const call=(method,params={},ms=Math.min(30000,left()))=>within(new Promise(resolve=>{const n=++id;waiting.set(n,resolve);socket.send(JSON.stringify({id:n,method,params}));}),ms,method);
    await call('Emulation.setDeviceMetricsOverride',{width:1920,height:1080,deviceScaleFactor:1,mobile:false});
    await call('Page.navigate',{url:pathToFileURL(page).href});
    // The default scene's levels chart drawn (the page analyses it at once; the solver's calls fail without one).
    for(let i=0;i<100;i++){await sleep(100);const ready=await call('Runtime.evaluate',{expression:"document.querySelectorAll('.level-node').length>0",returnByValue:true});if(ready.result?.result?.value)break;}
    // The shared visual checks (window.visualInvariants), then this page's.
    await call('Runtime.evaluate',{expression:readFileSync(join(here,'../../desktop/ui/tests/visual_invariants.js'),'utf8')});
    const answer=await call('Runtime.evaluate',{expression:`(async()=>{${readFileSync(join(here,'ui-stability.page.js'),'utf8')}})()`,awaitPromise:true,returnByValue:true},left());
    assert.equal(answer.result?.exceptionDetails,undefined,answer.result?.exceptionDetails?.exception?.description);
    const result=answer.result.result.value;
    assert.ok(result.checks.length>=20,`checks run: ${result.checks.length}`);
    assert.deepEqual(result.failures,[]);
  }finally{try{socket?.close();}catch{}await closeEdge(browser,port,profile);try{rmSync(profile,{recursive:true,force:true});}catch{}}
});
