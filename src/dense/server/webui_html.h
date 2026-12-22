#pragma once
// Zero-CDN Bilingual (KO/EN) WebUI Playground for CUDAXceed Dense (`GET /`, `GET /ui`).
// Split into <8 KB chunks to stay safely below MSVC C2026 (16380-byte literal limit).

#include <string>

namespace axd::server {

inline const std::string& webui_playground_html() {
  static const std::string kHtml = []() {
    std::string h;
    h.reserve(16384);
    h += R"CXHTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CUDAXceed WebUI</title>
<style>
:root{--bg:#0b0f17;--panel:#111827;--panel2:#182235;--border:#25324a;--text:#e6edf7;--muted:#8fa3c0;--accent:#38bdf8;--accent2:#6366f1;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;--user:#1d4ed8;--bot:#162033}
[data-theme="light"]{--bg:#f4f7fb;--panel:#ffffff;--panel2:#eef3f9;--border:#d4deec;--text:#0f172a;--muted:#475569;--accent:#0284c7;--accent2:#4f46e5;--ok:#16a34a;--warn:#d97706;--err:#dc2626;--user:#2563eb;--bot:#f1f5f9}
*{box-sizing:border-box}html,body{height:100%;margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
.app{display:grid;grid-template-columns:280px 1fr;height:100vh}
.side{background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:14px;gap:12px;overflow-y:auto}
.brand{display:flex;align-items:center;justify-content:space-between;gap:8px;padding-bottom:10px;border-bottom:1px solid var(--border)}
.brand h1{margin:0;font-size:16px;font-weight:700;letter-spacing:.2px;background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.badge{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid var(--border);color:var(--muted)}
.badge.ok{color:var(--ok);border-color:var(--ok)}.badge.loading{color:var(--warn);border-color:var(--warn)}.badge.err{color:var(--err);border-color:var(--err)}
.grp{display:flex;flex-direction:column;gap:6px}.grp label{font-size:12px;color:var(--muted);font-weight:600}
select,input,textarea,button{font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:7px 9px}
textarea{resize:vertical}.row{display:flex;gap:6px;align-items:center}.row>*{flex:1}
button{cursor:pointer;font-weight:600;transition:opacity .15s}button:hover{opacity:.88}button:disabled{opacity:.45;cursor:not-allowed}
.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));border:none;color:#fff}
.danger{border-color:var(--err);color:var(--err)}
.main{display:flex;flex-direction:column;height:100vh;min-width:0}
.topbar{background:var(--panel);border-bottom:1px solid var(--border);padding:10px 16px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.stats{font-size:12px;color:var(--muted);display:flex;gap:14px;flex-wrap:wrap}
.chat{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px}
.msg{max-width:860px;padding:12px 14px;border-radius:12px;line-height:1.55;white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:var(--user);color:#fff}
.msg.assistant{align-self:flex-start;background:var(--bot);border:1px solid var(--border);width:min(860px,100%)}
details.think{margin-bottom:8px;background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:12px;color:var(--muted)}
details.think summary{cursor:pointer;font-weight:600}
.composer{background:var(--panel);border-top:1px solid var(--border);padding:12px 16px;display:flex;gap:10px;align-items:flex-end}
.composer textarea{flex:1;min-height:46px;max-height:180px}
@media(max-width:800px){.app{grid-template-columns:1fr}.side{display:none}}
</style>
</head>
<body>
<div class="app">
  <aside class="side">
    <div class="brand">
      <h1>CUDAXceed WebUI</h1>
      <span id="statusBadge" class="badge">...</span>
    </div>
    <div class="row">
      <button id="langBtn" type="button">한국어</button>
      <button id="themeBtn" type="button">Theme</button>
    </div>
    <div class="grp">
      <label data-i18n="model">Model</label>
      <select id="modelSel"></select>
      <div class="row">
        <button id="loadBtn" type="button" data-i18n="load">Load</button>
        <button id="unloadBtn" type="button" data-i18n="unload">Unload</button>
      </div>
    </div>
    <div class="grp">
      <label data-i18n="apikey">API Key (optional)</label>
      <input id="apiKey" type="password" placeholder="Bearer / x-api-key">
    </div>
    <div class="grp">
      <label data-i18n="system">System Prompt</label>
      <textarea id="sysPrompt" rows="3">You are a helpful AI assistant.</textarea>
    </div>
    <div class="grp">
      <label><span data-i18n="temp">Temperature</span>: <span id="tempVal">0.7</span></label>
      <input id="temp" type="range" min="0" max="2" step="0.05" value="0.7">
    </div>
    <div class="grp">
      <label><span data-i18n="topp">Top-P</span>: <span id="toppVal">0.95</span></label>
      <input id="topp" type="range" min="0.05" max="1" step="0.05" value="0.95">
    </div>
    <div class="grp">
      <label data-i18n="maxtok">Max Tokens</label>
      <input id="maxTok" type="number" min="1" max="131072" value="2048">
    </div>
    <div class="row">
      <button id="clearBtn" type="button" class="danger" data-i18n="clear">Clear Chat</button>
    </div>
  </aside>
  <main class="main">
    <header class="topbar">
      <div class="stats">
        <span id="modelLabel">Model: -</span>
        <span id="ctxLabel">Ctx: -</span>
        <span id="tpsLabel">Speed: -</span>
        <span id="ttftLabel">TTFT: -</span>
      </div>
    </header>
    <section id="chat" class="chat"></section>
    <form id="form" class="composer">
      <textarea id="prompt" rows="2" placeholder="Message CUDAXceed... (Enter to send, Shift+Enter for newline)"></textarea>
      <button id="sendBtn" type="submit" class="primary" data-i18n="send">Send</button>
      <button id="stopBtn" type="button" class="danger" style="display:none" data-i18n="stop">Stop</button>
    </form>
  </main>
</div>
)CXHTML";
    h += R"CXJS(<script>
const I18N={
  en:{model:"Model",load:"Load",unload:"Unload",apikey:"API Key (optional)",system:"System Prompt",temp:"Temperature",topp:"Top-P",maxtok:"Max Tokens",clear:"Clear Chat",send:"Send",stop:"Stop",thinking:"Reasoning",ph:"Message CUDAXceed... (Enter to send, Shift+Enter for newline)",ready:"Ready",loading:"Loading",offline:"Offline",langBtn:"한국어"},
  ko:{model:"모델",load:"로드",unload:"언로드",apikey:"API 키 (선택)",system:"시스템 프롬프트",temp:"온도 (Temperature)",topp:"Top-P",maxtok:"최대 토큰",clear:"대화 초기화",send:"전송",stop:"중단",thinking:"추론 과정",ph:"CUDAXceed에 메시지를 입력하세요... (Enter 전송, Shift+Enter 줄바꿈)",ready:"준비됨",loading:"로딩 중",offline:"오프라인",langBtn:"English"}
};
let lang=localStorage.getItem("cx_lang")||(navigator.language.startsWith("ko")?"ko":"en");
let theme=localStorage.getItem("cx_theme")||"dark";
let history=[],abortCtrl=null;
const $=id=>document.getElementById(id);
function applyI18n(){
  const t=I18N[lang]||I18N.en;
  document.querySelectorAll("[data-i18n]").forEach(el=>{const k=el.dataset.i18n;if(t[k])el.textContent=t[k];});
  $("prompt").placeholder=t.ph;$("langBtn").textContent=t.langBtn;
}
function applyTheme(){document.documentElement.dataset.theme=theme;}
function hdrs(){const h={"Content-Type":"application/json"};const k=$("apiKey").value.trim();if(k)h["Authorization"]="Bearer "+k;return h;}
async function refreshStatus(){
  const t=I18N[lang]||I18N.en;
  try{
    const r=await fetch("/health");
    const j=await r.json().catch(()=>({}));
    const b=$("statusBadge");
    if(r.status===503||j.status==="loading"||j.status==="swapping"){b.textContent=t.loading;b.className="badge loading";}
    else if(r.ok){b.textContent=t.ready;b.className="badge ok";}
    else{b.textContent=t.offline;b.className="badge err";}
    const mr=await fetch("/v1/models",{headers:hdrs()});
    if(mr.ok){
      const mj=await mr.json();
      const sel=$("modelSel"),prev=sel.value;
      sel.innerHTML="";
      (mj.data||[]).forEach(m=>{
        const o=document.createElement("option");
        o.value=m.id;o.textContent=m.id+(m.loaded?" *":"");
        sel.appendChild(o);
      });
      if(prev&&[...sel.options].some(o=>o.value===prev))sel.value=prev;
      const active=(mj.data||[]).find(m=>m.loaded)||(mj.data||[])[0];
      $("modelLabel").textContent="Model: "+(active?active.id:"-");
    }
    const pr=await fetch("/props",{headers:hdrs()});
    if(pr.ok){
      const pj=await pr.json();
      const nctx=(pj.default_generation_settings&&pj.default_generation_settings.n_ctx)||pj.max_context||"-";
      $("ctxLabel").textContent="Ctx: "+nctx;
    }
  }catch{const b=$("statusBadge");b.textContent=t.offline;b.className="badge err";}
}
function addBubble(role,text,reasoning){
  const d=document.createElement("div");d.className="msg "+role;
  if(role==="assistant"){
    const det=document.createElement("details");det.className="think";det.style.display=reasoning?"block":"none";
    const sum=document.createElement("summary");sum.textContent=(I18N[lang]||I18N.en).thinking;
    const pre=document.createElement("div");pre.textContent=reasoning||"";
    det.append(sum,pre);
    const body=document.createElement("div");body.className="body";body.textContent=text||"";
    d.append(det,body);
  }else{d.textContent=text;}
  $("chat").appendChild(d);$("chat").scrollTop=$("chat").scrollHeight;
  return d;
}
async function sendMsg(){
  const text=$("prompt").value.trim();if(!text||abortCtrl)return;
  $("prompt").value="";
  history.push({role:"user",content:text});
  addBubble("user",text,"");
  const botEl=addBubble("assistant","","");
  const thinkDet=botEl.querySelector("details.think"),thinkDiv=thinkDet.querySelector("div"),bodyDiv=botEl.querySelector(".body");
  const msgs=[];const sys=$("sysPrompt").value.trim();if(sys)msgs.push({role:"system",content:sys});
  history.forEach(m=>msgs.push(m));
  abortCtrl=new AbortController();
  $("sendBtn").style.display="none";$("stopBtn").style.display="inline-block";
  let acc="",accR="",t0=performance.now(),tFirst=0,toks=0;
  try{
    const res=await fetch("/v1/chat/completions",{method:"POST",headers:hdrs(),signal:abortCtrl.signal,body:JSON.stringify({
      model:$("modelSel").value||"default",messages:msgs,stream:true,
      temperature:parseFloat($("temp").value),top_p:parseFloat($("topp").value),max_tokens:parseInt($("maxTok").value,10)||2048
    })});
    if(!res.ok){const e=await res.text();bodyDiv.textContent="HTTP "+res.status+": "+e;return;}
    const reader=res.body.getReader(),dec=new TextDecoder();let buf="";
    while(true){
      const {value,done}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split("\n");buf=lines.pop()||"";
      for(const ln of lines){
        const s=ln.trim();if(!s.startsWith("data:"))continue;
        const p=s.slice(5).trim();if(p==="[DONE]")continue;
        let j;try{j=JSON.parse(p);}catch{continue;}
        const d=j.choices&&j.choices[0]&&j.choices[0].delta;if(!d)continue;
        if(!tFirst&&(d.content||d.reasoning_content)){tFirst=performance.now();$("ttftLabel").textContent="TTFT: "+Math.round(tFirst-t0)+" ms";}
        if(d.reasoning_content){accR+=d.reasoning_content;thinkDet.style.display="block";thinkDiv.textContent=accR;toks++;}
        if(d.content){acc+=d.content;bodyDiv.textContent=acc;toks++;}
        const dt=(performance.now()-(tFirst||t0))/1000;
        if(dt>0.05)$("tpsLabel").textContent="Speed: "+(toks/dt).toFixed(1)+" tok/s";
        $("chat").scrollTop=$("chat").scrollHeight;
      }
    }
    history.push({role:"assistant",content:acc});
  }catch(err){if(err.name!=="AbortError")bodyDiv.textContent+="\n[Error: "+err.message+"]";}
  finally{abortCtrl=null;$("sendBtn").style.display="inline-block";$("stopBtn").style.display="none";}
}
$("form").addEventListener("submit",e=>{e.preventDefault();sendMsg();});
$("prompt").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();sendMsg();}});
$("stopBtn").addEventListener("click",()=>{if(abortCtrl)abortCtrl.abort();});
$("clearBtn").addEventListener("click",()=>{history=[];$("chat").innerHTML="";});
$("langBtn").addEventListener("click",()=>{lang=lang==="ko"?"en":"ko";localStorage.setItem("cx_lang",lang);applyI18n();refreshStatus();});
$("themeBtn").addEventListener("click",()=>{theme=theme==="dark"?"light":"dark";localStorage.setItem("cx_theme",theme);applyTheme();});
$("temp").addEventListener("input",e=>{$("tempVal").textContent=e.target.value;});
$("topp").addEventListener("input",e=>{$("toppVal").textContent=e.target.value;});
$("loadBtn").addEventListener("click",async()=>{
  const m=$("modelSel").value;if(!m)return;
  await fetch("/v1/models/load",{method:"POST",headers:hdrs(),body:JSON.stringify({model:m})});
  refreshStatus();
});
$("unloadBtn").addEventListener("click",async()=>{
  await fetch("/v1/models/unload",{method:"POST",headers:hdrs(),body:"{}"});
  refreshStatus();
});
applyTheme();applyI18n();refreshStatus();setInterval(refreshStatus,5000);
</script>
</body>
</html>)CXJS";
    return h;
  }();
  return kHtml;
}

}  // namespace axd::server
