// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "report.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>

namespace {

std::string pack(const std::vector<float> &values)
{
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<uint8_t> b(values.size());
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = static_cast<uint8_t>(std::min(255.0f, std::round(values[i] * 64.0f)));
    std::string out;
    out.reserve((b.size() + 2) / 3 * 4);
    for (size_t i = 0; i < b.size(); i += 3) {
        const uint32_t v = static_cast<uint32_t>(b[i]) << 16 | (i + 1 < b.size() ? b[i + 1] : 0u) << 8
                           | (i + 2 < b.size() ? b[i + 2] : 0u);
        out += digits[v >> 18];
        out += digits[v >> 12 & 63];
        out += i + 1 < b.size() ? digits[v >> 6 & 63] : '=';
        out += i + 2 < b.size() ? digits[v & 63] : '=';
    }
    return out;
}

// A JSON string that is also safe inside a <script> element.
std::string quote(const std::string &s)
{
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\')
            o << '\\' << c;
        else if (c < 0x20 || c == '<' || c == '>' || c == '&')
            o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
        else
            o << c;
    }
    o << '"';
    return o.str();
}

const char kHead[] = R"html(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GarudaScope report</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 256 256'%3E%3Crect width='256' height='256' rx='52' fill='%2314213d'/%3E%3Crect x='10' y='42' width='28' height='74' rx='14' fill='%23e4572e'/%3E%3Crect x='218' y='42' width='28' height='74' rx='14' fill='%23e4572e'/%3E%3Crect x='47' y='74' width='28' height='94' rx='14' fill='%23f59a23'/%3E%3Crect x='181' y='74' width='28' height='94' rx='14' fill='%23f59a23'/%3E%3Ccircle cx='128' cy='110' r='27' fill='none' stroke='%23f4f6fb' stroke-width='20'/%3E%3Cpath d='M128 158 152 186 128 226 104 186Z' fill='%23f4f6fb'/%3E%3C/svg%3E">
<style>
:root{color-scheme:light;--page:#f6f6f4;--card:#fff;--ink:#191919;--soft:#666;--line:#e3e3e0;--s1:#257de0;--s2:#f47230;--h0:#eef5fe;--h1:#84b9f3;--h2:#257de0;--h3:#0e3d7e}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;--s1:#338ced;--s2:#e76624;--h0:#1d2733;--h1:#0f4a96;--h2:#338ced;--h3:#cce3fd}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px}h1{font-size:20px;margin:0;overflow-wrap:anywhere}h2{font-size:15px;margin:0 0 2px}
p{margin:0 0 12px;color:var(--soft)}section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px;margin-top:16px}
canvas{display:block;width:100%}.plot{position:relative;outline-offset:4px}.plot canvas{height:240px;cursor:crosshair}
.keys{display:flex;flex-wrap:wrap;gap:16px;margin:8px 0;color:var(--soft);font-size:13px}.keys i{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
#tip{position:absolute;top:8px;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:13px;white-space:pre;display:none}
.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:12px}.bar input[type=range]{flex:1;min-width:160px}
#heat{image-rendering:pixelated;border-radius:4px}#scale{height:8px;width:160px;border-radius:4px;background:linear-gradient(90deg,var(--h0),var(--h1),var(--h2),var(--h3))}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--line)}th{font-weight:600;color:var(--soft);font-size:13px}.scroll{overflow-x:auto}
.brand{display:flex;align-items:center;gap:10px;font-weight:600;margin-bottom:16px}
.mark{height:30px}
</style></head><body><main>
<div class="brand"><svg class="mark" viewBox="-6 32 268 198" aria-hidden="true"><g fill="none" stroke-width="17" stroke-linecap="round"><path stroke="#f9b233" d="M80 112.5V173.5M176 112.5V173.5"/><path stroke="#f59a23" d="M55 88.5V161.5M201 88.5V161.5"/><path stroke="#ee7a26" d="M30 66.5V133.5M226 66.5V133.5"/><path stroke="#e4572e" d="M5 50.5V95.5M251 50.5V95.5"/><circle cx="128" cy="112" r="25.5" stroke="currentColor" stroke-width="13"/></g><circle cx="128" cy="112" r="8" fill="currentColor"/><path fill="currentColor" d="M128 154 149 183 128 221 107 183Z"/></svg>GarudaScope</div>
<h1 id="title"></h1><p id="facts"></p>
<section><h2>Complexity over time</h2><p>Estimated bits per sample. Vertical lines mark shot starts. Click the chart to move the heatmap.</p>
<div class="keys"><span><i style="background:var(--s1)"></i>Spatial</span><span><i style="background:var(--s2)"></i>Temporal</span></div>
<div class="plot" id="plot" tabindex="0" role="img" aria-label="Spatial and temporal complexity per frame. Values per shot are in the table below."><canvas id="chart"></canvas><div id="tip"></div></div></section>
<section><h2>Heatmap</h2><p>Where the bits go, block by block.</p>
<div class="bar"><label><input type="radio" name="m" value="E" checked> Spatial</label><label><input type="radio" name="m" value="T"> Temporal</label>
<input type="range" id="frame" min="0" value="0" aria-label="Frame"><span id="which"></span></div>
<canvas id="heat"></canvas><div class="keys"><span>0</span><div id="scale" style="align-self:center"></div><span id="top"></span><span id="cell"></span></div></section>
<section><h2>Shots</h2><div class="scroll"><table><thead><tr><th>Shot</th><th>First frame</th><th>Frames</th><th>Mean spatial</th><th>Mean temporal</th><th>Mean motion (px)</th></tr></thead><tbody id="shots"></tbody></table></div></section>
</main><script>const D=)html";

const char kTail[] = R"html(;
const $=i=>document.getElementById(i),css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const N=D.E.length,f2=v=>v.toFixed(3);let at=0,hover=-1;
$('title').textContent=D.title;
$('facts').textContent=`${D.w}×${D.h}, ${N} frames`+(D.fps?` at ${+D.fps.toFixed(3)} fps`:'')+`, ${D.shots.length} shot${D.shots.length==1?'':'s'}, ${D.block}×${D.block} blocks`;
function fit(c,h){const r=devicePixelRatio||1,w=c.clientWidth;c.width=w*r;c.height=h*r;const g=c.getContext('2d');g.scale(r,r);return[g,w]}
const L=44,R=8,T=8,B=24;let max=0;for(let i=0;i<N;i++)max=Math.max(max,D.E[i],D.T[i]);
function nice(v){const p=10**Math.floor(Math.log10(v||1));return[1,2,2.5,5,10].map(x=>x*p).find(x=>x>=v/4)||p}
const tick=nice(max),top_=Math.max(tick,Math.ceil(max/tick-1e-9)*tick);
const X=(i,w)=>L+(N>1?i/(N-1):0)*(w-L-R),Y=v=>T+(1-v/top_)*(240-T-B);
function chart(){const[g,w]=fit($('chart'),240);g.font='12px system-ui,sans-serif';g.textBaseline='middle';g.lineWidth=1;
for(let v=0;v<=top_+1e-9;v+=tick){g.strokeStyle=css('--line');g.beginPath();g.moveTo(L,Y(v));g.lineTo(w-R,Y(v));g.stroke();g.fillStyle=css('--soft');g.textAlign='right';g.fillText(+v.toFixed(3),L-8,Y(v))}
g.textAlign='center';const s=Math.max(1,nice(N-1));for(let i=0;i<N;i+=Math.ceil(s))if(X(i,w)<w-16)g.fillText(i,X(i,w),240-10);
g.strokeStyle=css('--soft');g.globalAlpha=.5;for(const q of D.shots)if(q){g.beginPath();g.moveTo(X(q,w),T);g.lineTo(X(q,w),240-B);g.stroke()}g.globalAlpha=1;
for(const[k,c]of[['E','--s1'],['T','--s2']]){g.strokeStyle=css(c);g.lineWidth=2;g.lineJoin='round';g.beginPath();for(let i=0;i<N;i++)g.lineTo(X(i,w),Y(D[k][i]));g.stroke()}
const i=hover<0?at:hover;g.strokeStyle=css('--ink');g.lineWidth=1;g.beginPath();g.moveTo(X(i,w),T);g.lineTo(X(i,w),240-B);g.stroke();
const t=$('tip');t.style.display=hover<0?'none':'block';if(hover>=0){t.textContent=`Frame ${i}\nSpatial    ${f2(D.E[i])}\nTemporal  ${f2(D.T[i])}`;const x=X(i,w);t.style.left=(x>w/2?x-t.offsetWidth-10:x+10)+'px'}}
const raw=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));let cur;
const peak=(()=>{const a=[];for(const m of D.maps)for(const k of'ET')for(const v of raw(m[k]))a.push(v);a.sort((x,y)=>x-y);return Math.max(8,a[Math.floor(a.length*.995)]||0)})();
function rgb(h){const n=parseInt(h.slice(1),16);return[n>>16,n>>8&255,n&255]}
function heat(){if(!D.maps.length)return;let b=0;D.maps.forEach((m,i)=>{if(Math.abs(m.f-at)<Math.abs(D.maps[b].f-at))b=i});const m=D.maps[b],k=document.querySelector('[name=m]:checked').value;cur=raw(m[k]);
const c=$('heat');c.width=D.c;c.height=D.r;c.style.aspectRatio=D.w+'/'+D.h;const g=c.getContext('2d'),d=g.createImageData(D.c,D.r),st=['--h0','--h1','--h2','--h3'].map(n=>rgb(css(n)));
cur.forEach((v,i)=>{const x=Math.min(1,v/peak)*3,j=Math.min(2,Math.floor(x)),t=x-j;for(let q=0;q<3;q++)d.data[4*i+q]=st[j][q]+(st[j+1][q]-st[j][q])*t;d.data[4*i+3]=255});g.putImageData(d,0,0);
$('which').textContent='Frame '+m.f;$('top').textContent=f2(peak/64)+' bits per sample or more';$('frame').value=b}
function go(i){at=Math.max(0,Math.min(N-1,i));chart();heat()}
const P=$('plot'),pick=e=>{const r=P.getBoundingClientRect();return Math.max(0,Math.min(N-1,Math.round((e.clientX-r.left-L)/(r.width-L-R)*(N-1))))};
P.onpointermove=e=>{hover=pick(e);chart()};P.onpointerleave=()=>{hover=-1;chart()};P.onclick=e=>go(pick(e));
P.onkeydown=e=>{const s={ArrowLeft:-1,ArrowRight:1}[e.key];if(s){e.preventDefault();hover=-1;go(at+s);hover=at;chart()}};P.onblur=()=>{hover=-1;chart()};
$('frame').max=Math.max(0,D.maps.length-1);$('frame').oninput=e=>go(D.maps[+e.target.value].f);document.querySelectorAll('[name=m]').forEach(x=>x.onchange=heat);
$('heat').onpointermove=e=>{const r=e.target.getBoundingClientRect(),x=Math.min(D.c-1,Math.floor((e.clientX-r.left)/r.width*D.c)),y=Math.min(D.r-1,Math.floor((e.clientY-r.top)/r.height*D.r));if(cur&&x>=0&&y>=0)$('cell').textContent=`Block ${x}, ${y}: ${f2(cur[y*D.c+x]/64)}`};$('heat').onpointerleave=()=>$('cell').textContent='';
D.shots.forEach((s,i)=>{const e=i+1<D.shots.length?D.shots[i+1]:N,m=a=>{let t=0;for(let j=s;j<e;j++)t+=a[j];return t/(e-s)},tr=$('shots').insertRow();[i+1,s,e-s,f2(m(D.E)),f2(m(D.T)),m(D.M).toFixed(1)].forEach(v=>tr.insertCell().textContent=v)});
onresize=()=>{chart();heat()};matchMedia('(prefers-color-scheme:dark)').onchange=onresize;go(0);
</script></body></html>
)html";

} // namespace

HtmlReport::HtmlReport(std::string title, uint32_t width, uint32_t height, uint32_t columns,
                       uint32_t rows, uint32_t block_size, double fps)
    : title_(std::move(title)), width_(width), height_(height), columns_(columns), rows_(rows),
      block_(block_size), fps_(fps)
{
}

void HtmlReport::add(const gscope_metrics &m, const std::vector<float> &spatial, const std::vector<float> &temporal)
{
    metrics_.push_back(m);
    if (!wants_map(m.frame))
        return;
    maps_.push_back({m.frame, pack(spatial), pack(temporal)});
    if (maps_.size() > kMaxMaps) {
        step_ *= 2;
        maps_.erase(std::remove_if(maps_.begin(), maps_.end(),
                                   [&](const Map &x) { return x.frame % step_ != 0; }),
                    maps_.end());
    }
}

bool HtmlReport::write(const std::string &path) const
{
    std::ofstream o(path, std::ios::binary);
    o << kHead << "{\"title\":" << quote(title_) << ",\"w\":" << width_ << ",\"h\":" << height_
      << ",\"c\":" << columns_ << ",\"r\":" << rows_ << ",\"block\":" << block_ << ",\"fps\":" << fps_;
    const auto series = [&](const char *name, double gscope_metrics::*field) {
        o << ",\"" << name << "\":[";
        for (size_t i = 0; i < metrics_.size(); ++i)
            o << (i ? "," : "") << std::round(metrics_[i].*field * 10000.0) / 10000.0;
        o << ']';
    };
    series("E", &gscope_metrics::spatial);
    series("T", &gscope_metrics::temporal);
    series("M", &gscope_metrics::motion);
    o << ",\"shots\":[";
    const char *comma = "";
    for (const auto &m : metrics_)
        if (m.shot_start) {
            o << comma << m.frame;
            comma = ",";
        }
    o << "],\"maps\":[";
    for (size_t i = 0; i < maps_.size(); ++i)
        o << (i ? "," : "") << "{\"f\":" << maps_[i].frame << ",\"E\":\"" << maps_[i].spatial << "\",\"T\":\""
          << maps_[i].temporal << "\"}";
    o << "]}" << kTail;
    return static_cast<bool>(o.flush());
}
